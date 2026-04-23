"""
Full stroke pipeline: InkVAE v2 → Stroke DiT v2 (d=256) → Stroke DiT v2 (d=384)
All on-the-fly augmentation. GH200 optimized.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os, sys, time, copy, math
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision('high')

from iam_parser import load_iam_ondb
from augment import augment_stroke3, WORD_CONFIG
from ink_vae_v2 import (InkVAEv2, StrokeDatasetV2, ink_vae_v2_loss, 
                         train_ink_vae_v2, sample_from_gmm, GMMOutput)
from stroke_dit_v2 import StrokeDiTv2, LatentSeqDiffusion
from dit_v2 import SinusoidalPosEmb, DiTBlock, EMA


class OnTheFlyStrokeDiTDataset(Dataset):
    """Augments raw strokes and encodes through frozen InkVAE each access.
    Style references are other samples from the same writer."""
    def __init__(self, samples, ink_vae, device, max_len=2000, max_tokens=500, augment=True):
        self.samples = samples
        self.ink_vae = ink_vae
        self.device = device
        self.max_len = max_len
        self.max_tokens = max_tokens
        self.augment = augment
        
        # build normalization stats from raw data
        all_deltas = np.concatenate([s['stroke3'][:, :2] for s in samples])
        self.mean = all_deltas.mean(axis=0)
        self.std = all_deltas.std(axis=0)
        self.std[self.std < 1e-6] = 1.0
        
        # writer -> sample indices
        self.writer_samples = {}
        for i, s in enumerate(samples):
            wid = s.get('writer_id', 'unknown')
            if wid not in self.writer_samples:
                self.writer_samples[wid] = []
            self.writer_samples[wid].append(i)
        
        # compute latent normalization stats (one pass)
        print('  Computing latent normalization stats...')
        ink_vae.eval()
        temp_ds = StrokeDatasetV2(samples, max_len=max_len)
        temp_loader = DataLoader(temp_ds, batch_size=64, shuffle=False, num_workers=0)
        all_z = []
        all_ds_lens = []
        with torch.no_grad():
            for strokes, lengths, _ in temp_loader:
                strokes = strokes.to(device)
                lengths = lengths.to(device)
                z, ds_len = ink_vae.encode(strokes, lengths)
                all_z.append(z.cpu())
                all_ds_lens.append(ds_len.cpu())
        all_z = torch.cat(all_z, dim=0)
        all_ds_lens = torch.cat(all_ds_lens, dim=0)
        
        # pad to max_tokens
        B, T, D = all_z.shape
        if T > max_tokens:
            all_z = all_z[:, :max_tokens, :]
        elif T < max_tokens:
            all_z = torch.cat([all_z, torch.zeros(B, max_tokens - T, D)], dim=1)
        
        valid_mask = torch.arange(max_tokens).unsqueeze(0) < all_ds_lens.unsqueeze(1)
        valid_tokens = all_z[valid_mask]
        self.z_mean = valid_tokens.mean(dim=0)
        self.z_std = valid_tokens.std(dim=0)
        self.z_std[self.z_std < 1e-6] = 1.0
        self.d_z = D
        print(f'  Latent stats computed: d_z={D}, max_tokens={max_tokens}')
    
    def _prepare_stroke(self, idx, augment=None):
        stroke3 = self.samples[idx]['stroke3'].copy()
        if len(stroke3) > self.max_len:
            stroke3 = stroke3[:self.max_len]
        do_augment = augment if augment is not None else self.augment
        if do_augment:
            stroke3 = augment_stroke3(stroke3, cfg=WORD_CONFIG)
            if len(stroke3) > self.max_len:
                stroke3 = stroke3[:self.max_len]
        seq_len = len(stroke3)
        stroke3[:, :2] = (stroke3[:, :2] - self.mean) / self.std
        padded = np.zeros((self.max_len, 3), dtype=np.float32)
        padded[:seq_len] = stroke3
        padded[seq_len:, 2] = 1.0
        return torch.tensor(padded), torch.tensor(seq_len, dtype=torch.long)
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        # prepare main sample
        strokes, seq_len = self._prepare_stroke(idx)
        
        # get style reference from same writer
        wid = self.samples[idx].get('writer_id', 'unknown')
        candidates = self.writer_samples.get(wid, [idx])
        ref_idx = candidates[torch.randint(len(candidates), (1,)).item()]
        if ref_idx == idx and len(candidates) > 1:
            others = [c for c in candidates if c != idx]
            ref_idx = others[torch.randint(len(others), (1,)).item()]
        
        ref_strokes, ref_len = self._prepare_stroke(ref_idx, augment=False)
        
        return strokes, seq_len, ref_strokes, ref_len


def encode_batch(ink_vae, strokes, lengths, max_tokens, z_mean, z_std, device):
    """Encode a batch of strokes through frozen InkVAE and normalize."""
    with torch.no_grad():
        z, ds_len = ink_vae.encode(strokes.to(device), lengths.to(device))
    B, T, D = z.shape
    if T > max_tokens:
        z = z[:, :max_tokens, :]
        ds_len = ds_len.clamp(max=max_tokens)
    elif T < max_tokens:
        z = F.pad(z, (0, 0, 0, max_tokens - T))
    z = (z - z_mean.to(device)) / z_std.to(device)
    return z, ds_len


def train_stroke_dit(model, ink_vae, dataset, diffusion, optimizer, scheduler,
                     device, epochs, batch_size, max_tokens, save_path, 
                     num_workers=16):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, 
                       num_workers=num_workers, pin_memory=True, 
                       persistent_workers=True, drop_last=True)
    
    best_loss = float('inf')
    start = time.time()
    z_mean = dataset.z_mean
    z_std = dataset.z_std
    d_z = dataset.d_z
    
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0
        n = 0
        
        for strokes, seq_len, ref_strokes, ref_len in loader:
            # encode through frozen InkVAE
            z0, ds_len = encode_batch(ink_vae, strokes, seq_len, max_tokens, z_mean, z_std, device)
            z_ref, ref_ds_len = encode_batch(ink_vae, ref_strokes, ref_len, max_tokens, z_mean, z_std, device)
            
            # CFG dropout: replace style ref with zeros
            drop = torch.rand(z0.shape[0], device=device) < 0.1
            z_ref = torch.where(drop.unsqueeze(1).unsqueeze(2), torch.zeros_like(z_ref), z_ref)
            
            t = torch.randint(0, diffusion.num_steps, (z0.shape[0],), device=device)
            z_noisy, noise = diffusion.q_sample(z0, t)
            
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                x0_pred = model(z_noisy, t, z_ref, ref_ds_len)
                mask = torch.arange(max_tokens, device=device).unsqueeze(0) < ds_len.unsqueeze(1)
                loss_per_token = ((x0_pred - z0) ** 2).sum(dim=2)
                loss = (loss_per_token * mask.float()).sum() / mask.float().sum()
            
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            total_loss += loss.item()
            n += 1
        
        if scheduler:
            scheduler.step()
        
        avg_loss = total_loss / n
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), save_path)
        
        if epoch % 50 == 0 or epoch == 1 or epoch == epochs:
            print(f'  Epoch {epoch:4d} | loss {avg_loss:.4f} | best {best_loss:.4f} | {time.time()-start:.0f}s')
    
    return best_loss


if __name__ == '__main__':
    device = torch.device('cuda')
    print(f'Device: {torch.cuda.get_device_name()}')
    print(f'VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
    
    exp_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(exp_dir, '..', 'iam_ondb')
    
    # load IAM-OnDB
    print('\nLoading IAM-OnDB...')
    samples = load_iam_ondb(data_dir, max_seq_len=2000)
    
    # train/val split by samples within writer
    from collections import defaultdict
    import random
    random.seed(42)
    by_writer = defaultdict(list)
    for s in samples:
        by_writer[s['writer_id']].append(s)
    train_samples, val_samples = [], []
    for wid, ws in by_writer.items():
        random.shuffle(ws)
        split = max(1, int(0.8 * len(ws)))
        train_samples.extend(ws[:split])
        val_samples.extend(ws[split:])
    print(f'Split: {len(train_samples)} train, {len(val_samples)} val ({len(by_writer)} writers)')
    
    # Step 2: Train InkVAE v2
    print('\n=== STEP 2: Train InkVAE v2 ===')
    max_len = 2000
    train_ds = StrokeDatasetV2(train_samples, max_len=max_len, augment_fn=augment_stroke3)
    val_ds = StrokeDatasetV2(val_samples, max_len=max_len)
    val_ds.mean, val_ds.std = train_ds.mean, train_ds.std
    val_ds.writer_to_idx = train_ds.writer_to_idx
    
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=16, 
                             pin_memory=True, persistent_workers=True)
    
    ink_vae = InkVAEv2(d_z=256, max_len=max_len, downsample=4, num_mixtures=20,
                       num_writers=train_ds.num_writers).to(device)
    params = sum(p.numel() for p in ink_vae.parameters())
    print(f'InkVAE v2: {params:,} params')
    
    optimizer = torch.optim.AdamW(ink_vae.parameters(), lr=1e-3, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200)
    
    best_vae = float('inf')
    start = time.time()
    for epoch in range(1, 201):
        loss, cl, pl, kl, sl = train_ink_vae_v2(ink_vae, train_loader, optimizer, device, max_len, kl_weight=1e-5)
        scheduler.step()
        if loss < best_vae:
            best_vae = loss
            torch.save(ink_vae.state_dict(), os.path.join(exp_dir, 'best_ink_vae_v2.pt'))
        if epoch % 20 == 0 or epoch == 1:
            print(f'  Epoch {epoch:3d} | loss={loss:.4f} coord={cl:.4f} pen={pl:.4f} kl={kl:.0f} style={sl:.4f} | {time.time()-start:.0f}s')
    print(f'InkVAE v2 done. Best: {best_vae:.4f} ({time.time()-start:.0f}s)')
    
    # reload best
    ink_vae.load_state_dict(torch.load(os.path.join(exp_dir, 'best_ink_vae_v2.pt'), weights_only=True))
    ink_vae.eval()
    for p in ink_vae.parameters():
        p.requires_grad_(False)
    
    # Step 3A: Stroke DiT d=256
    print('\n=== STEP 3A: Train Stroke DiT v2 d=256 L=4 ===')
    max_tokens = max_len // 4  # downsample=4
    dit_dataset = OnTheFlyStrokeDiTDataset(train_samples, ink_vae, device, 
                                            max_len=max_len, max_tokens=max_tokens)
    
    model_a = StrokeDiTv2(d_z=256, d_model=256, num_heads=4, num_layers=4, 
                          max_tokens=max_tokens).to(device)
    params_a = sum(p.numel() for p in model_a.parameters())
    print(f'Stroke DiT d=256: {params_a:,} params')
    
    diffusion = LatentSeqDiffusion(num_steps=1000, schedule='linear', device=device)
    opt_a = torch.optim.AdamW(model_a.parameters(), lr=3e-4, weight_decay=0.01)
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=500)
    
    best_a = train_stroke_dit(model_a, ink_vae, dit_dataset, diffusion, opt_a, sched_a,
                              device, epochs=500, batch_size=256, max_tokens=max_tokens,
                              save_path=os.path.join(exp_dir, 'best_stroke_dit_v2_d256.pt'))
    print(f'Stroke DiT d=256 done. Best: {best_a:.4f}')
    
    # Step 3B: Stroke DiT d=384
    print('\n=== STEP 3B: Train Stroke DiT v2 d=384 L=6 ===')
    model_b = StrokeDiTv2(d_z=256, d_model=384, num_heads=6, num_layers=6,
                          max_tokens=max_tokens).to(device)
    params_b = sum(p.numel() for p in model_b.parameters())
    print(f'Stroke DiT d=384: {params_b:,} params')
    
    opt_b = torch.optim.AdamW(model_b.parameters(), lr=1e-4, weight_decay=0.01)
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=500)
    
    best_b = train_stroke_dit(model_b, ink_vae, dit_dataset, diffusion, opt_b, sched_b,
                              device, epochs=500, batch_size=128, max_tokens=max_tokens,
                              save_path=os.path.join(exp_dir, 'best_stroke_dit_v2_d384.pt'))
    print(f'Stroke DiT d=384 done. Best: {best_b:.4f}')
    
    print('\n=== STROKE PIPELINE COMPLETE ===')
    print(f'InkVAE v2: {best_vae:.4f}')
    print(f'Stroke DiT d=256: {best_a:.4f}')
    print(f'Stroke DiT d=384: {best_b:.4f}')
