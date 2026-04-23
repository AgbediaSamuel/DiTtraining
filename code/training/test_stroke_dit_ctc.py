"""
Quick Stroke DiT test using CTC-aware InkVAE.
Tests whether text conditioning works better with text-aware latent space.
Saves outputs to separate files to avoid overwriting existing checkpoints.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os, sys, time
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.backends.cudnn.benchmark = True

from iam_parser import load_iam_ondb
from augment import augment_stroke3, WORD_CONFIG
from ink_vae_v2 import InkVAEv2, StrokeDatasetV2, sample_from_gmm
from stroke_dit_v3 import StrokeDiTv3
from iam_vocab import text_to_indices, UNCOND_IDX, PAD_IDX, MAX_TEXT_LEN, VOCAB_SIZE
from stroke_dit_v2 import LatentSeqDiffusion
from collections import defaultdict
import random


class TextStrokeDiTDataset(Dataset):
    def __init__(self, samples, ink_vae, device, max_len=2000, max_tokens=500, augment=True):
        self.samples = samples
        self.ink_vae = ink_vae
        self.device = device
        self.max_len = max_len
        self.max_tokens = max_tokens
        self.augment = augment

        all_deltas = np.concatenate([s['stroke3'][:, :2] for s in samples])
        self.mean = all_deltas.mean(axis=0)
        self.std = all_deltas.std(axis=0)
        self.std[self.std < 1e-6] = 1.0

        self.writer_samples = {}
        for i, s in enumerate(samples):
            wid = s.get('writer_id', 'unknown')
            if wid not in self.writer_samples:
                self.writer_samples[wid] = []
            self.writer_samples[wid].append(i)

        print('  Computing latent normalization stats (CTC-aware InkVAE)...')
        ink_vae.eval()
        temp_ds = StrokeDatasetV2(samples, max_len=max_len)
        temp_loader = DataLoader(temp_ds, batch_size=64, shuffle=False, num_workers=0)
        all_z = []
        all_ds_lens = []
        with torch.no_grad():
            for strokes, lengths, _ in temp_loader:
                z, ds_len = ink_vae.encode(strokes.to(device), lengths.to(device))
                all_z.append(z.cpu())
                all_ds_lens.append(ds_len.cpu())
        all_z = torch.cat(all_z, dim=0)
        all_ds_lens = torch.cat(all_ds_lens, dim=0)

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
        print(f'  z stats: mean=[{self.z_mean.min():.3f},{self.z_mean.max():.3f}] std=[{self.z_std.min():.3f},{self.z_std.max():.3f}]')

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
        strokes, seq_len = self._prepare_stroke(idx, augment=True)
        wid = self.samples[idx].get('writer_id', 'unknown')
        candidates = self.writer_samples.get(wid, [idx])
        ref_idx = candidates[torch.randint(len(candidates), (1,)).item()]
        if ref_idx == idx and len(candidates) > 1:
            others = [c for c in candidates if c != idx]
            ref_idx = others[torch.randint(len(others), (1,)).item()]
        ref_strokes, ref_len = self._prepare_stroke(ref_idx, augment=False)
        text = self.samples[idx].get('text', '')
        text_indices = torch.tensor(text_to_indices(text), dtype=torch.long)
        return strokes, seq_len, ref_strokes, ref_len, text_indices


def encode_batch(ink_vae, strokes, lengths, max_tokens, z_mean, z_std, device):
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


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=7.5e-5)
    parser.add_argument('--d_model', type=int, default=384)
    parser.add_argument('--num_layers', type=int, default=6)
    parser.add_argument('--patience', type=int, default=100)
    parser.add_argument('--ink_vae_ckpt', type=str, default='ink_vae_ctc_74pct.pt')
    parser.add_argument('--save_prefix', type=str, default='stroke_dit_v4')
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    device = torch.device(args.device)
    exp_dir = os.path.dirname(os.path.abspath(__file__))

    samples = load_iam_ondb('../iam_ondb', max_seq_len=2000)
    random.seed(42)

    print(f'Loading CTC-aware InkVAE from {args.ink_vae_ckpt}...')
    ink_vae = InkVAEv2(d_z=256, max_len=2000, downsample=4, num_mixtures=20, num_writers=217).to(device)
    ckpt = torch.load(os.path.join(exp_dir, args.ink_vae_ckpt), map_location=device, weights_only=True)
    if 'vae' in ckpt:
        ink_vae.load_state_dict(ckpt['vae'])
        print(f'  CTC accuracy: {ckpt.get("ctc_acc", 0):.1%}')
    else:
        ink_vae.load_state_dict(ckpt)
    ink_vae.eval()
    for p in ink_vae.parameters():
        p.requires_grad_(False)

    max_tokens = 500
    dataset = TextStrokeDiTDataset(samples, ink_vae, device, max_tokens=max_tokens)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=4, pin_memory=True, drop_last=True)

    model = StrokeDiTv3(
        d_z=256, d_model=args.d_model, num_heads=6,
        num_layers=args.num_layers, max_tokens=max_tokens,
    ).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f'StrokeDiT v3: {params:,} params (d={args.d_model}, L={args.num_layers})')

    diffusion = LatentSeqDiffusion(num_steps=1000, schedule='linear', device=args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_loss = float('inf')
    patience_ctr = 0
    start = time.time()

    save_model = os.path.join(exp_dir, f'best_{args.save_prefix}.pt')
    save_img = os.path.join(exp_dir, f'{args.save_prefix}_samples.png')
    print(f'Saving model to: {save_model}')
    print(f'Training {args.epochs} epochs, batch={args.batch_size}, lr={args.lr}')

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0
        n = 0

        for strokes, seq_len, ref_strokes, ref_len, text_idx in loader:
            strokes = strokes.to(device)
            seq_len = seq_len.to(device)
            ref_strokes = ref_strokes.to(device)
            ref_len = ref_len.to(device)
            text_idx = text_idx.to(device)

            z, ds_len = encode_batch(ink_vae, strokes, seq_len, max_tokens,
                                     dataset.z_mean, dataset.z_std, device)
            z_ref, ref_ds = encode_batch(ink_vae, ref_strokes, ref_len, max_tokens,
                                         dataset.z_mean, dataset.z_std, device)

            B = z.shape[0]
            t = torch.randint(0, 1000, (B,), device=device)
            noise = torch.randn_like(z)
            z_noisy, _ = diffusion.q_sample(z, t, noise)

            # CFG dropout
            drop_text = torch.rand(B, device=device) < 0.1
            drop_style = torch.rand(B, device=device) < 0.1
            text_input = text_idx.clone()
            text_input[drop_text] = UNCOND_IDX
            z_ref_input = z_ref.clone()
            z_ref_input[drop_style] = 0.0

            eps_pred = model(z_noisy, t, z_ref_input, ref_ds, text_input)

            mask = torch.arange(max_tokens, device=device).unsqueeze(0) < ds_len.unsqueeze(1)
            loss = ((eps_pred - noise) ** 2 * mask.unsqueeze(2).float()).sum() / mask.float().sum() / 256

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            n += 1

        scheduler.step()
        avg_loss = total_loss / max(n, 1)

        if avg_loss < best_loss:
            best_loss = avg_loss
            patience_ctr = 0
            torch.save(model.state_dict(), save_model)
        else:
            patience_ctr += 1

        print(f'Epoch {epoch:4d}/{args.epochs} | loss {avg_loss:.4f} | best {best_loss:.4f} | patience {patience_ctr}/{args.patience} | {time.time()-start:.0f}s')

        if epoch % 50 == 0:
            model.eval()
            with torch.no_grad():
                for txt in ['hello', 'world', 'the quick brown fox']:
                    ti = torch.tensor([text_to_indices(txt)], device=device)
                    sz = torch.randn(1, max_tokens, 256, device=device)
                    sr = torch.randn(1, max_tokens, 256, device=device) * 0.5
                    srl = torch.ones(1, dtype=torch.long, device=device) * 100
                    ep = model(sz, torch.full((1,), 500, device=device, dtype=torch.long), sr, srl, ti)
                    print(f'  [{txt}] eps: mean={ep.mean():.4f} std={ep.std():.4f}')
            model.train()

        if patience_ctr >= args.patience:
            print(f'Early stopping. Best: {best_loss:.4f}')
            break

    # generate samples
    print('\nGenerating text-conditioned samples...')
    model.load_state_dict(torch.load(save_model, weights_only=True))
    model.eval()

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    test_texts = ['hello world', 'A MOVE to stop', 'the quick brown fox', 'handwriting generation']
    writer_ids = list(dataset.writer_samples.keys())

    fig, axes = plt.subplots(len(test_texts), 4, figsize=(20, len(test_texts) * 3))
    for row, text in enumerate(test_texts):
        wid = writer_ids[row * 20 % len(writer_ids)]
        ref_idx = dataset.writer_samples[wid][0]
        ref_s, ref_l = dataset._prepare_stroke(ref_idx, augment=False)
        ref_s = ref_s.unsqueeze(0).expand(4, -1, -1).to(device)
        ref_l = ref_l.unsqueeze(0).expand(4).to(device)
        text_idx = torch.tensor([text_to_indices(text)], device=device).expand(4, -1)

        with torch.no_grad():
            z_ref, ref_ds = encode_batch(ink_vae, ref_s, ref_l, max_tokens,
                                         dataset.z_mean, dataset.z_std, device)
            z = torch.randn(4, max_tokens, 256, device=device)
            steps = list(range(0, 1000, 20))[::-1]
            for i, tv in enumerate(steps):
                tt = torch.full((4,), tv, device=device, dtype=torch.long)
                ep = model(z, tt, z_ref, ref_ds, text_idx)
                a = diffusion.alphas_cumprod[tv]
                x0p = (z - torch.sqrt(1 - a) * ep) / torch.sqrt(a)
                if i < len(steps) - 1:
                    an = diffusion.alphas_cumprod[steps[i + 1]]
                    z = torch.sqrt(an) * x0p + torch.sqrt(1 - an) * ep
                else:
                    z = x0p

            z_gen = z * dataset.z_std.to(device) + dataset.z_mean.to(device)
            gmm_out = ink_vae.decoder(z_gen)
            strokes_out = sample_from_gmm(gmm_out, 20, temperature=0.5)
            strokes_out = strokes_out.detach().cpu().numpy()
            strokes_out[:, :, :2] = strokes_out[:, :, :2] * dataset.std + dataset.mean

        for col in range(4):
            ax = axes[row, col]
            x, y = 0, 0
            xs, ys = [0], [0]
            for j in range(min(500, strokes_out.shape[1])):
                dx, dy = strokes_out[col, j, :2]
                pen = strokes_out[col, j, 2]
                x += dx; y += dy
                if pen > 0.5:
                    if len(xs) > 1: ax.plot(xs, ys, 'k-', linewidth=1.5)
                    xs, ys = [x], [y]
                else:
                    xs.append(x); ys.append(y)
            if len(xs) > 1: ax.plot(xs, ys, 'k-', linewidth=1.5)
            ax.set_aspect('equal'); ax.invert_yaxis(); ax.axis('off')
            if col == 0: ax.set_title(text, fontsize=9)

    plt.suptitle('Stroke DiT v4: Text Conditioned (CTC-aware InkVAE)', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_img, dpi=150, bbox_inches='tight')
    print(f'Saved {save_img}')
