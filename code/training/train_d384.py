"""
Train Stroke DiT v2 d=384 L=6 with early stopping.
Stops if no improvement for 100 epochs.
Loads frozen InkVAE v2 from checkpoint.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os, sys, time
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision('high')

from iam_parser import load_iam_ondb
from augment import augment_stroke3, WORD_CONFIG
from ink_vae_v2 import InkVAEv2, StrokeDatasetV2
from stroke_dit_v2 import StrokeDiTv2, LatentSeqDiffusion
from train_full_pipeline import OnTheFlyStrokeDiTDataset, encode_batch
from collections import defaultdict
import random

device = torch.device('cuda')
exp_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(exp_dir, '..', 'iam_ondb')

print('Loading IAM-OnDB...')
samples = load_iam_ondb(data_dir, max_seq_len=2000)

random.seed(42)
by_writer = defaultdict(list)
for s in samples:
    by_writer[s['writer_id']].append(s)
train_samples = []
for wid, ws in by_writer.items():
    random.shuffle(ws)
    split = max(1, int(0.8 * len(ws)))
    train_samples.extend(ws[:split])
print(f'{len(train_samples)} train samples')

# load frozen InkVAE
max_len = 2000
ink_vae = InkVAEv2(d_z=256, max_len=max_len, downsample=4, num_mixtures=20, num_writers=217).to(device)
ink_vae.load_state_dict(torch.load(os.path.join(exp_dir, 'best_ink_vae_v2.pt'), weights_only=True))
ink_vae.eval()
for p in ink_vae.parameters():
    p.requires_grad_(False)
print('Loaded InkVAE v2')

max_tokens = max_len // 4
dataset = OnTheFlyStrokeDiTDataset(train_samples, ink_vae, device, max_len=max_len, max_tokens=max_tokens)

model = StrokeDiTv2(d_z=256, d_model=384, num_heads=6, num_layers=6, max_tokens=max_tokens).to(device)
params = sum(p.numel() for p in model.parameters())
print(f'Stroke DiT d=384: {params:,} params')

diffusion = LatentSeqDiffusion(num_steps=1000, schedule='linear', device=device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=500)

loader = DataLoader(dataset, batch_size=128, shuffle=True, num_workers=16,
                   pin_memory=True, persistent_workers=True, drop_last=True)

best_loss = float('inf')
patience = 0
patience_limit = 100
start = time.time()

for epoch in range(1, 501):
    model.train()
    total_loss = 0
    n = 0
    
    for strokes, seq_len, ref_strokes, ref_len in loader:
        z0, ds_len = encode_batch(ink_vae, strokes, seq_len, max_tokens, dataset.z_mean, dataset.z_std, device)
        z_ref, ref_ds_len = encode_batch(ink_vae, ref_strokes, ref_len, max_tokens, dataset.z_mean, dataset.z_std, device)
        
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
    
    scheduler.step()
    avg_loss = total_loss / n
    
    if avg_loss < best_loss:
        best_loss = avg_loss
        patience = 0
        torch.save(model.state_dict(), os.path.join(exp_dir, 'best_stroke_dit_v2_d384.pt'))
    else:
        patience += 1
    
    if epoch % 25 == 0 or epoch == 1:
        print(f'  Epoch {epoch:4d} | loss {avg_loss:.4f} | best {best_loss:.4f} | patience {patience}/{patience_limit} | {time.time()-start:.0f}s')
    
    if patience >= patience_limit:
        print(f'  Early stopping at epoch {epoch}. Best: {best_loss:.4f}')
        break

print(f'Stroke DiT d=384 done. Best: {best_loss:.4f} ({time.time()-start:.0f}s)')
