"""
Stroke DiT v2 with EPSILON prediction instead of x_0.
Hypothesis: x_0 prediction on 500x256 latent tokens is too hard,
model retreats to predicting the mean. Epsilon prediction is 
better conditioned.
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
from ink_vae_v2 import InkVAEv2
from stroke_dit_v2 import StrokeDiTv2, LatentSeqDiffusion
from train_full_pipeline import OnTheFlyStrokeDiTDataset, encode_batch
from collections import defaultdict
import random

device = torch.device('cuda')
exp_dir = os.path.dirname(os.path.abspath(__file__))

print('Loading data...')
samples = load_iam_ondb(os.path.join(exp_dir, '..', 'iam_ondb'), max_seq_len=2000)
random.seed(42)
by_writer = defaultdict(list)
for s in samples:
    by_writer[s['writer_id']].append(s)
train_samples = []
for wid, ws in by_writer.items():
    random.shuffle(ws)
    train_samples.extend(ws[:max(1, int(0.8 * len(ws)))])

max_len = 2000
max_tokens = max_len // 4

ink_vae = InkVAEv2(d_z=256, max_len=max_len, downsample=4, num_mixtures=20, num_writers=217).to(device)
ink_vae.load_state_dict(torch.load(os.path.join(exp_dir, 'best_ink_vae_v2.pt'), weights_only=True))
ink_vae.eval()
for p in ink_vae.parameters():
    p.requires_grad_(False)

dataset = OnTheFlyStrokeDiTDataset(train_samples, ink_vae, device, max_len=max_len, max_tokens=max_tokens)

# use d=384 L=6 (same arch, just different training objective)
model = StrokeDiTv2(d_z=256, d_model=384, num_heads=6, num_layers=6, max_tokens=max_tokens).to(device)
params = sum(p.numel() for p in model.parameters())
print(f'Stroke DiT d=384 (epsilon): {params:,} params')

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
        
        # CFG dropout
        drop = torch.rand(z0.shape[0], device=device) < 0.1
        z_ref = torch.where(drop.unsqueeze(1).unsqueeze(2), torch.zeros_like(z_ref), z_ref)
        
        t = torch.randint(0, diffusion.num_steps, (z0.shape[0],), device=device)
        z_noisy, noise = diffusion.q_sample(z0, t)
        
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            # model output is now treated as EPSILON prediction (not x_0)
            eps_pred = model(z_noisy, t, z_ref, ref_ds_len)
            
            # loss: MSE between predicted noise and actual noise
            mask = torch.arange(max_tokens, device=device).unsqueeze(0) < ds_len.unsqueeze(1)
            loss_per_token = ((eps_pred - noise) ** 2).sum(dim=2)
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
        torch.save(model.state_dict(), os.path.join(exp_dir, 'best_stroke_dit_v2_eps.pt'))
    else:
        patience += 1
    
    lr_now = optimizer.param_groups[0]['lr']
    print(f'  Epoch {epoch:4d}/500 | loss {avg_loss:.4f} | best {best_loss:.4f} | patience {patience}/{patience_limit} | lr {lr_now:.2e} | {time.time()-start:.0f}s | {n} batches')
    
    # log prediction stats every 50 epochs
    if epoch % 50 == 0:
        model.eval()
        with torch.no_grad():
            sample_z = torch.randn(1, max_tokens, 256, device=device)
            sample_t = torch.full((1,), 500, dtype=torch.long, device=device)
            sample_ref = torch.randn(1, max_tokens, 256, device=device) * 0.5
            sample_ref_len = torch.ones(1, dtype=torch.long, device=device) * 100
            sample_pred = model(sample_z, sample_t, sample_ref, sample_ref_len)
        print(f'  [STATS] eps_pred: mean={sample_pred.mean():.4f} std={sample_pred.std():.4f}')
        model.train()
    
    if patience >= patience_limit:
        print(f'  Early stopping at epoch {epoch}. Best: {best_loss:.4f}')
        break

print(f'Done. Best: {best_loss:.4f} ({time.time()-start:.0f}s)')

# generate samples using epsilon prediction DDIM
print('\nGenerating samples...')
model.load_state_dict(torch.load(os.path.join(exp_dir, 'best_stroke_dit_v2_eps.pt'), weights_only=True))
model.eval()

from ink_vae_v2 import sample_from_gmm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

fig, axes = plt.subplots(4, 4, figsize=(16, 12))
writer_ids = list(dataset.writer_samples.keys())
selected = writer_ids[::len(writer_ids)//4][:4]

for row, wid in enumerate(selected):
    ref_idx = dataset.writer_samples[wid][0]
    ref_s, ref_l = dataset._prepare_stroke(ref_idx)
    ref_s = ref_s.unsqueeze(0).expand(4, -1, -1).to(device)
    ref_l = ref_l.unsqueeze(0).expand(4).to(device)
    
    with torch.no_grad():
        z_ref, ref_ds = ink_vae.encode(ref_s, ref_l)
        if z_ref.shape[1] > max_tokens:
            z_ref = z_ref[:, :max_tokens, :]
            ref_ds = ref_ds.clamp(max=max_tokens)
        elif z_ref.shape[1] < max_tokens:
            z_ref = F.pad(z_ref, (0, 0, 0, max_tokens - z_ref.shape[1]))
        z_ref = (z_ref - dataset.z_mean.to(device)) / dataset.z_std.to(device)
        
        # DDIM with epsilon prediction
        z = torch.randn(4, max_tokens, 256, device=device)
        step_size = 1000 // 50
        timesteps = list(range(0, 1000, step_size))[::-1]
        
        for i, t_val in enumerate(timesteps):
            t_tensor = torch.full((4,), t_val, device=device, dtype=torch.long)
            eps_pred = model(z, t_tensor, z_ref, ref_ds)
            
            alpha_t = diffusion.alphas_cumprod[t_val]
            sqrt_alpha = torch.sqrt(alpha_t)
            sqrt_one_minus = torch.sqrt(1 - alpha_t)
            
            # predict x_0 from epsilon
            x0_pred = (z - sqrt_one_minus * eps_pred) / sqrt_alpha
            
            if i < len(timesteps) - 1:
                t_next = timesteps[i + 1]
                alpha_next = diffusion.alphas_cumprod[t_next]
                z = torch.sqrt(alpha_next) * x0_pred + torch.sqrt(1 - alpha_next) * eps_pred
            else:
                z = x0_pred
        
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
        if col == 0: ax.set_title(f'Writer {wid}', fontsize=10)

plt.suptitle('Stroke DiT v2 d=384 EPSILON prediction', fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(exp_dir, 'stroke_samples_epsilon.png'), dpi=150, bbox_inches='tight')
print('Saved stroke_samples_epsilon.png')
