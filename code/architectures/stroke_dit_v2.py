"""
Stroke DiT v2: Diffusion Transformer on InkVAE v2 latent token sequences.
Key improvements over v1:
  - Operates on token SEQUENCES (not single vector)
  - Style reference conditioning (encode ref samples, concatenate tokens)
  - Predicts clean x_0 directly (not noise)
  - No writer ID embeddings -- zero-shot style transfer
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import os
import copy
import time
import sys
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dit_v2 import SinusoidalPosEmb, DiTBlock, EMA
from ink_vae_v2 import InkVAEv2, StrokeDatasetV2, sample_from_gmm


class StrokeDiTv2Dataset(Dataset):
    """Pre-encodes stroke samples through InkVAE v2 for diffusion training.
    Each sample stores: latent tokens, downsampled length, and a style reference
    (latent tokens from another sample by the same writer)."""
    def __init__(self, samples, ink_vae, device, max_len=2000, max_tokens=256):
        self.max_tokens = max_tokens
        
        stroke_ds = StrokeDatasetV2(samples, max_len=max_len)
        self.mean = stroke_ds.mean
        self.std = stroke_ds.std
        self.writer_to_idx = stroke_ds.writer_to_idx
        self.num_writers = stroke_ds.num_writers
        
        print('Pre-encoding samples through InkVAE v2...')
        ink_vae.eval()
        all_latents = []
        all_ds_lengths = []
        all_writer_ids = []
        
        loader = DataLoader(stroke_ds, batch_size=64, shuffle=False, num_workers=0)
        with torch.no_grad():
            for strokes, lengths, wids in loader:
                strokes = strokes.to(device)
                lengths = lengths.to(device)
                z, ds_len = ink_vae.encode(strokes, lengths)
                all_latents.append(z.cpu())
                all_ds_lengths.append(ds_len.cpu())
                all_writer_ids.append(wids)
        
        self.latents = torch.cat(all_latents, dim=0)
        self.ds_lengths = torch.cat(all_ds_lengths, dim=0)
        self.writer_ids = torch.cat(all_writer_ids, dim=0)
        
        # pad/trim latents to max_tokens
        B, T, D = self.latents.shape
        if T > max_tokens:
            self.latents = self.latents[:, :max_tokens, :]
            self.ds_lengths = self.ds_lengths.clamp(max=max_tokens)
        elif T < max_tokens:
            pad = torch.zeros(B, max_tokens - T, D)
            self.latents = torch.cat([self.latents, pad], dim=1)
        
        # normalize latents
        valid_mask = torch.arange(max_tokens).unsqueeze(0) < self.ds_lengths.unsqueeze(1)
        valid_tokens = self.latents[valid_mask]
        self.z_mean = valid_tokens.mean(dim=0)
        self.z_std = valid_tokens.std(dim=0)
        self.z_std[self.z_std < 1e-6] = 1.0
        self.latents = (self.latents - self.z_mean) / self.z_std
        
        # build writer->sample index for style reference lookup
        self.writer_samples = {}
        for i in range(len(self.writer_ids)):
            wid = self.writer_ids[i].item()
            if wid not in self.writer_samples:
                self.writer_samples[wid] = []
            self.writer_samples[wid].append(i)
        
        d_z = self.latents.shape[2]
        print(f'  Encoded {len(self.latents)} samples, d_z={d_z}, max_tokens={max_tokens}')
    
    def __len__(self):
        return len(self.latents)
    
    def __getitem__(self, idx):
        z = self.latents[idx]
        ds_len = self.ds_lengths[idx]
        wid = self.writer_ids[idx].item()
        
        # get a style reference from the same writer (different sample)
        candidates = self.writer_samples.get(wid, [idx])
        ref_idx = candidates[torch.randint(len(candidates), (1,)).item()]
        # avoid using the same sample as reference if possible
        if ref_idx == idx and len(candidates) > 1:
            candidates_filtered = [c for c in candidates if c != idx]
            ref_idx = candidates_filtered[torch.randint(len(candidates_filtered), (1,)).item()]
        
        ref_z = self.latents[ref_idx]
        ref_len = self.ds_lengths[ref_idx]
        
        return z, ds_len, ref_z, ref_len


class StrokeDiTv2(nn.Module):
    """DiT for stroke latent generation with style reference conditioning.
    Processes concatenated [noisy_tokens, style_ref_tokens] through transformer."""
    def __init__(self, d_z=256, d_model=256, num_heads=4, num_layers=4,
                 d_ff=None, max_tokens=256, dropout=0.0):
        super().__init__()
        self.d_z = d_z
        self.d_model = d_model
        self.max_tokens = max_tokens
        
        if d_ff is None:
            d_ff = d_model * 4
        
        # project latent tokens to model dim
        self.z_proj = nn.Linear(d_z, d_model)
        self.ref_proj = nn.Linear(d_z, d_model)
        
        # positional embeddings (separate for content and style reference)
        self.pos_embed = nn.Parameter(torch.randn(1, max_tokens, d_model) * 0.02)
        self.ref_pos_embed = nn.Parameter(torch.randn(1, max_tokens, d_model) * 0.02)
        
        # token type embedding (content vs reference)
        self.type_embed = nn.Embedding(2, d_model)
        
        # time conditioning
        d_cond = d_model * 4
        self.time_embed = nn.Sequential(
            SinusoidalPosEmb(d_model),
            nn.Linear(d_model, d_cond),
            nn.SiLU(),
            nn.Linear(d_cond, d_cond),
        )
        
        # transformer blocks
        self.blocks = nn.ModuleList([
            DiTBlock(d_model, num_heads, d_ff, d_cond, dropout)
            for _ in range(num_layers)
        ])
        
        # final projection back to latent dim (only for content tokens)
        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.final_adaln = nn.Sequential(nn.SiLU(), nn.Linear(d_cond, 2 * d_model))
        nn.init.zeros_(self.final_adaln[1].weight)
        nn.init.zeros_(self.final_adaln[1].bias)
        self.final_proj = nn.Linear(d_model, d_z)
        nn.init.zeros_(self.final_proj.weight)
        nn.init.zeros_(self.final_proj.bias)
    
    def forward(self, z_noisy, t, z_ref, ref_len):
        """
        z_noisy: (B, T, d_z) noisy latent tokens
        t: (B,) diffusion timestep
        z_ref: (B, T, d_z) style reference latent tokens
        ref_len: (B,) reference lengths
        """
        B, T, _ = z_noisy.shape
        
        # project and add positional + type embeddings
        h_content = self.z_proj(z_noisy) + self.pos_embed[:, :T, :] + self.type_embed(torch.zeros(B, T, device=z_noisy.device, dtype=torch.long))
        h_ref = self.ref_proj(z_ref) + self.ref_pos_embed[:, :T, :] + self.type_embed(torch.ones(B, T, device=z_noisy.device, dtype=torch.long))
        
        # concatenate: [content_tokens, ref_tokens]
        h = torch.cat([h_content, h_ref], dim=1)  # (B, 2T, d_model)
        
        # time conditioning
        cond = self.time_embed(t)
        
        # transformer
        for block in self.blocks:
            h = block(h, cond)
        
        # extract only content tokens
        h = h[:, :T, :]
        
        # final adaln + projection
        gamma, beta = self.final_adaln(cond).chunk(2, dim=-1)
        h = self.final_norm(h) * (1 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        return self.final_proj(h)  # (B, T, d_z) -- predicted clean x_0


class LatentSeqDiffusion:
    """Diffusion process for latent token sequences. Predicts x_0 directly."""
    def __init__(self, num_steps=1000, schedule='linear', device='cpu'):
        self.num_steps = num_steps
        self.device = device
        
        if schedule == 'linear':
            betas = torch.linspace(1e-4, 0.02, num_steps, device=device)
        else:
            t = torch.linspace(0, num_steps, num_steps + 1, device=device)
            f = torch.cos((t / num_steps + 0.008) / 1.008 * math.pi / 2) ** 2
            alphas_cumprod = f / f[0]
            betas = (1 - alphas_cumprod[1:] / alphas_cumprod[:-1]).clamp(max=0.999)
        
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        
        self.betas = betas
        self.alphas_cumprod = alphas_cumprod
        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
    
    def q_sample(self, x0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_alpha = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
        return sqrt_alpha * x0 + sqrt_one_minus * noise, noise
    
    @torch.no_grad()
    def ddim_sample(self, model, z_ref, ref_len, max_tokens, d_z, 
                    num_steps=50, cfg_scale=0.0):
        """DDIM sampling with x_0 prediction."""
        B = z_ref.shape[0]
        z = torch.randn(B, max_tokens, d_z, device=self.device)
        
        step_size = self.num_steps // num_steps
        timesteps = list(range(0, self.num_steps, step_size))[::-1]
        
        for i, t in enumerate(timesteps):
            t_tensor = torch.full((B,), t, device=self.device, dtype=torch.long)
            
            # predict x_0
            x0_pred = model(z, t_tensor, z_ref, ref_len)
            
            if i < len(timesteps) - 1:
                t_next = timesteps[i + 1]
                alpha_t = self.alphas_cumprod[t]
                alpha_next = self.alphas_cumprod[t_next]
                
                # recover noise from x_0 prediction
                noise_pred = (z - torch.sqrt(alpha_t) * x0_pred) / torch.sqrt(1 - alpha_t).clamp(min=1e-6)
                
                # DDIM step
                z = torch.sqrt(alpha_next) * x0_pred + torch.sqrt(1 - alpha_next) * noise_pred
            else:
                z = x0_pred
        
        return z


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='../iam_ondb')
    parser.add_argument('--ink_vae_path', type=str, default='best_ink_vae_v2.pt')
    parser.add_argument('--d_z', type=int, default=256)
    parser.add_argument('--d_model', type=int, default=256)
    parser.add_argument('--num_layers', type=int, default=4)
    parser.add_argument('--max_tokens', type=int, default=256)
    parser.add_argument('--downsample', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()
    
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    from iam_parser import load_iam_ondb
    samples = load_iam_ondb(args.data_dir, max_seq_len=2000)
    
    # load InkVAE v2
    ink_vae = InkVAEv2(d_z=args.d_z, downsample=args.downsample, num_writers=217).to(device)
    ink_vae.load_state_dict(torch.load(args.ink_vae_path, weights_only=True, map_location=device))
    ink_vae.eval()
    print(f'Loaded InkVAE v2')
    
    max_tokens = 2000 // args.downsample
    dataset = StrokeDiTv2Dataset(samples, ink_vae, device, max_len=2000, max_tokens=max_tokens)
    
    model = StrokeDiTv2(
        d_z=args.d_z, d_model=args.d_model, num_heads=4,
        num_layers=args.num_layers, max_tokens=max_tokens
    ).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f'Stroke DiT v2: {params:,} params')
    
    diffusion = LatentSeqDiffusion(num_steps=1000, schedule='linear', device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    start = time.time()
    best_loss = float('inf')
    exp_dir = os.path.dirname(os.path.abspath(__file__))
    
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0
        n = 0
        
        for z0, ds_len, z_ref, ref_len in loader:
            z0 = z0.to(device)
            ds_len = ds_len.to(device)
            z_ref = z_ref.to(device)
            ref_len = ref_len.to(device)
            
            t = torch.randint(0, diffusion.num_steps, (z0.shape[0],), device=device)
            z_noisy, noise = diffusion.q_sample(z0, t)
            
            # predict x_0 (not noise)
            x0_pred = model(z_noisy, t, z_ref, ref_len)
            
            # masked MSE loss (only on valid tokens)
            mask = torch.arange(z0.shape[1], device=device).unsqueeze(0) < ds_len.unsqueeze(1)
            loss_per_token = ((x0_pred - z0) ** 2).sum(dim=2)  # (B, T)
            loss = (loss_per_token * mask.float()).sum() / mask.float().sum()
            
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            total_loss += loss.item()
            n += 1
        
        avg_loss = total_loss / n
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), os.path.join(exp_dir, 'best_stroke_dit_v2.pt'))
        
        if epoch % 10 == 0 or epoch == 1:
            print(f'  Epoch {epoch:3d} | loss {avg_loss:.6f} | best {best_loss:.6f} | {time.time()-start:.0f}s')
    
    # generate samples using first few samples as style reference
    print('\nGenerating samples...')
    model.eval()
    
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(3, 4, figsize=(16, 9))
    for row in range(3):
        # pick a writer and use one of their samples as style reference
        wid = list(dataset.writer_samples.keys())[row * 20]
        ref_idx = dataset.writer_samples[wid][0]
        ref_z = dataset.latents[ref_idx].unsqueeze(0).expand(4, -1, -1).to(device)
        ref_z = ref_z * dataset.z_std.to(device) + dataset.z_mean.to(device)  # denormalize for ref
        ref_z = (ref_z - dataset.z_mean.to(device)) / dataset.z_std.to(device)  # re-normalize (it's already normalized)
        ref_len = dataset.ds_lengths[ref_idx].unsqueeze(0).expand(4).to(device)
        
        z_gen = diffusion.ddim_sample(model, ref_z, ref_len, max_tokens, args.d_z, num_steps=50)
        
        # denormalize
        z_gen = z_gen * dataset.z_std.to(device) + dataset.z_mean.to(device)
        
        # decode through InkVAE
        gmm_out = ink_vae.decoder(z_gen)
        strokes = sample_from_gmm(gmm_out, ink_vae.num_mixtures, temperature=0.5)
        strokes = strokes.detach().cpu().numpy()
        
        # denormalize coordinates
        strokes[:, :, :2] = strokes[:, :, :2] * dataset.std + dataset.mean
        
        for col in range(4):
            ax = axes[row, col]
            x, y = 0, 0
            xs, ys = [0], [0]
            for j in range(min(500, strokes.shape[1])):
                dx, dy = strokes[col, j, :2]
                pen = strokes[col, j, 2]
                x += dx
                y += dy
                if pen > 0.5:
                    if len(xs) > 1:
                        ax.plot(xs, ys, 'k-', linewidth=1.5)
                    xs, ys = [x], [y]
                else:
                    xs.append(x)
                    ys.append(y)
            if len(xs) > 1:
                ax.plot(xs, ys, 'k-', linewidth=1.5)
            ax.set_aspect('equal')
            ax.invert_yaxis()
            ax.axis('off')
            if col == 0:
                ax.set_title(f'Writer {wid}', fontsize=10)
    
    plt.suptitle('Stroke DiT v2 Generated Handwriting (Style Reference)', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(exp_dir, 'stroke_dit_v2_samples.png'), dpi=150, bbox_inches='tight')
    print(f'Saved stroke_dit_v2_samples.png')
    print(f'Total time: {time.time()-start:.0f}s')
