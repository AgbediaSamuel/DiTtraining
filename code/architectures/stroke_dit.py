"""
Stroke DiT: Diffusion Transformer operating in InkVAE's latent space.
Generates handwriting strokes conditioned on writer style.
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
from dit_v2 import SinusoidalPosEmb, DiTBlock, EMA, DiffusionV2
from ink_vae import InkVAE, StrokeDataset
from iam_parser import load_iam_ondb


class StrokeDiTDataset(Dataset):
    """Pre-encodes stroke samples through InkVAE for diffusion training."""
    def __init__(self, samples, ink_vae, device, max_len=2000):
        self.max_len = max_len

        stroke_ds = StrokeDataset(samples, max_len=max_len)
        self.mean = stroke_ds.mean
        self.std = stroke_ds.std
        self.writer_to_idx = stroke_ds.writer_to_idx
        self.num_writers = stroke_ds.num_writers

        print('Pre-encoding samples through InkVAE...')
        ink_vae.eval()
        self.latents = []
        self.writer_ids = []

        loader = DataLoader(stroke_ds, batch_size=64, shuffle=False, num_workers=0)
        with torch.no_grad():
            for strokes, lengths, wids in loader:
                strokes = strokes.to(device)
                lengths = lengths.to(device)
                z = ink_vae.encode(strokes, lengths)
                self.latents.append(z.cpu())
                self.writer_ids.append(wids)

        self.latents = torch.cat(self.latents, dim=0)
        self.writer_ids = torch.cat(self.writer_ids, dim=0)

        self.z_mean = self.latents.mean(dim=0)
        self.z_std = self.latents.std(dim=0)
        self.z_std[self.z_std < 1e-6] = 1.0
        self.latents = (self.latents - self.z_mean) / self.z_std

        print(f'  Encoded {len(self.latents)} samples, latent dim: {self.latents.shape[1]}')

    def __len__(self):
        return len(self.latents)

    def __getitem__(self, idx):
        return self.latents[idx], self.writer_ids[idx]


class StrokeDiT(nn.Module):
    """DiT for stroke latent generation. Single-token transformer."""
    def __init__(self, d_z=128, d_model=256, num_heads=4, num_layers=4,
                 d_ff=None, num_writers=200, dropout=0.0):
        super().__init__()
        self.d_z = d_z
        self.d_model = d_model
        self.num_writers = num_writers

        if d_ff is None:
            d_ff = d_model * 4

        self.z_proj = nn.Linear(d_z, d_model)

        d_cond = d_model * 4
        self.time_embed = nn.Sequential(
            SinusoidalPosEmb(d_model),
            nn.Linear(d_model, d_cond),
            nn.SiLU(),
            nn.Linear(d_cond, d_cond),
        )
        self.writer_embed = nn.Embedding(num_writers + 1, d_cond)

        self.blocks = nn.ModuleList([
            DiTBlock(d_model, num_heads, d_ff, d_cond, dropout)
            for _ in range(num_layers)
        ])

        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.final_adaln = nn.Sequential(nn.SiLU(), nn.Linear(d_cond, 2 * d_model))
        nn.init.zeros_(self.final_adaln[1].weight)
        nn.init.zeros_(self.final_adaln[1].bias)
        self.final_proj = nn.Linear(d_model, d_z)
        nn.init.zeros_(self.final_proj.weight)
        nn.init.zeros_(self.final_proj.bias)

    def forward(self, z_noisy, t, writer_id):
        h = self.z_proj(z_noisy).unsqueeze(1)
        cond = self.time_embed(t) + self.writer_embed(writer_id)

        for block in self.blocks:
            h = block(h, cond)

        gamma, beta = self.final_adaln(cond).chunk(2, dim=-1)
        h = self.final_norm(h) * (1 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        h = self.final_proj(h)
        return h.squeeze(1)


class LatentDiffusion:
    """Diffusion process for 1D latent vectors."""
    def __init__(self, num_steps=1000, schedule='linear', device='cpu'):
        self.num_steps = num_steps
        self.device = device

        betas = torch.linspace(1e-4, 0.02, num_steps, device=device)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.betas = betas
        self.alphas_cumprod = alphas_cumprod
        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / alphas_cumprod - 1)

    def q_sample(self, z0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(z0)
        sqrt_alpha = self.sqrt_alphas_cumprod[t].view(-1, 1)
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1)
        return sqrt_alpha * z0 + sqrt_one_minus * noise, noise

    @torch.no_grad()
    def ddim_sample(self, model, num_samples, writer_id, num_steps=50, cfg_scale=3.0):
        z = torch.randn(num_samples, model.d_z, device=self.device)

        step_size = self.num_steps // num_steps
        timesteps = list(range(0, self.num_steps, step_size))[::-1]

        for i, t in enumerate(timesteps):
            t_tensor = torch.full((num_samples,), t, device=self.device, dtype=torch.long)

            if cfg_scale > 0:
                noise_cond = model(z, t_tensor, writer_id)
                uncond_id = torch.full_like(writer_id, model.num_writers)
                noise_uncond = model(z, t_tensor, uncond_id)
                noise_pred = noise_uncond + cfg_scale * (noise_cond - noise_uncond)
            else:
                noise_pred = model(z, t_tensor, writer_id)

            sqrt_recip = self.sqrt_recip_alphas_cumprod[t]
            sqrt_recipm1 = self.sqrt_recipm1_alphas_cumprod[t]
            z0_pred = sqrt_recip * z - sqrt_recipm1 * noise_pred

            if i < len(timesteps) - 1:
                t_next = timesteps[i + 1]
                alpha_next = self.alphas_cumprod[t_next]
                z = torch.sqrt(alpha_next) * z0_pred + torch.sqrt(1 - alpha_next) * noise_pred
            else:
                z = z0_pred

        return z


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='iam_ondb')
    parser.add_argument('--ink_vae_path', type=str, default='experiments/best_ink_vae.pt')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--d_z', type=int, default=128)
    parser.add_argument('--d_model', type=int, default=256)
    parser.add_argument('--num_layers', type=int, default=4)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    samples = load_iam_ondb(args.data_dir, max_seq_len=2000)

    # load InkVAE checkpoint to get the correct writer count
    ink_state = torch.load(args.ink_vae_path, weights_only=True, map_location=device)
    num_writers_ink = ink_state['style_head.fc.2.weight'].shape[0]
    ink_vae = InkVAE(d_z=args.d_z, max_len=2000, num_writers=num_writers_ink).to(device)
    ink_vae.load_state_dict(torch.load(args.ink_vae_path, weights_only=True, map_location=device))
    ink_vae.eval()
    print(f'Loaded InkVAE ({num_writers_ink} writers)')

    dataset = StrokeDiTDataset(samples, ink_vae, device)

    model = StrokeDiT(
        d_z=args.d_z, d_model=args.d_model,
        num_heads=4, num_layers=args.num_layers,
        num_writers=dataset.num_writers
    ).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f'Stroke DiT: {params:,} params')

    diffusion = LatentDiffusion(num_steps=1000, schedule='linear', device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    start = time.time()
    best_loss = float('inf')
    exp_dir = os.path.dirname(os.path.abspath(__file__))

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0
        n = 0

        for z0, writer_ids in loader:
            z0 = z0.to(device)
            writer_ids = writer_ids.to(device)

            # map unknown writers (-1) to uncond token
            writer_ids = torch.where(writer_ids < 0, torch.full_like(writer_ids, model.num_writers), writer_ids)
            drop = torch.rand(writer_ids.shape[0], device=device) < 0.1
            writer_ids = torch.where(drop, torch.full_like(writer_ids, model.num_writers), writer_ids)

            t = torch.randint(0, diffusion.num_steps, (z0.shape[0],), device=device)
            z_noisy, noise = diffusion.q_sample(z0, t)

            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                noise_pred = model(z_noisy, t, writer_ids)
                loss = F.mse_loss(noise_pred, noise)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            n += 1

        avg_loss = total_loss / n
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), os.path.join(exp_dir, 'best_stroke_dit.pt'))

        if epoch % 10 == 0 or epoch == 1:
            print(f'  Epoch {epoch:3d} | loss {avg_loss:.4f} | best {best_loss:.4f} | {time.time()-start:.0f}s')

    # generate and decode samples
    print('\nGenerating stroke samples...')
    model.eval()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 4, figsize=(16, 9))
    for row in range(3):
        wid = row
        writer_ids = torch.full((4,), wid, device=device, dtype=torch.long)
        z_gen = diffusion.ddim_sample(model, 4, writer_ids, num_steps=50, cfg_scale=3.0)
        z_gen = z_gen * dataset.z_std.to(device) + dataset.z_mean.to(device)

        coords, pen_logit = ink_vae.decoder(z_gen)
        coords = coords.detach().cpu().numpy()
        pen = (torch.sigmoid(pen_logit) > 0.5).detach().cpu().numpy()

        # denormalize coords
        coords = coords * dataset.std + dataset.mean

        for col in range(4):
            ax = axes[row, col]
            x, y = 0, 0
            xs, ys = [0], [0]
            for j in range(len(coords[col])):
                dx, dy = coords[col][j]
                x += dx
                y += dy
                if pen[col][j]:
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

    plt.suptitle('Stroke DiT Generated Handwriting', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(exp_dir, 'stroke_dit_samples.png'), dpi=150, bbox_inches='tight')
    print(f'Saved stroke_dit_samples.png')
    print(f'Total time: {time.time()-start:.0f}s')
