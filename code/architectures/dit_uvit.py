"""
DiT v2 with U-ViT skip connections.
Same as dit_v2.py but adds long skip connections between
symmetric encoder/decoder blocks.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import os
import copy
import time
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

# Import base components from dit_v2
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dit_v2 import (SinusoidalPosEmb, DiTBlock, EMA, DiffusionV2,
                     cosine_beta_schedule, linear_beta_schedule,
                     train_one_epoch, validate_model, save_grid)


class UViTDiT(nn.Module):
    """DiT with U-ViT skip connections.
    Splits blocks into in_blocks + mid_block + out_blocks.
    Skip connections from in_block[i] to out_block[depth//2 - 1 - i]
    via concatenation + linear projection."""

    def __init__(self, img_size=32, patch_size=4, in_channels=1,
                 d_model=256, num_heads=4, num_layers=6, d_ff=None,
                 num_classes=62, dropout=0.0):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.num_patches = (img_size // patch_size) ** 2
        self.d_model = d_model
        self.num_classes = num_classes

        if d_ff is None:
            d_ff = d_model * 4

        patch_dim = patch_size * patch_size * in_channels
        self.patch_embed = nn.Linear(patch_dim, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, d_model) * 0.02)

        d_cond = d_model * 4
        self.time_embed = nn.Sequential(
            SinusoidalPosEmb(d_model),
            nn.Linear(d_model, d_cond),
            nn.SiLU(),
            nn.Linear(d_cond, d_cond),
        )
        self.class_embed = nn.Embedding(num_classes + 1, d_cond)

        half = num_layers // 2
        self.in_blocks = nn.ModuleList([
            DiTBlock(d_model, num_heads, d_ff, d_cond, dropout)
            for _ in range(half)
        ])
        self.mid_block = DiTBlock(d_model, num_heads, d_ff, d_cond, dropout)
        self.out_blocks = nn.ModuleList([
            DiTBlock(d_model, num_heads, d_ff, d_cond, dropout)
            for _ in range(half)
        ])
        self.skip_projs = nn.ModuleList([
            nn.Linear(d_model * 2, d_model)
            for _ in range(half)
        ])

        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.final_adaln = nn.Sequential(nn.SiLU(), nn.Linear(d_cond, 2 * d_model))
        nn.init.zeros_(self.final_adaln[1].weight)
        nn.init.zeros_(self.final_adaln[1].bias)
        self.final_proj = nn.Linear(d_model, patch_dim)
        nn.init.zeros_(self.final_proj.weight)
        nn.init.zeros_(self.final_proj.bias)

    def patchify(self, x):
        B, C, H, W = x.shape
        p = self.patch_size
        x = x.reshape(B, C, H // p, p, W // p, p)
        x = x.permute(0, 2, 4, 1, 3, 5).reshape(B, -1, C * p * p)
        return x

    def unpatchify(self, x):
        B = x.shape[0]
        p = self.patch_size
        h = w = self.img_size // p
        C = self.in_channels
        x = x.reshape(B, h, w, C, p, p)
        x = x.permute(0, 3, 1, 4, 2, 5).reshape(B, C, self.img_size, self.img_size)
        return x

    def forward(self, x, t, y):
        h = self.patch_embed(self.patchify(x)) + self.pos_embed
        cond = self.time_embed(t) + self.class_embed(y)

        # encoder path -- store skip activations
        skips = []
        for blk in self.in_blocks:
            h = blk(h, cond)
            skips.append(h)

        # middle
        h = self.mid_block(h, cond)

        # decoder path -- concat skip connections
        for blk, skip_proj in zip(self.out_blocks, self.skip_projs):
            h = skip_proj(torch.cat([h, skips.pop()], dim=-1))
            h = blk(h, cond)

        gamma, beta = self.final_adaln(cond).chunk(2, dim=-1)
        h = self.final_norm(h) * (1 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        h = self.final_proj(h)
        return self.unpatchify(h)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=2048)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--img_size', type=int, default=32)
    parser.add_argument('--patch_size', type=int, default=4)
    parser.add_argument('--d_model', type=int, default=256)
    parser.add_argument('--num_heads', type=int, default=4)
    parser.add_argument('--num_layers', type=int, default=6)
    parser.add_argument('--d_ff', type=int, default=0)
    parser.add_argument('--schedule', type=str, default='linear')
    parser.add_argument('--prediction', type=str, default='epsilon')
    parser.add_argument('--timesteps', type=int, default=1000)
    parser.add_argument('--loss_weight', type=str, default='uniform')
    parser.add_argument('--ema_decay', type=float, default=0.9999)
    parser.add_argument('--dataset', type=str, default='mnist')
    parser.add_argument('--tag', type=str, default='')
    args = parser.parse_args()

    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.benchmark = True
    device = torch.device('cuda')

    data_dir = 'data'
    os.makedirs(data_dir, exist_ok=True)
    transform = transforms.Compose([transforms.Resize(args.img_size), transforms.ToTensor()])

    if args.dataset == 'emnist':
        train_data = torchvision.datasets.EMNIST(data_dir, split='byclass', train=True, download=True, transform=transform)
        val_data = torchvision.datasets.EMNIST(data_dir, split='byclass', train=False, download=True, transform=transform)
        num_classes = 62
    else:
        train_data = torchvision.datasets.MNIST(data_dir, train=True, download=True, transform=transform)
        val_data = torchvision.datasets.MNIST(data_dir, train=False, download=True, transform=transform)
        num_classes = 10

    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=2,
                              pin_memory=True, drop_last=True, persistent_workers=True)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, num_workers=2,
                            pin_memory=True, persistent_workers=True)

    d_ff = args.d_ff if args.d_ff > 0 else args.d_model * 4
    model = UViTDiT(img_size=args.img_size, patch_size=args.patch_size,
                    d_model=args.d_model, num_heads=args.num_heads,
                    num_layers=args.num_layers, d_ff=d_ff, num_classes=num_classes).to(device)
    model = torch.compile(model)
    params = sum(p.numel() for p in model.parameters())

    ema = EMA(model, decay=args.ema_decay)
    diffusion = DiffusionV2(num_steps=args.timesteps, schedule=args.schedule,
                            prediction=args.prediction, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    tag = args.tag or f'uvit_{args.schedule}_{args.prediction}_d{args.d_model}_L{args.num_layers}'
    print(f'[{tag}] params={params:,} img={args.img_size} patch={args.patch_size} T={args.timesteps}')

    best_val = float('inf')
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, diffusion, train_loader, optimizer, device,
                                     loss_weighting=args.loss_weight)
        val_loss = validate_model(model, diffusion, val_loader, device)
        ema.update(model)
        scheduler.step()

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), f'best_{tag}.pt')

        if epoch % 5 == 0 or epoch == 1 or epoch == args.epochs:
            elapsed = time.time() - start_time
            print(f'  epoch {epoch:3d} | train {train_loss:.4f} | val {val_loss:.4f} | {elapsed:.0f}s')

    save_grid(ema.shadow, diffusion, device, f'samples_{tag}.png', num_classes=num_classes, cfg=3.0)
    print(f'  saved samples_{tag}.png | best_val={best_val:.4f} | total={time.time()-start_time:.0f}s')
