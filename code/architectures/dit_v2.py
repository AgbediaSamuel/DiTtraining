"""
DiT v2: Full-featured Diffusion Transformer for hyperparameter sweeps.
Supports: cosine/linear beta schedule, epsilon/v-prediction, EMA,
DDIM sampling, min-SNR loss weighting, configurable patch size.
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


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        emb = math.log(10000) / (half - 1)
        emb = torch.exp(torch.arange(half, device=t.device, dtype=torch.float32) * -emb)
        emb = t.float().unsqueeze(1) * emb.unsqueeze(0)
        return torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)


class DiTBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, d_cond, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.adaln = nn.Sequential(nn.SiLU(), nn.Linear(d_cond, 6 * d_model))
        nn.init.zeros_(self.adaln[1].weight)
        nn.init.zeros_(self.adaln[1].bias)

    def forward(self, x, cond):
        gamma1, beta1, alpha1, gamma2, beta2, alpha2 = self.adaln(cond).chunk(6, dim=-1)
        h = self.norm1(x) * (1 + gamma1.unsqueeze(1)) + beta1.unsqueeze(1)
        h, _ = self.attn(h, h, h)
        x = x + alpha1.unsqueeze(1) * h
        h = self.norm2(x) * (1 + gamma2.unsqueeze(1)) + beta2.unsqueeze(1)
        h = self.ffn(h)
        x = x + alpha2.unsqueeze(1) * h
        return x


class DiTv2(nn.Module):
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

        self.blocks = nn.ModuleList([
            DiTBlock(d_model, num_heads, d_ff, d_cond, dropout)
            for _ in range(num_layers)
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
        for block in self.blocks:
            h = block(h, cond)
        gamma, beta = self.final_adaln(cond).chunk(2, dim=-1)
        h = self.final_norm(h) * (1 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        h = self.final_proj(h)
        return self.unpatchify(h)


class EMA:
    def __init__(self, model, decay=0.9999):
        self.decay = decay
        self.shadow = copy.deepcopy(model)
        self.shadow.eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    def update(self, model):
        with torch.no_grad():
            for s, p in zip(self.shadow.parameters(), model.parameters()):
                s.data.mul_(self.decay).add_(p.data, alpha=1 - self.decay)

    def __call__(self, *args, **kwargs):
        return self.shadow(*args, **kwargs)

    def forward(self, *args, **kwargs):
        return self.shadow(*args, **kwargs)

    def eval(self):
        self.shadow.eval()
        return self

    def train(self, mode=True):
        return self

    def state_dict(self):
        return self.shadow.state_dict()

    def load_state_dict(self, state_dict):
        self.shadow.load_state_dict(state_dict)

    def to(self, device):
        self.shadow.to(device)
        return self

    def __getattr__(self, name):
        # proxy attribute access to shadow model
        return getattr(self.shadow, name)


def cosine_beta_schedule(T, s=0.008):
    t = torch.linspace(0, T, T + 1)
    f = torch.cos((t / T + s) / (1 + s) * math.pi / 2) ** 2
    alphas_cumprod = f / f[0]
    betas = 1 - alphas_cumprod[1:] / alphas_cumprod[:-1]
    return torch.clamp(betas, 0, 0.999)


def linear_beta_schedule(T, beta_start=1e-4, beta_end=0.02):
    return torch.linspace(beta_start, beta_end, T)


class DiffusionV2:
    def __init__(self, num_steps=1000, schedule='cosine', prediction='epsilon', device='cpu'):
        self.num_steps = num_steps
        self.prediction = prediction
        self.device = device

        if schedule == 'cosine':
            betas = cosine_beta_schedule(num_steps).to(device)
        else:
            betas = linear_beta_schedule(num_steps).to(device)

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.tensor([1.0], device=device), alphas_cumprod[:-1]])

        self.betas = betas
        self.alphas = alphas
        self.alphas_cumprod = alphas_cumprod
        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / alphas_cumprod - 1)
        self.posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.posterior_mean_coef1 = betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.posterior_mean_coef2 = (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod)
        self.snr = alphas_cumprod / (1.0 - alphas_cumprod)

    def q_sample(self, x0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_alpha = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alpha = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        x_t = sqrt_alpha * x0 + sqrt_one_minus_alpha * noise

        if self.prediction == 'v':
            target = sqrt_alpha * noise - sqrt_one_minus_alpha * x0
        else:
            target = noise
        return x_t, target

    def get_loss_weight(self, t, method='uniform', gamma=5.0):
        if method == 'uniform':
            return torch.ones_like(t, dtype=torch.float32)
        elif method == 'min_snr':
            snr_t = self.snr[t]
            return torch.clamp(snr_t, max=gamma) / snr_t

    def predict_x0(self, x_t, t, model_out):
        sqrt_recip = self.sqrt_recip_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_recipm1 = self.sqrt_recipm1_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_alpha = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)

        if self.prediction == 'v':
            return sqrt_alpha * x_t - sqrt_one_minus * model_out
        else:
            return sqrt_recip * x_t - sqrt_recipm1 * model_out

    def predict_noise(self, x_t, t, model_out):
        sqrt_alpha = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)

        if self.prediction == 'v':
            return sqrt_alpha * model_out + sqrt_one_minus * x_t
        else:
            return model_out

    @torch.no_grad()
    def ddim_sample(self, model, num_samples, y, num_steps=50, cfg_scale=3.0, eta=0.0):
        x = torch.randn(num_samples, 1, model.img_size, model.img_size, device=self.device)

        step_size = self.num_steps // num_steps
        timesteps = list(range(0, self.num_steps, step_size))[::-1]

        for i, t in enumerate(timesteps):
            t_tensor = torch.full((num_samples,), t, device=self.device, dtype=torch.long)

            if cfg_scale > 0:
                out_cond = model(x, t_tensor, y)
                out_uncond = model(x, t_tensor, torch.full_like(y, model.num_classes))
                model_out = out_uncond + cfg_scale * (out_cond - out_uncond)
            else:
                model_out = model(x, t_tensor, y)

            x0_pred = self.predict_x0(x, t, model_out).clamp(-1, 1)
            eps_pred = self.predict_noise(x, t, model_out)

            if i < len(timesteps) - 1:
                t_next = timesteps[i + 1]
                alpha_t = self.alphas_cumprod[t]
                alpha_next = self.alphas_cumprod[t_next]
                sigma = eta * torch.sqrt((1 - alpha_next) / (1 - alpha_t) * (1 - alpha_t / alpha_next))
                x = torch.sqrt(alpha_next) * x0_pred + torch.sqrt(1 - alpha_next - sigma**2) * eps_pred
                if eta > 0:
                    x = x + sigma * torch.randn_like(x)
            else:
                x = x0_pred

        return x.clamp(-1, 1)

    @torch.no_grad()
    def sample(self, model, num_samples, y, method='ddim', num_steps=50, cfg_scale=3.0):
        return self.ddim_sample(model, num_samples, y, num_steps=num_steps, cfg_scale=cfg_scale)


def train_one_epoch(model, diffusion, loader, optimizer, device, p_uncond=0.1, loss_weighting='uniform'):
    model.train()
    total_loss = 0
    n = 0
    for images, labels in loader:
        images = images.to(device) * 2 - 1
        labels = labels.to(device)
        drop = torch.rand(labels.shape[0], device=device) < p_uncond
        labels = torch.where(drop, torch.full_like(labels, model.num_classes), labels)

        t = torch.randint(0, diffusion.num_steps, (images.shape[0],), device=device)
        noisy, target = diffusion.q_sample(images, t)

        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            pred = model(noisy, t, labels)
            loss_per_sample = F.mse_loss(pred, target, reduction='none').mean(dim=[1, 2, 3])
            weights = diffusion.get_loss_weight(t, method=loss_weighting)
            loss = (loss_per_sample * weights).mean()

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        n += 1
    return total_loss / n


@torch.no_grad()
def validate_model(model, diffusion, loader, device):
    model.eval()
    total_loss = 0
    n = 0
    for images, labels in loader:
        images = images.to(device) * 2 - 1
        labels = labels.to(device)
        t = torch.randint(0, diffusion.num_steps, (images.shape[0],), device=device)
        noisy, target = diffusion.q_sample(images, t)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            pred = model(noisy, t, labels)
            loss = F.mse_loss(pred, target)
        total_loss += loss.item()
        n += 1
    return total_loss / n


def save_grid(model, diffusion, device, path, num_classes=10, cols=4, cfg=3.0, sample_steps=50):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    model.eval()
    rows = min(num_classes, 12)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.5, rows * 1.5))
    for r in range(rows):
        y = torch.full((cols,), r, device=device, dtype=torch.long)
        samples = diffusion.sample(model, cols, y, method='ddim', num_steps=sample_steps, cfg_scale=cfg)
        samples = (samples + 1) / 2
        for c in range(cols):
            ax = axes[r, c] if rows > 1 else axes[c]
            ax.imshow(samples[c, 0].cpu().numpy(), cmap='gray', vmin=0, vmax=1)
            ax.axis('off')
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=2048)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--img_size', type=int, default=32)
    parser.add_argument('--patch_size', type=int, default=4)
    parser.add_argument('--d_model', type=int, default=256)
    parser.add_argument('--num_heads', type=int, default=4)
    parser.add_argument('--num_layers', type=int, default=6)
    parser.add_argument('--d_ff', type=int, default=0, help='0 = 4*d_model')
    parser.add_argument('--schedule', type=str, default='cosine', choices=['cosine', 'linear'])
    parser.add_argument('--prediction', type=str, default='epsilon', choices=['epsilon', 'v'])
    parser.add_argument('--timesteps', type=int, default=1000)
    parser.add_argument('--loss_weight', type=str, default='uniform', choices=['uniform', 'min_snr'])
    parser.add_argument('--ema_decay', type=float, default=0.9999)
    parser.add_argument('--dataset', type=str, default='mnist', choices=['mnist', 'emnist'])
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
    model = DiTv2(img_size=args.img_size, patch_size=args.patch_size,
                  d_model=args.d_model, num_heads=args.num_heads,
                  num_layers=args.num_layers, d_ff=d_ff, num_classes=num_classes).to(device)
    model = torch.compile(model)
    params = sum(p.numel() for p in model.parameters())

    ema = EMA(model, decay=args.ema_decay)
    diffusion = DiffusionV2(num_steps=args.timesteps, schedule=args.schedule,
                            prediction=args.prediction, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    tag = args.tag or f'{args.schedule}_{args.prediction}_p{args.patch_size}_d{args.d_model}_L{args.num_layers}'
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
