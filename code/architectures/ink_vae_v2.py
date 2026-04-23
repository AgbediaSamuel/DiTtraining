"""
InkVAE v2: Sequence-latent VAE for stroke sequences.
Key improvements over v1:
  - Encoder produces a SEQUENCE of latent tokens (not a single vector)
  - Decoder uses 20-component GMM for (dx,dy) + categorical pen state
  - Masked operations (no pooling over padding)
  - Style classifier on mean-pooled latent for auxiliary loss
  - Temporal downsampling via strided convolutions
Inspired by DiffInk (Pan et al., ICLR 2026).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import os
from torch.utils.data import Dataset, DataLoader


class StrokeDatasetV2(Dataset):
    """Dataset of stroke sequences in stroke-3 format with augmentation support."""
    def __init__(self, samples, max_len=2000, augment_fn=None):
        self.data = []
        self.writer_ids = []
        self.texts = []
        self.max_len = max_len
        self.augment_fn = augment_fn

        all_writers = sorted(set(s['writer_id'] for s in samples if s['writer_id'] != 'unknown'))
        self.writer_to_idx = {w: i for i, w in enumerate(all_writers)}
        self.num_writers = len(all_writers)

        for s in samples:
            stroke3 = s['stroke3']
            if len(stroke3) > max_len:
                stroke3 = stroke3[:max_len]
            self.data.append(stroke3)
            wid = s['writer_id']
            self.writer_ids.append(self.writer_to_idx.get(wid, -1))
            self.texts.append(s.get('text', ''))

        all_deltas = np.concatenate([d[:, :2] for d in self.data])
        self.mean = all_deltas.mean(axis=0)
        self.std = all_deltas.std(axis=0)
        self.std[self.std < 1e-6] = 1.0

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        stroke3 = self.data[idx].copy()
        
        # apply augmentation if provided
        if self.augment_fn is not None:
            stroke3 = self.augment_fn(stroke3)
            if len(stroke3) > self.max_len:
                stroke3 = stroke3[:self.max_len]
        
        seq_len = len(stroke3)
        stroke3[:, :2] = (stroke3[:, :2] - self.mean) / self.std

        padded = np.zeros((self.max_len, 3), dtype=np.float32)
        padded[:seq_len] = stroke3
        padded[seq_len:, 2] = 1.0

        return (torch.tensor(padded),
                torch.tensor(seq_len, dtype=torch.long),
                torch.tensor(self.writer_ids[idx], dtype=torch.long))


class InkEncoderV2(nn.Module):
    """1D conv encoder producing a sequence of latent tokens.
    Temporal downsampling via strided convolutions."""
    def __init__(self, d_input=3, dims=(128, 256), d_z=256, downsample=8):
        super().__init__()
        self.downsample = downsample
        
        layers = []
        in_ch = d_input
        # build conv layers with progressive downsampling
        # downsample=8 means 3 stride-2 layers
        n_stride2 = int(math.log2(downsample))
        
        for i, out_ch in enumerate(dims):
            stride = 2 if i < n_stride2 else 1
            layers.extend([
                nn.Conv1d(in_ch, out_ch, kernel_size=5, stride=stride, padding=2),
                nn.GroupNorm(min(8, out_ch), out_ch),
                nn.SiLU(),
            ])
            in_ch = out_ch
        
        # final projection to latent dim
        layers.extend([
            nn.Conv1d(in_ch, d_z, kernel_size=3, stride=2 if n_stride2 > len(dims) else 1, padding=1),
            nn.GroupNorm(min(8, d_z), d_z),
            nn.SiLU(),
        ])
        
        self.conv = nn.Sequential(*layers)
        self.fc_mu = nn.Conv1d(d_z, d_z, kernel_size=1)
        self.fc_logvar = nn.Conv1d(d_z, d_z, kernel_size=1)

    def forward(self, x, lengths):
        # x: (B, T, 3) -> (B, 3, T)
        h = self.conv(x.permute(0, 2, 1))  # (B, d_z, T//downsample)
        
        # create mask for downsampled lengths
        ds_lengths = (lengths.float() / self.downsample).ceil().long().clamp(min=1)
        T_ds = h.shape[2]
        mask = torch.arange(T_ds, device=h.device).unsqueeze(0) < ds_lengths.unsqueeze(1)
        
        # zero out padding in latent space
        h = h * mask.unsqueeze(1).float()
        
        mu = self.fc_mu(h)       # (B, d_z, T_ds)
        logvar = self.fc_logvar(h)  # (B, d_z, T_ds)
        
        return mu.permute(0, 2, 1), logvar.permute(0, 2, 1), ds_lengths  # (B, T_ds, d_z)


class GMMOutput(nn.Module):
    """Gaussian Mixture Model output layer for (dx, dy) + pen state.
    Output per timestep: M*(2 means + 2 stds + 1 corr + 1 logweight) + 3 pen logits
    = 6M + 3"""
    def __init__(self, d_input, num_mixtures=20):
        super().__init__()
        self.M = num_mixtures
        self.out_dim = 6 * num_mixtures + 3
        self.proj = nn.Linear(d_input, self.out_dim)
    
    def forward(self, h):
        # h: (B, T, d_input) -> (B, T, 6M+3)
        out = self.proj(h)
        return out
    
    def parse_output(self, out):
        """Parse GMM parameters from network output."""
        M = self.M
        # split: pi(M), mu_x(M), mu_y(M), sigma_x(M), sigma_y(M), rho(M), pen(3)
        pi = out[:, :, :M]
        mu_x = out[:, :, M:2*M]
        mu_y = out[:, :, 2*M:3*M]
        sigma_x = torch.exp(out[:, :, 3*M:4*M].clamp(-5, 5))
        sigma_y = torch.exp(out[:, :, 4*M:5*M].clamp(-5, 5))
        rho = torch.tanh(out[:, :, 5*M:6*M])
        pen_logits = out[:, :, 6*M:]
        
        return pi, mu_x, mu_y, sigma_x, sigma_y, rho, pen_logits


class InkDecoderV2(nn.Module):
    """1D conv decoder from latent token sequence to GMM parameters.
    Temporal upsampling via transposed convolutions."""
    def __init__(self, d_z=256, dims=(256, 128), max_len=2000, 
                 downsample=8, num_mixtures=20):
        super().__init__()
        self.max_len = max_len
        self.downsample = downsample
        self.M = num_mixtures
        
        n_stride2 = int(math.log2(downsample))
        
        layers = []
        in_ch = d_z
        for i, out_ch in enumerate(dims):
            stride = 2 if i < n_stride2 else 1
            if stride == 2:
                layers.extend([
                    nn.ConvTranspose1d(in_ch, out_ch, kernel_size=4, stride=2, padding=1),
                    nn.GroupNorm(min(8, out_ch), out_ch),
                    nn.SiLU(),
                ])
            else:
                layers.extend([
                    nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1),
                    nn.GroupNorm(min(8, out_ch), out_ch),
                    nn.SiLU(),
                ])
            in_ch = out_ch
        
        # remaining upsampling if needed
        remaining = n_stride2 - len(dims)
        for i in range(max(0, remaining)):
            layers.extend([
                nn.ConvTranspose1d(in_ch, in_ch, kernel_size=4, stride=2, padding=1),
                nn.GroupNorm(min(8, in_ch), in_ch),
                nn.SiLU(),
            ])
        
        self.deconv = nn.Sequential(*layers)
        self.gmm_head = GMMOutput(in_ch, num_mixtures)

    def forward(self, z):
        # z: (B, T_ds, d_z) -> (B, d_z, T_ds)
        h = self.deconv(z.permute(0, 2, 1))
        
        # trim or pad to max_len
        if h.shape[2] > self.max_len:
            h = h[:, :, :self.max_len]
        elif h.shape[2] < self.max_len:
            pad = self.max_len - h.shape[2]
            h = F.pad(h, (0, pad))
        
        # (B, C, T) -> (B, T, C)
        h = h.permute(0, 2, 1)
        gmm_out = self.gmm_head(h)
        return gmm_out


class StyleClassifierV2(nn.Module):
    """Writer style classifier from mean-pooled latent tokens."""
    def __init__(self, d_z=256, num_writers=200):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(d_z, 256),
            nn.SiLU(),
            nn.Linear(256, num_writers),
        )

    def forward(self, z, lengths):
        # z: (B, T_ds, d_z), lengths: (B,) downsampled lengths
        # masked mean pooling
        mask = torch.arange(z.shape[1], device=z.device).unsqueeze(0) < lengths.unsqueeze(1)
        z_masked = z * mask.unsqueeze(2).float()
        z_mean = z_masked.sum(dim=1) / lengths.unsqueeze(1).float().clamp(min=1)
        return self.fc(z_mean)


class InkVAEv2(nn.Module):
    """Full InkVAE v2 with token-sequence latent space."""
    def __init__(self, d_z=256, dims_enc=(128, 256), dims_dec=(256, 128),
                 max_len=2000, downsample=8, num_mixtures=20, num_writers=200):
        super().__init__()
        self.encoder = InkEncoderV2(d_z=d_z, dims=dims_enc, downsample=downsample)
        self.decoder = InkDecoderV2(d_z=d_z, dims=dims_dec, max_len=max_len,
                                     downsample=downsample, num_mixtures=num_mixtures)
        self.style_head = StyleClassifierV2(d_z=d_z, num_writers=num_writers)
        self.d_z = d_z
        self.downsample = downsample
        self.num_mixtures = num_mixtures

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x, lengths):
        mu, logvar, ds_lengths = self.encoder(x, lengths)
        z = self.reparameterize(mu, logvar)
        gmm_out = self.decoder(z)
        style_logits = self.style_head(z, ds_lengths)
        return gmm_out, mu, logvar, z, ds_lengths, style_logits

    def encode(self, x, lengths):
        """Encode to latent token sequence (for diffusion training or style reference)."""
        mu, logvar, ds_lengths = self.encoder(x, lengths)
        z = self.reparameterize(mu, logvar)
        return z, ds_lengths

    def encode_style(self, x, lengths):
        """Encode and mean-pool for style vector."""
        z, ds_lengths = self.encode(x, lengths)
        mask = torch.arange(z.shape[1], device=z.device).unsqueeze(0) < ds_lengths.unsqueeze(1)
        z_masked = z * mask.unsqueeze(2).float()
        style = z_masked.sum(dim=1) / ds_lengths.unsqueeze(1).float().clamp(min=1)
        return style  # (B, d_z)


def gmm_loss(gmm_out, target, lengths, max_len, num_mixtures=20):
    """Negative log-likelihood of target under the predicted GMM + pen CE."""
    gmm_head = GMMOutput(1, num_mixtures)  # just for parsing
    gmm_head.M = num_mixtures
    
    M = num_mixtures
    pi = gmm_out[:, :, :M]
    mu_x = gmm_out[:, :, M:2*M]
    mu_y = gmm_out[:, :, 2*M:3*M]
    sigma_x = torch.exp(gmm_out[:, :, 3*M:4*M].clamp(-5, 5))
    sigma_y = torch.exp(gmm_out[:, :, 4*M:5*M].clamp(-5, 5))
    rho = torch.tanh(gmm_out[:, :, 5*M:6*M])
    pen_logits = gmm_out[:, :, 6*M:]
    
    # target coordinates and pen state
    dx = target[:, :, 0].unsqueeze(2)  # (B, T, 1)
    dy = target[:, :, 1].unsqueeze(2)
    pen_target = target[:, :, 2].long()  # 0 or 1
    
    # bivariate gaussian log-likelihood
    z_x = (dx - mu_x) / (sigma_x + 1e-6)
    z_y = (dy - mu_y) / (sigma_y + 1e-6)
    z_xy = z_x ** 2 + z_y ** 2 - 2 * rho * z_x * z_y
    denom = 1 - rho ** 2 + 1e-6
    
    log_norm = -math.log(2 * math.pi) - torch.log(sigma_x + 1e-6) - torch.log(sigma_y + 1e-6) - 0.5 * torch.log(denom + 1e-6)
    log_exp = -0.5 * z_xy / denom
    
    log_gaussian = log_norm + log_exp  # (B, T, M)
    log_pi = F.log_softmax(pi, dim=2)
    log_prob = torch.logsumexp(log_pi + log_gaussian, dim=2)  # (B, T)
    
    # mask for valid timesteps
    mask = torch.arange(max_len, device=target.device).unsqueeze(0) < lengths.unsqueeze(1)
    mask_float = mask.float()
    
    # coordinate NLL
    coord_loss = -(log_prob * mask_float).sum() / mask_float.sum()
    
    # pen state loss (binary CE)
    pen_loss = F.binary_cross_entropy_with_logits(
        pen_logits[:, :, 0], target[:, :, 2], reduction='none'
    )
    pen_loss = (pen_loss * mask_float).sum() / mask_float.sum()
    
    return coord_loss, pen_loss


def ink_vae_v2_loss(gmm_out, target, lengths, mu, logvar, ds_lengths,
                    style_logits, writer_ids, max_len, num_mixtures=20,
                    kl_weight=1e-5, style_weight=0.1):
    """Combined loss: GMM NLL + KL + style classification."""
    coord_loss, pen_loss = gmm_loss(gmm_out, target, lengths, max_len, num_mixtures)
    
    # KL divergence (per-token, then average over valid tokens)
    kl_per_token = -0.5 * (1 + logvar - mu ** 2 - logvar.exp())  # (B, T_ds, d_z)
    kl_mask = torch.arange(mu.shape[1], device=mu.device).unsqueeze(0) < ds_lengths.unsqueeze(1)
    kl = (kl_per_token.sum(dim=2) * kl_mask.float()).sum() / kl_mask.float().sum()
    
    # style classification loss
    known = writer_ids >= 0
    if known.any():
        style_loss = F.cross_entropy(style_logits[known], writer_ids[known])
    else:
        style_loss = torch.tensor(0.0, device=target.device)
    
    total = coord_loss + 2.0 * pen_loss + kl_weight * kl + style_weight * style_loss
    
    return total, coord_loss.item(), pen_loss.item(), kl.item(), style_loss.item()


def train_ink_vae_v2(model, loader, optimizer, device, max_len, kl_weight=1e-5):
    model.train()
    total_loss = 0
    total_coord = 0
    total_pen = 0
    total_kl = 0
    total_style = 0
    n = 0

    for strokes, lengths, writer_ids in loader:
        strokes = strokes.to(device)
        lengths = lengths.to(device)
        writer_ids = writer_ids.to(device)

        gmm_out, mu, logvar, z, ds_lengths, style_logits = model(strokes, lengths)
        loss, cl, pl, kl, sl = ink_vae_v2_loss(
            gmm_out, strokes, lengths, mu, logvar, ds_lengths,
            style_logits, writer_ids, max_len, model.num_mixtures,
            kl_weight
        )

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        total_coord += cl
        total_pen += pl
        total_kl += kl
        total_style += sl
        n += 1

    return total_loss / n, total_coord / n, total_pen / n, total_kl / n, total_style / n


@torch.no_grad()
def sample_from_gmm(gmm_out, num_mixtures=20, temperature=0.5):
    """Sample (dx, dy, pen) from GMM output."""
    M = num_mixtures
    pi = gmm_out[:, :, :M]
    mu_x = gmm_out[:, :, M:2*M]
    mu_y = gmm_out[:, :, 2*M:3*M]
    sigma_x = torch.exp(gmm_out[:, :, 3*M:4*M].clamp(-5, 5)) * temperature
    sigma_y = torch.exp(gmm_out[:, :, 4*M:5*M].clamp(-5, 5)) * temperature
    rho = torch.tanh(gmm_out[:, :, 5*M:6*M])
    pen_logits = gmm_out[:, :, 6*M:]
    
    B, T, _ = pi.shape
    
    # sample mixture component
    comp = torch.distributions.Categorical(logits=pi / temperature).sample()  # (B, T)
    
    # gather params for selected component
    idx = comp.unsqueeze(2)  # (B, T, 1)
    mx = mu_x.gather(2, idx).squeeze(2)
    my = mu_y.gather(2, idx).squeeze(2)
    sx = sigma_x.gather(2, idx).squeeze(2)
    sy = sigma_y.gather(2, idx).squeeze(2)
    r = rho.gather(2, idx).squeeze(2)
    
    # sample from bivariate gaussian
    z1 = torch.randn_like(mx)
    z2 = torch.randn_like(my)
    dx = mx + sx * z1
    dy = my + sy * (r * z1 + torch.sqrt((1 - r**2).clamp(min=1e-6)) * z2)
    
    # sample pen state
    pen = (torch.sigmoid(pen_logits[:, :, 0]) > 0.5).float()
    
    return torch.stack([dx, dy, pen], dim=2)  # (B, T, 3)


if __name__ == '__main__':
    import argparse
    import sys
    import time
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from iam_parser import load_iam_ondb
    from augment import augment_stroke3, augment_strokes_batch
    from collections import defaultdict
    import random

    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='../iam_ondb')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--d_z', type=int, default=256)
    parser.add_argument('--max_len', type=int, default=2000)
    parser.add_argument('--downsample', type=int, default=8)
    parser.add_argument('--num_mixtures', type=int, default=20)
    parser.add_argument('--kl_weight', type=float, default=1e-5)
    parser.add_argument('--augment_x', type=int, default=10)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    samples = load_iam_ondb(args.data_dir, max_seq_len=args.max_len)
    
    # augment
    if args.augment_x > 1:
        print(f'Augmenting {len(samples)} samples by {args.augment_x}x...')
        samples = augment_strokes_batch(samples, multiplier=args.augment_x)
        print(f'  Augmented to {len(samples)} samples')

    # train/val split by samples within each writer
    random.seed(42)
    by_writer = defaultdict(list)
    for s in samples:
        by_writer[s['writer_id']].append(s)

    train_samples = []
    val_samples = []
    for wid, writer_samples in by_writer.items():
        random.shuffle(writer_samples)
        split = max(1, int(0.8 * len(writer_samples)))
        train_samples.extend(writer_samples[:split])
        val_samples.extend(writer_samples[split:])

    print(f'Split: {len(train_samples)} train, {len(val_samples)} val ({len(by_writer)} writers)')

    # on-the-fly augmentation for training
    train_ds = StrokeDatasetV2(train_samples, max_len=args.max_len, augment_fn=augment_stroke3)
    val_ds = StrokeDatasetV2(val_samples, max_len=args.max_len)
    val_ds.mean = train_ds.mean
    val_ds.std = train_ds.std
    val_ds.writer_to_idx = train_ds.writer_to_idx

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=2)

    print(f'Train: {len(train_ds)}, Val: {len(val_ds)}, Writers: {train_ds.num_writers}')

    model = InkVAEv2(
        d_z=args.d_z, max_len=args.max_len, downsample=args.downsample,
        num_mixtures=args.num_mixtures, num_writers=train_ds.num_writers
    ).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f'InkVAE v2: {params:,} params (d_z={args.d_z}, ds={args.downsample}, M={args.num_mixtures})')

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    exp_dir = os.path.dirname(os.path.abspath(__file__))
    best_val = float('inf')
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        loss, cl, pl, kl, sl = train_ink_vae_v2(
            model, train_loader, optimizer, device, args.max_len, args.kl_weight
        )
        scheduler.step()

        if epoch % 5 == 0 or epoch == 1:
            elapsed = time.time() - start
            print(f'Epoch {epoch:3d} | loss={loss:.4f} coord={cl:.4f} pen={pl:.4f} kl={kl:.2f} style={sl:.4f} | {elapsed:.0f}s')

        if loss < best_val:
            best_val = loss
            torch.save(model.state_dict(), os.path.join(exp_dir, 'best_ink_vae_v2.pt'))

    print(f'Done! Best loss: {best_val:.4f}, total: {time.time()-start:.0f}s')
    print(f'Params: {params:,}')
