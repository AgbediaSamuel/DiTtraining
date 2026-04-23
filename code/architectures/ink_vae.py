"""
InkVAE: 1D Convolutional VAE for stroke sequences.
Encodes handwriting strokes into a latent space with
OCR and style classification auxiliary losses.
Inspired by DiffInk (Pan et al., ICLR 2026).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import os
from torch.utils.data import Dataset, DataLoader


class StrokeDataset(Dataset):
    """Dataset of stroke sequences in stroke-3 format."""
    def __init__(self, samples, max_len=500):
        self.data = []
        self.writer_ids = []
        self.texts = []
        self.max_len = max_len

        # collect all writer IDs for classification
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

        # compute normalization stats
        all_deltas = np.concatenate([d[:, :2] for d in self.data])
        self.mean = all_deltas.mean(axis=0)
        self.std = all_deltas.std(axis=0)
        self.std[self.std < 1e-6] = 1.0

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        stroke3 = self.data[idx].copy()
        seq_len = len(stroke3)

        # normalize offsets
        stroke3[:, :2] = (stroke3[:, :2] - self.mean) / self.std

        # pad to max_len
        padded = np.zeros((self.max_len, 3), dtype=np.float32)
        padded[:seq_len] = stroke3
        padded[seq_len:, 2] = 1.0  # pen up for padding

        return (torch.tensor(padded),
                torch.tensor(seq_len, dtype=torch.long),
                torch.tensor(self.writer_ids[idx], dtype=torch.long))


class InkEncoder(nn.Module):
    """1D convolutional encoder for stroke sequences."""
    def __init__(self, d_input=3, d_hidden=256, d_z=128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(d_input, 64, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, d_hidden, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(d_hidden),
            nn.ReLU(),
            nn.Conv1d(d_hidden, d_hidden, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(d_hidden),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(d_hidden, d_z)
        self.fc_logvar = nn.Linear(d_hidden, d_z)

    def forward(self, x, lengths):
        # x: (B, T, 3) -> (B, 3, T)
        h = self.conv(x.permute(0, 2, 1))
        # global average pool over time
        h = h.mean(dim=2)
        return self.fc_mu(h), self.fc_logvar(h)


class InkDecoder(nn.Module):
    """1D convolutional decoder for stroke sequences.
    Outputs parameters for GMM (coordinates) + pen state."""
    def __init__(self, d_z=128, d_hidden=256, max_len=500, num_mixtures=5):
        super().__init__()
        self.max_len = max_len
        self.M = num_mixtures
        self.d_hidden = d_hidden

        # project z to initial sequence
        self.fc = nn.Linear(d_z, d_hidden * (max_len // 8))
        self.seq_len_factor = max_len // 8

        self.deconv = nn.Sequential(
            nn.ConvTranspose1d(d_hidden, d_hidden, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(d_hidden),
            nn.ReLU(),
            nn.ConvTranspose1d(d_hidden, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.ConvTranspose1d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
        )

        # output: dx, dy (direct regression) + pen logit
        self.out_proj = nn.Linear(64, 3)

    def forward(self, z):
        B = z.shape[0]
        h = self.fc(z).view(B, self.d_hidden, self.seq_len_factor)
        h = self.deconv(h)

        # trim or pad to max_len
        if h.shape[2] > self.max_len:
            h = h[:, :, :self.max_len]
        elif h.shape[2] < self.max_len:
            pad = self.max_len - h.shape[2]
            h = F.pad(h, (0, pad))

        # (B, 64, T) -> (B, T, 64) -> (B, T, 3)
        h = h.permute(0, 2, 1)
        out = self.out_proj(h)

        # split into dx, dy (regression) and pen_logit
        coords = out[:, :, :2]
        pen_logit = out[:, :, 2]

        return coords, pen_logit


class StyleClassifier(nn.Module):
    """Writer style classifier from latent z."""
    def __init__(self, d_z=128, num_writers=200):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(d_z, 256),
            nn.ReLU(),
            nn.Linear(256, num_writers),
        )

    def forward(self, z):
        return self.fc(z)


class InkVAE(nn.Module):
    """Full InkVAE with optional style classifier."""
    def __init__(self, d_z=128, d_hidden=256, max_len=500, num_writers=200):
        super().__init__()
        self.encoder = InkEncoder(d_z=d_z, d_hidden=d_hidden)
        self.decoder = InkDecoder(d_z=d_z, d_hidden=d_hidden, max_len=max_len)
        self.style_head = StyleClassifier(d_z=d_z, num_writers=num_writers)
        self.d_z = d_z

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x, lengths):
        mu, logvar = self.encoder(x, lengths)
        z = self.reparameterize(mu, logvar)
        coords, pen_logit = self.decoder(z)
        style_logits = self.style_head(z)
        return coords, pen_logit, mu, logvar, z, style_logits

    def encode(self, x, lengths):
        mu, logvar = self.encoder(x, lengths)
        return self.reparameterize(mu, logvar)


def ink_vae_loss(coords_pred, pen_pred, target, lengths, mu, logvar,
                 style_logits, writer_ids, max_len, kl_weight=1.0, style_weight=0.5):
    """Combined loss: reconstruction + KL + style classification."""
    B = target.shape[0]

    # mask for valid timesteps
    mask = torch.arange(max_len, device=target.device).unsqueeze(0) < lengths.unsqueeze(1)
    mask_float = mask.float()

    # coordinate reconstruction loss (MSE)
    coord_target = target[:, :, :2]
    coord_loss = ((coords_pred - coord_target) ** 2).sum(dim=-1)
    coord_loss = (coord_loss * mask_float).sum() / mask_float.sum()

    # pen state loss (BCE)
    pen_target = target[:, :, 2]
    pen_loss = F.binary_cross_entropy_with_logits(pen_pred, pen_target, reduction='none')
    pen_loss = (pen_loss * mask_float).sum() / mask_float.sum()

    # KL divergence
    kl = -0.5 * torch.mean(1 + logvar - mu ** 2 - logvar.exp())

    # style classification loss (only for known writers)
    known = writer_ids >= 0
    if known.any():
        style_loss = F.cross_entropy(style_logits[known], writer_ids[known])
    else:
        style_loss = torch.tensor(0.0, device=target.device)

    total = coord_loss + 2.0 * pen_loss + kl_weight * kl + style_weight * style_loss

    return total, coord_loss.item(), pen_loss.item(), kl.item(), style_loss.item()


def train_ink_vae(model, loader, optimizer, device, max_len, kl_weight=1.0):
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

        coords, pen_logit, mu, logvar, z, style_logits = model(strokes, lengths)
        loss, cl, pl, kl, sl = ink_vae_loss(
            coords, pen_logit, strokes, lengths, mu, logvar,
            style_logits, writer_ids, max_len, kl_weight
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


if __name__ == '__main__':
    import argparse
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from iam_parser import load_iam_ondb

    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='iam_ondb')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--d_z', type=int, default=128)
    parser.add_argument('--max_len', type=int, default=2000)
    parser.add_argument('--kl_anneal_epochs', type=int, default=20)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    samples = load_iam_ondb(args.data_dir, max_seq_len=args.max_len)

    # train/val split (80/20 by SAMPLES within each writer, all writers in both sets)
    from collections import defaultdict
    import random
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

    print(f'Split: {len(train_samples)} train, {len(val_samples)} val (all {len(by_writer)} writers in both)')

    train_ds = StrokeDataset(train_samples, max_len=args.max_len)
    val_ds = StrokeDataset(val_samples, max_len=args.max_len)
    # share normalization
    val_ds.mean = train_ds.mean
    val_ds.std = train_ds.std
    val_ds.writer_to_idx = train_ds.writer_to_idx

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=2)

    print(f'Train: {len(train_ds)} samples, Val: {len(val_ds)} samples')
    print(f'Writers: {train_ds.num_writers} total, {len(by_writer)} unique')

    model = InkVAE(d_z=args.d_z, max_len=args.max_len,
                   num_writers=train_ds.num_writers).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f'Model parameters: {params:,}')

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    exp_dir = os.path.dirname(os.path.abspath(__file__))
    best_val = float('inf')
    import time
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        kl_weight = min(1.0, epoch / args.kl_anneal_epochs)
        loss, cl, pl, kl, sl = train_ink_vae(model, train_loader, optimizer, device, args.max_len, kl_weight)

        if epoch % 5 == 0 or epoch == 1:
            elapsed = time.time() - start
            print(f'Epoch {epoch:3d} | loss={loss:.4f} coord={cl:.4f} pen={pl:.4f} kl={kl:.4f} style={sl:.4f} | {elapsed:.0f}s')

        if loss < best_val:
            best_val = loss
            torch.save(model.state_dict(), os.path.join(exp_dir, 'best_ink_vae.pt'))

    print(f'Done! Best loss: {best_val:.4f}')
