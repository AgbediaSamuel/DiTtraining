"""
Train Stroke DiT v3: text + style conditioned, epsilon prediction.
On-the-fly augmentation on targets, no augmentation on references.
Full text labels from fixed IAM parser (99.9% coverage).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os, sys, time
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision('high')

from iam_parser import load_iam_ondb
from augment import augment_stroke3, WORD_CONFIG
from ink_vae_v2 import InkVAEv2, StrokeDatasetV2, sample_from_gmm
from stroke_dit_v3 import StrokeDiTv3
from iam_vocab import text_to_indices, UNCOND_IDX, PAD_IDX, MAX_TEXT_LEN, VOCAB_SIZE
from stroke_dit_v2 import LatentSeqDiffusion
from collections import defaultdict
import random


class TextStrokeDiTDataset(Dataset):
    """On-the-fly augment + encode dataset with text labels."""
    def __init__(self, samples, ink_vae, device, max_len=2000, max_tokens=500, augment=True):
        self.samples = samples
        self.ink_vae = ink_vae
        self.device = device
        self.max_len = max_len
        self.max_tokens = max_tokens
        self.augment = augment

        # normalization stats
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

        # compute latent normalization stats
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

        # text stats
        texts = [s.get('text', '') for s in samples]
        with_text = sum(1 for t in texts if t)
        print(f'  d_z={D}, max_tokens={max_tokens}, {with_text}/{len(samples)} with text')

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
        # target: augmented
        strokes, seq_len = self._prepare_stroke(idx, augment=True)

        # style reference: NOT augmented, from same writer
        wid = self.samples[idx].get('writer_id', 'unknown')
        candidates = self.writer_samples.get(wid, [idx])
        ref_idx = candidates[torch.randint(len(candidates), (1,)).item()]
        if ref_idx == idx and len(candidates) > 1:
            others = [c for c in candidates if c != idx]
            ref_idx = others[torch.randint(len(others), (1,)).item()]
        ref_strokes, ref_len = self._prepare_stroke(ref_idx, augment=False)

        # text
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
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--d_model', type=int, default=384)
    parser.add_argument('--num_layers', type=int, default=6)
    parser.add_argument('--patience', type=int, default=100)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    device = torch.device(args.device)
    exp_dir = os.path.dirname(os.path.abspath(__file__))
    max_len = 2000
    max_tokens = max_len // 4  # downsample=4

    print('Loading data...')
    samples = load_iam_ondb(os.path.join(exp_dir, '..', 'iam_ondb'), max_seq_len=max_len)

    random.seed(42)
    by_writer = defaultdict(list)
    for s in samples:
        by_writer[s['writer_id']].append(s)
    train_samples = []
    for wid, ws in by_writer.items():
        random.shuffle(ws)
        train_samples.extend(ws[:max(1, int(0.8 * len(ws)))])
    print(f'{len(train_samples)} train samples')

    # load frozen InkVAE
    ink_vae = InkVAEv2(d_z=256, max_len=max_len, downsample=4, num_mixtures=20, num_writers=217).to(device)
    ink_vae.load_state_dict(torch.load(os.path.join(exp_dir, 'best_ink_vae_v2.pt'), weights_only=True))
    ink_vae.eval()
    for p in ink_vae.parameters():
        p.requires_grad_(False)
    print('Loaded InkVAE v2')

    dataset = TextStrokeDiTDataset(train_samples, ink_vae, device, max_len=max_len, max_tokens=max_tokens)

    model = StrokeDiTv3(d_z=256, d_model=args.d_model, num_heads=6, num_layers=args.num_layers,
                        max_tokens=max_tokens).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f'Stroke DiT v3 (text+style): {params:,} params')

    diffusion = LatentSeqDiffusion(num_steps=1000, schedule='linear', device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=16,
                       pin_memory=True, persistent_workers=True, drop_last=True)

    best_loss = float('inf')
    patience = 0
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0
        n = 0

        for strokes, seq_len, ref_strokes, ref_len, text_indices in loader:
            z0, ds_len = encode_batch(ink_vae, strokes, seq_len, max_tokens, dataset.z_mean, dataset.z_std, device)
            z_ref, ref_ds_len = encode_batch(ink_vae, ref_strokes, ref_len, max_tokens, dataset.z_mean, dataset.z_std, device)
            text_indices = text_indices.to(device)

            # CFG dropout: 10% drop style ref (zeros), 10% drop text (uncond token)
            B_size = z0.shape[0]
            drop_style = torch.rand(B_size, device=device) < 0.1
            z_ref = torch.where(drop_style.unsqueeze(1).unsqueeze(2), torch.zeros_like(z_ref), z_ref)

            drop_text = torch.rand(B_size, device=device) < 0.1
            uncond_text = torch.full_like(text_indices, UNCOND_IDX)
            text_indices = torch.where(drop_text.unsqueeze(1), uncond_text, text_indices)

            # samples without text also get uncond token
            no_text_mask = (text_indices[:, 0] == PAD_IDX)  # first char is pad = no text
            text_indices = torch.where(no_text_mask.unsqueeze(1), uncond_text, text_indices)

            t = torch.randint(0, diffusion.num_steps, (B_size,), device=device)
            z_noisy, noise = diffusion.q_sample(z0, t)

            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                eps_pred = model(z_noisy, t, z_ref, ref_ds_len, text_indices)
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
        lr_now = optimizer.param_groups[0]['lr']

        if avg_loss < best_loss:
            best_loss = avg_loss
            patience = 0
            torch.save(model.state_dict(), os.path.join(exp_dir, 'best_stroke_dit_v3.pt'))
        else:
            patience += 1

        print(f'  Epoch {epoch:4d}/{args.epochs} | loss {avg_loss:.4f} | best {best_loss:.4f} | patience {patience}/{args.patience} | lr {lr_now:.2e} | {time.time()-start:.0f}s | {n} batches')

        if epoch % 50 == 0:
            model.eval()
            with torch.no_grad():
                sample_z = torch.randn(1, max_tokens, 256, device=device)
                sample_t = torch.full((1,), 500, dtype=torch.long, device=device)
                sample_ref = torch.randn(1, max_tokens, 256, device=device) * 0.5
                sample_ref_len = torch.ones(1, dtype=torch.long, device=device) * 100
                sample_text = torch.tensor([text_to_indices('hello world')], device=device)
                sample_pred = model(sample_z, sample_t, sample_ref, sample_ref_len, sample_text)
            print(f'  [STATS] eps_pred: mean={sample_pred.mean():.4f} std={sample_pred.std():.4f}')
            model.train()

        if patience >= args.patience:
            print(f'  Early stopping at epoch {epoch}. Best: {best_loss:.4f}')
            break

    print(f'Done. Best: {best_loss:.4f} ({time.time()-start:.0f}s)')

    # generate samples
    print('\nGenerating text-conditioned samples...')
    model.load_state_dict(torch.load(os.path.join(exp_dir, 'best_stroke_dit_v3.pt'), weights_only=True))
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
            z_ref, ref_ds = ink_vae.encode(ref_s, ref_l)
            if z_ref.shape[1] > max_tokens:
                z_ref = z_ref[:, :max_tokens, :]
                ref_ds = ref_ds.clamp(max=max_tokens)
            elif z_ref.shape[1] < max_tokens:
                z_ref = F.pad(z_ref, (0, 0, 0, max_tokens - z_ref.shape[1]))
            z_ref = (z_ref - dataset.z_mean.to(device)) / dataset.z_std.to(device)

            # DDIM with epsilon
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
            if col == 0: ax.set_title(f'{text} (writer {wid})', fontsize=9)

    plt.suptitle('Stroke DiT v3: Text + Style Conditioned Generation', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(exp_dir, 'stroke_samples_v3_text.png'), dpi=150, bbox_inches='tight')
    print('Saved stroke_samples_v3_text.png')
