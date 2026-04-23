"""
Retrain InkVAE v2 with joint CTC loss to make latent space text-aware.
Based on DiffInk (Pan et al., ICLR 2026): CTC + style classification losses
regularize the VAE so latent tokens encode glyph identity.

Fine-tunes from existing best_ink_vae_v2.pt checkpoint.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import sys
import time
import math
import random
from collections import defaultdict
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ink_vae_v2 import (InkVAEv2, StrokeDatasetV2, gmm_loss,
                         train_ink_vae_v2, sample_from_gmm)
from iam_parser import load_iam_ondb
from augment import augment_stroke3
from iam_vocab import IAM_CHARS, CHAR_TO_IDX, PAD_IDX, VOCAB_SIZE


class CTCRecognizerHead(nn.Module):
    """Lightweight CTC recognizer on latent token sequences.
    Runs on clean latent tokens (encoder output), not diffusion outputs.
    ~500K-1M params depending on hidden size."""
    def __init__(self, d_z=256, hidden=128, vocab_size=80, num_layers=2, dropout=0.1):
        super().__init__()
        self.proj_in = nn.Sequential(
            nn.Linear(d_z, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(
            hidden, hidden, num_layers=num_layers,
            bidirectional=True, batch_first=True, dropout=dropout
        )
        # +1 for CTC blank token
        self.proj_out = nn.Linear(hidden * 2, vocab_size + 1)
        self.blank_idx = vocab_size

    def forward(self, z, lengths):
        """
        z: (B, T_ds, d_z) latent token sequence
        lengths: (B,) downsampled sequence lengths
        Returns: log_probs (B, T_ds, vocab+1)
        """
        h = self.proj_in(z)
        packed = nn.utils.rnn.pack_padded_sequence(
            h, lengths.cpu().clamp(min=1), batch_first=True, enforce_sorted=False
        )
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=z.shape[1])
        logits = self.proj_out(out)
        log_probs = F.log_softmax(logits, dim=-1)
        return log_probs


class StrokeDatasetWithText(StrokeDatasetV2):
    """Extends StrokeDatasetV2 to also return text indices for CTC loss."""
    def __init__(self, samples, max_len=2000, augment_fn=None, max_text_len=128):
        super().__init__(samples, max_len=max_len, augment_fn=augment_fn)
        self.max_text_len = max_text_len

    def __getitem__(self, idx):
        padded_stroke, seq_len, writer_id = super().__getitem__(idx)

        text = self.texts[idx]
        text_indices = []
        for c in text:
            if c in CHAR_TO_IDX:
                text_indices.append(CHAR_TO_IDX[c])
        text_len = len(text_indices)

        while len(text_indices) < self.max_text_len:
            text_indices.append(PAD_IDX)
        text_indices = text_indices[:self.max_text_len]

        return (padded_stroke, seq_len, writer_id,
                torch.tensor(text_indices, dtype=torch.long),
                torch.tensor(text_len, dtype=torch.long))


def compute_ctc_accuracy(log_probs, targets, input_lengths, target_lengths, blank_idx):
    """Greedy-decode CTC output and compute character accuracy."""
    B = log_probs.shape[0]
    total_chars = 0
    correct_chars = 0

    preds = log_probs.argmax(dim=-1)

    for b in range(B):
        tgt_len = target_lengths[b].item()
        if tgt_len == 0:
            continue
        target = targets[b, :tgt_len].tolist()

        pred_seq = preds[b, :input_lengths[b]].tolist()
        decoded = []
        prev = -1
        for p in pred_seq:
            if p != blank_idx and p != prev:
                decoded.append(p)
            prev = p

        total_chars += tgt_len
        for i in range(min(len(decoded), tgt_len)):
            if decoded[i] == target[i]:
                correct_chars += 1

    return correct_chars / max(total_chars, 1)


def find_max_batch_size(model, ctc_head, device, dataset, max_len, downsample,
                        start=64, max_try=4096):
    """Binary search for maximum batch size that fits in GPU memory."""
    print("Searching for max batch size...")
    lo, hi = start, max_try
    best = start

    while lo <= hi:
        mid = (lo + hi) // 2
        try:
            torch.cuda.empty_cache()
            loader = DataLoader(dataset, batch_size=mid, shuffle=False, num_workers=0)
            batch = next(iter(loader))
            strokes = batch[0].to(device)
            lengths = batch[1].to(device)

            gmm_out, mu, logvar, z, ds_lengths, style_logits = model(strokes, lengths)
            log_probs = ctc_head(z, ds_lengths)

            dummy_loss = gmm_out.sum() * 0 + log_probs.sum() * 0 + mu.sum() * 0
            dummy_loss.backward()

            model.zero_grad()
            ctc_head.zero_grad()
            torch.cuda.empty_cache()

            best = mid
            print(f"  batch={mid} OK ({torch.cuda.max_memory_allocated()/1e9:.1f}GB)")
            lo = mid + 1
        except torch.cuda.OutOfMemoryError:
            print(f"  batch={mid} OOM")
            torch.cuda.empty_cache()
            model.zero_grad()
            ctc_head.zero_grad()
            hi = mid - 1
        except Exception as e:
            print(f"  batch={mid} error: {e}")
            hi = mid - 1

    torch.cuda.reset_peak_memory_stats()
    print(f"Max batch size: {best}")
    return best


def train_one_epoch(model, ctc_head, loader, optimizer, device, max_len,
                    num_mixtures, kl_weight, ctc_weight, style_weight):
    model.train()
    ctc_head.train()

    stats = defaultdict(float)
    n = 0

    for strokes, lengths, writer_ids, text_idx, text_len in loader:
        strokes = strokes.to(device)
        lengths = lengths.to(device)
        writer_ids = writer_ids.to(device)
        text_idx = text_idx.to(device)
        text_len = text_len.to(device)

        gmm_out, mu, logvar, z, ds_lengths, style_logits = model(strokes, lengths)

        coord_loss, pen_loss = gmm_loss(gmm_out, strokes, lengths, max_len, num_mixtures)

        kl_per_token = -0.5 * (1 + logvar - mu ** 2 - logvar.exp())
        kl_mask = torch.arange(mu.shape[1], device=mu.device).unsqueeze(0) < ds_lengths.unsqueeze(1)
        kl = (kl_per_token.sum(dim=2) * kl_mask.float()).sum() / kl_mask.float().sum()

        known = writer_ids >= 0
        if known.any():
            style_loss = F.cross_entropy(style_logits[known], writer_ids[known])
        else:
            style_loss = torch.tensor(0.0, device=device)

        has_text = text_len > 0
        if has_text.any():
            z_text = z[has_text]
            ds_len_text = ds_lengths[has_text]
            log_probs = ctc_head(z_text, ds_len_text)

            log_probs_t = log_probs.permute(1, 0, 2)
            ctc_targets = text_idx[has_text]
            ctc_target_lens = text_len[has_text]
            ctc_input_lens = ds_len_text

            ctc_loss = F.ctc_loss(
                log_probs_t, ctc_targets, ctc_input_lens, ctc_target_lens,
                blank=ctc_head.blank_idx, zero_infinity=True
            )

            with torch.no_grad():
                acc = compute_ctc_accuracy(
                    log_probs, ctc_targets, ctc_input_lens, ctc_target_lens,
                    ctc_head.blank_idx
                )
            stats['ctc_acc'] += acc
        else:
            ctc_loss = torch.tensor(0.0, device=device)
            stats['ctc_acc'] += 0.0

        total = coord_loss + 2.0 * pen_loss + kl_weight * kl + style_weight * style_loss + ctc_weight * ctc_loss

        optimizer.zero_grad()
        total.backward()
        nn.utils.clip_grad_norm_(
            list(model.parameters()) + list(ctc_head.parameters()), 1.0
        )
        optimizer.step()

        stats['total'] += total.item()
        stats['coord'] += coord_loss.item()
        stats['pen'] += pen_loss.item()
        stats['kl'] += kl.item()
        stats['style'] += style_loss.item()
        stats['ctc'] += ctc_loss.item()
        n += 1

    return {k: v / n for k, v in stats.items()}


@torch.no_grad()
def validate(model, ctc_head, loader, device, max_len, num_mixtures):
    model.eval()
    ctc_head.eval()

    total_coord = 0
    total_ctc_acc = 0
    n = 0

    for strokes, lengths, writer_ids, text_idx, text_len in loader:
        strokes = strokes.to(device)
        lengths = lengths.to(device)
        text_idx = text_idx.to(device)
        text_len = text_len.to(device)

        gmm_out, mu, logvar, z, ds_lengths, style_logits = model(strokes, lengths)
        coord_loss, pen_loss = gmm_loss(gmm_out, strokes, lengths, max_len, num_mixtures)

        has_text = text_len > 0
        if has_text.any():
            log_probs = ctc_head(z[has_text], ds_lengths[has_text])
            acc = compute_ctc_accuracy(
                log_probs, text_idx[has_text],
                ds_lengths[has_text], text_len[has_text],
                ctc_head.blank_idx
            )
            total_ctc_acc += acc

        total_coord += coord_loss.item()
        n += 1

    return total_coord / n, total_ctc_acc / n


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='../iam_ondb')
    parser.add_argument('--checkpoint', type=str, default='best_ink_vae_v2.pt')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=0,
                        help='0 = auto-search max batch size')
    parser.add_argument('--lr_vae', type=float, default=1e-4,
                        help='LR for encoder/decoder (fine-tuning)')
    parser.add_argument('--lr_ctc', type=float, default=1e-3,
                        help='LR for CTC head (new, trains from scratch)')
    parser.add_argument('--d_z', type=int, default=256)
    parser.add_argument('--max_len', type=int, default=2000)
    parser.add_argument('--downsample', type=int, default=4)
    parser.add_argument('--num_mixtures', type=int, default=20)
    parser.add_argument('--kl_weight', type=float, default=1e-5)
    parser.add_argument('--ctc_weight', type=float, default=1.0)
    parser.add_argument('--style_weight', type=float, default=0.1)
    parser.add_argument('--ctc_hidden', type=int, default=128)
    parser.add_argument('--ctc_layers', type=int, default=2)
    parser.add_argument('--patience', type=int, default=50)
    parser.add_argument('--freeze_epochs', type=int, default=30,
                        help='Phase 1: train CTC head only with VAE frozen')
    parser.add_argument('--resume_ctc', type=str, default='',
                        help='Resume from CTC checkpoint (skip Phase 1, go straight to Phase 2)')
    parser.add_argument('--no_augment', action='store_true',
                        help='Disable augmentation on training data')
    parser.add_argument('--save_name', type=str, default='best_ink_vae_ctc.pt',
                        help='Checkpoint save filename')
    parser.add_argument('--ctc_warmup', type=int, default=0,
                        help='Ramp CTC weight from 0 to target over this many epochs (for from-scratch)')
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    if torch.cuda.is_available():
        print(f'GPU: {torch.cuda.get_device_name()}')
        print(f'VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')

    torch.backends.cudnn.benchmark = True

    print('\nLoading IAM-OnDB...')
    samples = load_iam_ondb(args.data_dir, max_seq_len=args.max_len)
    text_count = sum(1 for s in samples if s.get('text', ''))
    print(f'Samples with text: {text_count}/{len(samples)}')

    random.seed(42)
    by_writer = defaultdict(list)
    for s in samples:
        by_writer[s['writer_id']].append(s)

    train_samples, val_samples = [], []
    for wid, ws in by_writer.items():
        random.shuffle(ws)
        split = max(1, int(0.8 * len(ws)))
        train_samples.extend(ws[:split])
        val_samples.extend(ws[split:])

    print(f'Split: {len(train_samples)} train, {len(val_samples)} val')

    aug_fn = None if args.no_augment else augment_stroke3
    train_ds = StrokeDatasetWithText(train_samples, max_len=args.max_len, augment_fn=aug_fn)
    val_ds = StrokeDatasetWithText(val_samples, max_len=args.max_len)
    val_ds.mean = train_ds.mean
    val_ds.std = train_ds.std
    val_ds.writer_to_idx = train_ds.writer_to_idx

    model = InkVAEv2(
        d_z=args.d_z, max_len=args.max_len, downsample=args.downsample,
        num_mixtures=args.num_mixtures, num_writers=train_ds.num_writers
    ).to(device)

    exp_dir = os.path.dirname(os.path.abspath(__file__))
    ckpt_path = os.path.join(exp_dir, args.checkpoint)
    if os.path.exists(ckpt_path):
        sd = torch.load(ckpt_path, map_location=device, weights_only=True)
        model_sd = model.state_dict()
        filtered = {}
        for k, v in sd.items():
            if k in model_sd and v.shape == model_sd[k].shape:
                filtered[k] = v
            else:
                print(f'  Skipping {k}: shape {v.shape} vs {model_sd[k].shape}')
        model.load_state_dict(filtered, strict=False)
        print(f'Loaded pretrained InkVAE from {ckpt_path} ({len(filtered)}/{len(model_sd)} params)')
    else:
        print(f'WARNING: No checkpoint at {ckpt_path}, training from scratch')

    ctc_head = CTCRecognizerHead(
        d_z=args.d_z, hidden=args.ctc_hidden,
        vocab_size=len(IAM_CHARS), num_layers=args.ctc_layers
    ).to(device)

    vae_params = sum(p.numel() for p in model.parameters())
    ctc_params = sum(p.numel() for p in ctc_head.parameters())
    print(f'InkVAE: {vae_params:,} params | CTC head: {ctc_params:,} params | Total: {vae_params+ctc_params:,}')

    if args.batch_size == 0:
        args.batch_size = find_max_batch_size(
            model, ctc_head, device, train_ds, args.max_len, args.downsample
        )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=8, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=4, pin_memory=True
    )

    best_ctc_acc = 0.0
    best_coord = float('inf')
    patience_counter = 0
    start_time = time.time()

    # Resume from CTC checkpoint: skip Phase 1
    skip_phase1 = False
    if args.resume_ctc:
        ckpt_ctc = torch.load(args.resume_ctc, map_location=device, weights_only=True)
        model.load_state_dict(ckpt_ctc['vae'])
        ctc_head.load_state_dict(ckpt_ctc['ctc_head'])
        best_ctc_acc = ckpt_ctc['ctc_acc']
        print(f'\nResumed from {args.resume_ctc}: CTC_acc={best_ctc_acc:.1%}, coord={ckpt_ctc["coord_nll"]:.4f}')
        print('Skipping Phase 1, going straight to Phase 2.')
        skip_phase1 = True

    # PHASE 1: Freeze VAE, train CTC head only
    if not skip_phase1:
        print(f'\n--- PHASE 1: CTC head warmup ({args.freeze_epochs} epochs, VAE frozen) ---')
        print(f'LR: CTC={args.lr_ctc}')
        for p in model.parameters():
            p.requires_grad_(False)
        model.eval()

        ctc_optimizer = torch.optim.AdamW(ctc_head.parameters(), lr=args.lr_ctc, weight_decay=0.01)
        ctc_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(ctc_optimizer, T_max=args.freeze_epochs)

        for epoch in range(1, args.freeze_epochs + 1):
            t0 = time.time()
            ctc_head.train()
            total_loss = 0
            total_acc = 0
            n = 0

            for strokes, lengths, writer_ids, text_idx, text_len in train_loader:
                strokes = strokes.to(device)
                lengths = lengths.to(device)
                text_idx = text_idx.to(device)
                text_len = text_len.to(device)

                with torch.no_grad():
                    _, _, _, z, ds_lengths, _ = model(strokes, lengths)

                has_text = text_len > 0
                if not has_text.any():
                    continue

                log_probs = ctc_head(z[has_text], ds_lengths[has_text])
                log_probs_t = log_probs.permute(1, 0, 2)

                loss = F.ctc_loss(
                    log_probs_t, text_idx[has_text], ds_lengths[has_text], text_len[has_text],
                    blank=ctc_head.blank_idx, zero_infinity=True
                )

                ctc_optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ctc_head.parameters(), 1.0)
                ctc_optimizer.step()

                with torch.no_grad():
                    acc = compute_ctc_accuracy(
                        log_probs, text_idx[has_text], ds_lengths[has_text], text_len[has_text],
                        ctc_head.blank_idx
                    )

                total_loss += loss.item()
                total_acc += acc
                n += 1

            ctc_scheduler.step()

            val_coord, val_ctc_acc = validate(
                model, ctc_head, val_loader, device, args.max_len, args.num_mixtures
            )

            improved = ''
            if val_ctc_acc > best_ctc_acc:
                best_ctc_acc = val_ctc_acc
                torch.save({
                    'vae': model.state_dict(),
                    'ctc_head': ctc_head.state_dict(),
                    'ctc_acc': val_ctc_acc,
                    'coord_nll': val_coord,
                    'epoch': epoch,
                    'phase': 1,
                    'args': vars(args),
                }, os.path.join(exp_dir, args.save_name))
                improved = ' *BEST*'

            print(
                f'P1 {epoch:3d}/{args.freeze_epochs} | '
                f'ctc_loss={total_loss/max(n,1):.3f} train_acc={total_acc/max(n,1):.1%} | '
                f'val_coord={val_coord:.4f} CTC_acc={val_ctc_acc:.1%} (best={best_ctc_acc:.1%}) | '
                f'{time.time()-t0:.1f}s{improved}'
            )

        print(f'\nPhase 1 done. CTC accuracy: {best_ctc_acc:.1%}')

    # PHASE 2: Unfreeze VAE, joint training
    print(f'\n--- PHASE 2: Joint training ({args.epochs} epochs, VAE unfrozen) ---')
    print(f'LR: VAE={args.lr_vae}, CTC={args.lr_ctc/2}')
    for p in model.parameters():
        p.requires_grad_(True)

    optimizer = torch.optim.AdamW([
        {'params': model.parameters(), 'lr': args.lr_vae},
        {'params': ctc_head.parameters(), 'lr': args.lr_ctc / 2},
    ], weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        # CTC warmup: ramp weight from 0 to target
        if args.ctc_warmup > 0 and epoch <= args.ctc_warmup:
            cur_ctc_weight = args.ctc_weight * epoch / args.ctc_warmup
        else:
            cur_ctc_weight = args.ctc_weight

        stats = train_one_epoch(
            model, ctc_head, train_loader, optimizer, device,
            args.max_len, args.num_mixtures, args.kl_weight,
            cur_ctc_weight, args.style_weight
        )
        scheduler.step()

        val_coord, val_ctc_acc = validate(
            model, ctc_head, val_loader, device, args.max_len, args.num_mixtures
        )

        epoch_time = time.time() - t0

        improved = ''
        if val_ctc_acc > best_ctc_acc:
            best_ctc_acc = val_ctc_acc
            patience_counter = 0
            torch.save({
                'vae': model.state_dict(),
                'ctc_head': ctc_head.state_dict(),
                'ctc_acc': val_ctc_acc,
                'coord_nll': val_coord,
                'epoch': args.freeze_epochs + epoch,
                'phase': 2,
                'args': vars(args),
            }, os.path.join(exp_dir, args.save_name))
            improved = ' *BEST*'
        else:
            patience_counter += 1

        if val_coord < best_coord:
            best_coord = val_coord

        print(
            f'P2 {epoch:3d}/{args.epochs} | '
            f'loss={stats["total"]:.4f} coord={stats["coord"]:.4f} pen={stats["pen"]:.4f} '
            f'kl={stats["kl"]:.1f} ctc={stats["ctc"]:.3f} style={stats["style"]:.3f} | '
            f'val_coord={val_coord:.4f} CTC_acc={val_ctc_acc:.1%} (best={best_ctc_acc:.1%}) | '
            f'{epoch_time:.1f}s{improved}'
        )

        if patience_counter >= args.patience:
            print(f'\nEarly stopping at epoch {args.freeze_epochs + epoch} (patience={args.patience})')
            break

    total_time = time.time() - start_time
    print(f'\nDone in {total_time:.0f}s ({total_time/60:.1f} min)')
    print(f'Best CTC accuracy: {best_ctc_acc:.1%}')
    print(f'Best coord NLL: {best_coord:.4f}')

    print('\nSample CTC decodes:')
    model.eval()
    ctc_head.eval()
    idx_to_char = {i: c for c, i in CHAR_TO_IDX.items()}
    with torch.no_grad():
        batch = next(iter(val_loader))
        strokes = batch[0].to(device)
        lengths = batch[1].to(device)
        text_idx = batch[3]
        text_len = batch[4]

        _, _, _, z, ds_lengths, _ = model(strokes, lengths)
        log_probs = ctc_head(z, ds_lengths)
        preds = log_probs.argmax(dim=-1)

        for i in range(min(8, len(preds))):
            tl = text_len[i].item()
            if tl == 0:
                continue
            target_str = ''.join(idx_to_char.get(text_idx[i, j].item(), '?') for j in range(tl))
            pred_seq = preds[i, :ds_lengths[i]].tolist()
            decoded = []
            prev = -1
            for p in pred_seq:
                if p != ctc_head.blank_idx and p != prev:
                    decoded.append(p)
                prev = p
            pred_str = ''.join(idx_to_char.get(c, '?') for c in decoded)
            print(f'  Target: "{target_str}"')
            print(f'  Pred:   "{pred_str}"')
            print()


if __name__ == '__main__':
    main()
