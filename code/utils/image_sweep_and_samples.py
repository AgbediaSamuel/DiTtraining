"""
Full image pipeline + stroke sample generation.
Runs after stroke pipeline completes.

1. Patch size sweep (128x128, p=8 vs p=4, 20 epochs each)
2. Antialiasing sweep (binary vs Gaussian vs SDF, 20 epochs each, both patch sizes)
3. Generate stroke samples from d=256 and d=384 checkpoints
4. Save all grids for user to review

User picks patch + antialiasing after reviewing, then run full retrain separately.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os, sys, time, copy, math
from torch.utils.data import Dataset, DataLoader
from scipy.ndimage import distance_transform_edt
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision('high')

from dit_v2 import DiTv2, DiffusionV2, EMA, train_one_epoch, validate_model, save_grid
from ink_vae_v2 import InkVAEv2, sample_from_gmm
from stroke_dit_v2 import StrokeDiTv2, LatentSeqDiffusion
from iam_parser import load_iam_ondb
from augment import augment_stroke3, WORD_CONFIG

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


class SD19Dataset(Dataset):
    """SD19 128x128 dataset with optional antialiasing and resize."""
    def __init__(self, images, labels, target_size=128, antialias_method=None):
        self.images = images
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.target_size = target_size
        self.antialias_method = antialias_method
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img = self.images[idx].astype(np.float32)
        
        # apply antialiasing if specified
        if self.antialias_method == 'gaussian':
            img = cv2.GaussianBlur(img, (0, 0), 0.5)
        elif self.antialias_method == 'sdf':
            binary = (img > 127).astype(np.uint8)
            dist_in = distance_transform_edt(binary)
            dist_out = distance_transform_edt(1 - binary)
            sdf = dist_in - dist_out
            img = (1.0 / (1.0 + np.exp(-sdf / 0.75)) * 255).astype(np.float32)
        
        # resize if needed
        if self.target_size != 128:
            img = cv2.resize(img, (self.target_size, self.target_size), 
                           interpolation=cv2.INTER_AREA)
        
        img = torch.tensor(img, dtype=torch.float32).unsqueeze(0) / 255.0
        return img, self.labels[idx]


def quick_train(model, diffusion, train_loader, val_loader, device, epochs, lr):
    """Quick training loop for sweeps."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    best_val = float('inf')
    start = time.time()
    
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0
        n = 0
        for images, labels in train_loader:
            images = images.to(device) * 2 - 1
            labels = labels.to(device)
            drop = torch.rand(labels.shape[0], device=device) < 0.1
            labels = torch.where(drop, torch.full_like(labels, model.num_classes), labels)
            t = torch.randint(0, diffusion.num_steps, (images.shape[0],), device=device)
            noisy, target = diffusion.q_sample(images, t)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                pred = model(noisy, t, labels)
                loss = F.mse_loss(pred, target)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            n += 1
        
        train_loss = total_loss / n
        
        # quick val
        model.eval()
        val_loss = 0
        vn = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device) * 2 - 1
                labels = labels.to(device)
                t = torch.randint(0, diffusion.num_steps, (images.shape[0],), device=device)
                noisy, target = diffusion.q_sample(images, t)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    pred = model(noisy, t, labels)
                    loss = F.mse_loss(pred, target)
                val_loss += loss.item()
                vn += 1
        val_loss = val_loss / vn
        
        if val_loss < best_val:
            best_val = val_loss
        
        if epoch % 5 == 0 or epoch == 1:
            print(f'    Epoch {epoch:2d} | train {train_loss:.4f} | val {val_loss:.4f} | best {best_val:.4f} | {time.time()-start:.0f}s')
    
    return best_val, model


def generate_stroke_samples(ink_vae, stroke_dit, diffusion, dataset, device, 
                           save_path, max_tokens, title, num_writers=3, samples_per=4):
    """Generate stroke samples from a trained Stroke DiT using style references."""
    stroke_dit.eval()
    ink_vae.eval()
    
    fig, axes = plt.subplots(num_writers, samples_per, figsize=(samples_per * 4, num_writers * 3))
    
    writer_ids = list(dataset.writer_samples.keys())
    selected_writers = writer_ids[:num_writers * 20:20][:num_writers]
    
    for row, wid in enumerate(selected_writers):
        ref_idx = dataset.writer_samples[wid][0]
        ref_strokes, ref_len = dataset._prepare_stroke(ref_idx)
        ref_strokes = ref_strokes.unsqueeze(0).expand(samples_per, -1, -1).to(device)
        ref_len = ref_len.unsqueeze(0).expand(samples_per).to(device)
        
        with torch.no_grad():
            z_ref, ref_ds_len = ink_vae.encode(ref_strokes, ref_len)
            B, T, D = z_ref.shape
            if T > max_tokens:
                z_ref = z_ref[:, :max_tokens, :]
                ref_ds_len = ref_ds_len.clamp(max=max_tokens)
            elif T < max_tokens:
                z_ref = F.pad(z_ref, (0, 0, 0, max_tokens - T))
            
            z_ref = (z_ref - dataset.z_mean.to(device)) / dataset.z_std.to(device)
            
            z_gen = diffusion.ddim_sample(stroke_dit, z_ref, ref_ds_len, max_tokens, 256, num_steps=50)
            z_gen = z_gen * dataset.z_std.to(device) + dataset.z_mean.to(device)
            
            gmm_out = ink_vae.decoder(z_gen)
            strokes = sample_from_gmm(gmm_out, ink_vae.num_mixtures, temperature=0.5)
            strokes = strokes.detach().cpu().numpy()
            strokes[:, :, :2] = strokes[:, :, :2] * dataset.std + dataset.mean
        
        for col in range(samples_per):
            ax = axes[row, col] if num_writers > 1 else axes[col]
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
    
    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Saved {save_path}')


if __name__ == '__main__':
    device = torch.device('cuda')
    exp_dir = os.path.dirname(os.path.abspath(__file__))
    
    # PART 1: Generate stroke samples from existing checkpoints
    print('=== GENERATING STROKE SAMPLES ===')
    
    data_dir = os.path.join(exp_dir, '..', 'iam_ondb')
    samples = load_iam_ondb(data_dir, max_seq_len=2000)
    
    from collections import defaultdict
    import random
    random.seed(42)
    by_writer = defaultdict(list)
    for s in samples:
        by_writer[s['writer_id']].append(s)
    train_samples = []
    for wid, ws in by_writer.items():
        random.shuffle(ws)
        split = max(1, int(0.8 * len(ws)))
        train_samples.extend(ws[:split])
    
    max_len = 2000
    max_tokens = max_len // 4
    
    # load InkVAE
    ink_vae = InkVAEv2(d_z=256, max_len=max_len, downsample=4, num_mixtures=20, num_writers=217).to(device)
    ink_vae.load_state_dict(torch.load(os.path.join(exp_dir, 'best_ink_vae_v2.pt'), weights_only=True))
    ink_vae.eval()
    
    from train_full_pipeline import OnTheFlyStrokeDiTDataset
    dit_dataset = OnTheFlyStrokeDiTDataset(train_samples, ink_vae, device, max_len=max_len, max_tokens=max_tokens, augment=False)
    
    diffusion_stroke = LatentSeqDiffusion(num_steps=1000, schedule='linear', device=device)
    
    # d=256 samples
    d256_path = os.path.join(exp_dir, 'best_stroke_dit_v2_d256.pt')
    if os.path.exists(d256_path):
        print('Generating d=256 samples...')
        model_256 = StrokeDiTv2(d_z=256, d_model=256, num_heads=4, num_layers=4, max_tokens=max_tokens).to(device)
        model_256.load_state_dict(torch.load(d256_path, weights_only=True))
        generate_stroke_samples(ink_vae, model_256, diffusion_stroke, dit_dataset, device,
                               os.path.join(exp_dir, 'stroke_samples_d256.png'), max_tokens,
                               'Stroke DiT d=256 L=4 (Style Reference)')
        del model_256
        torch.cuda.empty_cache()
    
    # d=384 samples
    d384_path = os.path.join(exp_dir, 'best_stroke_dit_v2_d384.pt')
    if os.path.exists(d384_path):
        print('Generating d=384 samples...')
        model_384 = StrokeDiTv2(d_z=256, d_model=384, num_heads=6, num_layers=6, max_tokens=max_tokens).to(device)
        model_384.load_state_dict(torch.load(d384_path, weights_only=True))
        generate_stroke_samples(ink_vae, model_384, diffusion_stroke, dit_dataset, device,
                               os.path.join(exp_dir, 'stroke_samples_d384.png'), max_tokens,
                               'Stroke DiT d=384 L=6 (Style Reference)')
        del model_384
        torch.cuda.empty_cache()
    
    del ink_vae, dit_dataset
    torch.cuda.empty_cache()
    
    # PART 2: Image DiT sweep
    print('\n=== IMAGE DiT PATCH SIZE + ANTIALIASING SWEEP ===')
    
    sd19_path = os.path.join(exp_dir, '..', 'nist_sd19_data', 'sd19_128_train.npz')
    if not os.path.exists(sd19_path):
        print(f'ERROR: {sd19_path} not found. Run convert_sd19.py first.')
        sys.exit(1)
    
    print('Loading SD19 train data...')
    data = np.load(sd19_path)
    all_images = data['images']
    all_labels = data['labels']
    print(f'Loaded {len(all_images)} images, {len(np.unique(all_labels))} classes')
    
    # use a subset for sweep (full dataset is 1.46M, too slow for 20-epoch sweep)
    # stratified sample: 1000 per class = 62K total
    from sklearn.model_selection import train_test_split
    subset_size = min(62000, len(all_images))
    if len(all_images) > subset_size:
        indices = []
        for cls in np.unique(all_labels):
            cls_idx = np.where(all_labels == cls)[0]
            n_take = min(1000, len(cls_idx))
            indices.extend(np.random.RandomState(42).choice(cls_idx, n_take, replace=False))
        sweep_images = all_images[indices]
        sweep_labels = all_labels[indices]
    else:
        sweep_images = all_images
        sweep_labels = all_labels
    
    # split sweep data 90/10
    tr_imgs, val_imgs, tr_lbls, val_lbls = train_test_split(
        sweep_images, sweep_labels, test_size=0.1, stratify=sweep_labels, random_state=42
    )
    print(f'Sweep subset: {len(tr_imgs)} train, {len(val_imgs)} val')
    
    del all_images, all_labels  # free memory
    
    diffusion_img = DiffusionV2(num_steps=1000, schedule='linear', prediction='epsilon', device=device)
    
    results = {}
    
    # sweep: 2 patch sizes x 3 antialiasing = 6 configs
    for patch_size in [8, 4]:
        for aa_method, aa_name in [(None, 'binary'), ('gaussian', 'gaussian'), ('sdf', 'sdf')]:
            config_name = f'p{patch_size}_{aa_name}'
            print(f'\nConfig: {config_name} (128x128, patch={patch_size}, antialias={aa_name})')
            
            train_ds = SD19Dataset(tr_imgs, tr_lbls, target_size=128, antialias_method=aa_method)
            val_ds = SD19Dataset(val_imgs, val_lbls, target_size=128, antialias_method=aa_method)
            
            bs = 2048 if patch_size == 8 else 256
            train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=16, 
                                     pin_memory=True, persistent_workers=True, drop_last=True)
            val_loader = DataLoader(val_ds, batch_size=bs, num_workers=8)
            
            model = DiTv2(img_size=128, patch_size=patch_size, num_classes=62,
                         d_model=384, num_heads=8, num_layers=8).to(device)
            params = sum(p.numel() for p in model.parameters())
            print(f'  Model: {params:,} params, {128//patch_size}x{128//patch_size}={model.num_patches} tokens')
            
            best_val, model = quick_train(model, diffusion_img, train_loader, val_loader, 
                                          device, epochs=20, lr=1e-3)
            
            # generate samples
            save_grid(model, diffusion_img, device,
                     os.path.join(exp_dir, f'sweep_{config_name}.png'),
                     num_classes=36, cols=4, cfg=3.0, sample_steps=50)
            
            results[config_name] = {'val_loss': best_val, 'params': params, 'patch': patch_size, 'aa': aa_name}
            print(f'  Result: val={best_val:.4f}')
            
            del model, train_loader, val_loader, train_ds, val_ds
            torch.cuda.empty_cache()
    
    # print summary
    print('\n=== SWEEP RESULTS ===')
    print(f'{"Config":<20} {"Val Loss":<12} {"Patch":<8} {"Antialias":<12} {"Params":<12}')
    for name, r in sorted(results.items(), key=lambda x: x[1]['val_loss']):
        print(f'{name:<20} {r["val_loss"]:<12.4f} {r["patch"]:<8} {r["aa"]:<12} {r["params"]:>10,}')
    
    # also render antialiasing comparison (same character, 3 methods)
    print('\nRendering antialiasing comparison...')
    fig, axes = plt.subplots(3, 6, figsize=(12, 6))
    sample_indices = [0, 100, 200, 300, 400, 500]
    for row, (method, name) in enumerate([(None, 'Binary'), ('gaussian', 'Gaussian sigma=1.0'), ('sdf', 'SDF')]):
        for col, idx in enumerate(sample_indices):
            img = sweep_images[idx].astype(np.float32)  # use sweep_images which is still in scope as tr_imgs source
            if method == 'gaussian':
                img = cv2.GaussianBlur(img, (0, 0), 0.5)
            elif method == 'sdf':
                binary = (img > 127).astype(np.uint8)
                dist_in = distance_transform_edt(binary)
                dist_out = distance_transform_edt(1 - binary)
                sdf = dist_in - dist_out
                img = (1.0 / (1.0 + np.exp(-sdf / 0.75)) * 255)
            axes[row, col].imshow(img, cmap='gray', vmin=0, vmax=255)
            axes[row, col].axis('off')
            if col == 0:
                axes[row, col].set_title(name, fontsize=10)
    plt.suptitle('Antialiasing Comparison (128x128 SD19)', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(exp_dir, 'antialias_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print('Saved antialias_comparison.png')
    
    print('\n=== ALL SWEEPS AND SAMPLES DONE ===')
    print('Review the following files:')
    print('  stroke_samples_d256.png  — Stroke DiT d=256 generated handwriting')
    print('  stroke_samples_d384.png  — Stroke DiT d=384 generated handwriting')
    print('  sweep_p8_binary.png      — Image DiT 128x128 patch=8 binary')
    print('  sweep_p8_gaussian.png    — Image DiT 128x128 patch=8 Gaussian AA')
    print('  sweep_p8_sdf.png         — Image DiT 128x128 patch=8 SDF AA')
    print('  sweep_p4_binary.png      — Image DiT 128x128 patch=4 binary')
    print('  sweep_p4_gaussian.png    — Image DiT 128x128 patch=4 Gaussian AA')
    print('  sweep_p4_sdf.png         — Image DiT 128x128 patch=4 SDF AA')
    print('  antialias_comparison.png — Side-by-side AA methods on same characters')
