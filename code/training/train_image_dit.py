"""
Full Image DiT retraining on SD19 128x128.
Run after user picks patch size and antialiasing method.
Usage: python train_image_dit.py --patch_size 4 --antialias sdf
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os, sys, time
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision('high')

from dit_v2 import DiTv2, DiffusionV2, EMA, train_one_epoch, validate_model, save_grid
from image_sweep_and_samples import SD19Dataset

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--patch_size', type=int, default=4)
    parser.add_argument('--antialias', type=str, default='gaussian', choices=[None, 'gaussian', 'sdf'])
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=1024)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()
    
    device = torch.device(args.device)
    exp_dir = os.path.dirname(os.path.abspath(__file__))
    
    print(f'Config: 128x128, patch={args.patch_size}, antialias={args.antialias}')
    
    sd19_path = os.path.join(exp_dir, '..', 'nist_sd19_data', 'sd19_128_train.npz')
    data = np.load(sd19_path)
    images, labels = data['images'], data['labels']
    print(f'Loaded {len(images)} images')
    
    tr_imgs, val_imgs, tr_lbls, val_lbls = train_test_split(
        images, labels, test_size=0.05, stratify=labels, random_state=42
    )
    print(f'Train: {len(tr_imgs)}, Val: {len(val_imgs)}')
    
    train_ds = SD19Dataset(tr_imgs, tr_lbls, target_size=128, antialias_method=args.antialias)
    val_ds = SD19Dataset(val_imgs, val_lbls, target_size=128, antialias_method=args.antialias)
    
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                             num_workers=16, pin_memory=True, persistent_workers=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=8)
    
    model = DiTv2(img_size=128, patch_size=args.patch_size, num_classes=62,
                 d_model=384, num_heads=8, num_layers=8).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f'Model: {params:,} params, {model.num_patches} tokens')
    
    diffusion = DiffusionV2(num_steps=1000, schedule='linear', prediction='epsilon', device=device)
    ema = EMA(model, decay=0.9999)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    best_val = float('inf')
    patience = 0
    patience_limit = 20
    start = time.time()
    
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, diffusion, train_loader, optimizer, device)
        ema.update(model)
        val_loss = validate_model(ema, diffusion, val_loader, device)
        scheduler.step()
        
        if val_loss < best_val:
            best_val = val_loss
            patience = 0
            torch.save(ema.state_dict(), os.path.join(exp_dir, 'best_image_dit_sd19.pt'))
        else:
            patience += 1
        
        if epoch % 10 == 0 or epoch == 1:
            print(f'Epoch {epoch:3d} | Train: {train_loss:.4f} | Val: {val_loss:.4f} | Best: {best_val:.4f} | patience {patience}/{patience_limit} | {time.time()-start:.0f}s')
        
        if patience >= patience_limit:
            print(f'Early stopping at epoch {epoch}. Best: {best_val:.4f}')
            break
        
        if epoch % 25 == 0:
            save_grid(ema, diffusion, device,
                     os.path.join(exp_dir, f'image_dit_sd19_ep{epoch}.png'),
                     num_classes=36, cols=4, cfg=3.0, sample_steps=50)
    
    print(f'\nBest val: {best_val:.4f}')
    
    # final samples
    ema.load_state_dict(torch.load(os.path.join(exp_dir, 'best_image_dit_sd19.pt'), weights_only=True, map_location=device))
    for cfg in [1.0, 3.0, 5.0]:
        save_grid(ema, diffusion, device,
                 os.path.join(exp_dir, f'image_dit_sd19_cfg{cfg}.png'),
                 num_classes=62, cols=4, cfg=cfg, sample_steps=50)
        print(f'Saved image_dit_sd19_cfg{cfg}.png')
    
    print(f'Done! Total: {time.time()-start:.0f}s')
