"""
Resume Image DiT training from rescued checkpoint.
Fixes: EMA decay 0.999, saves both model+EMA, logs every epoch.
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
    parser.add_argument('--resume', type=str, default='best_image_dit_sd19_trained.pt')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=1024)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--ema_decay', type=float, default=0.999)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()
    
    device = torch.device(args.device)
    exp_dir = os.path.dirname(os.path.abspath(__file__))
    
    print(f'Config: resume={args.resume}, EMA decay={args.ema_decay}, lr={args.lr}')
    
    # load data
    sd19_path = os.path.join(exp_dir, '..', 'nist_sd19_data', 'sd19_128_train.npz')
    data = np.load(sd19_path)
    images, labels = data['images'], data['labels']
    print(f'Loaded {len(images)} images')
    
    tr_imgs, val_imgs, tr_lbls, val_lbls = train_test_split(
        images, labels, test_size=0.05, stratify=labels, random_state=42
    )
    print(f'Train: {len(tr_imgs)}, Val: {len(val_imgs)}')
    
    train_ds = SD19Dataset(tr_imgs, tr_lbls, target_size=128, antialias_method='gaussian')
    val_ds = SD19Dataset(val_imgs, val_lbls, target_size=128, antialias_method='gaussian')
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                             num_workers=16, pin_memory=True, persistent_workers=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=8)
    
    # build model and load rescued weights
    model = DiTv2(img_size=128, patch_size=8, num_classes=62,
                 d_model=384, num_heads=8, num_layers=8).to(device)
    
    resume_path = os.path.join(exp_dir, args.resume)
    if os.path.exists(resume_path):
        state = torch.load(resume_path, weights_only=True, map_location=device)
        model.load_state_dict(state)
        print(f'Loaded weights from {args.resume}')
    else:
        print(f'WARNING: {resume_path} not found, training from scratch')
    
    params = sum(p.numel() for p in model.parameters())
    print(f'Model: {params:,} params')
    
    diffusion = DiffusionV2(num_steps=1000, schedule='linear', prediction='epsilon', device=device)
    
    # EMA with FIXED decay (0.999, not 0.9999)
    ema = EMA(model, decay=args.ema_decay)
    # initialize EMA from current model weights (not random)
    ema.shadow.load_state_dict(model.state_dict())
    print(f'EMA initialized from model weights (decay={args.ema_decay})')
    
    # lower LR since we're resuming from a partially trained model
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    best_val = float('inf')
    patience = 0
    start = time.time()
    
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, diffusion, train_loader, optimizer, device)
        ema.update(model)
        
        # validate with BOTH model and EMA to verify EMA is working
        val_loss_model = validate_model(model, diffusion, val_loader, device)
        val_loss_ema = validate_model(ema, diffusion, val_loader, device)
        
        scheduler.step()
        lr_now = optimizer.param_groups[0]['lr']
        
        # use model val for best/patience (EMA as bonus)
        if val_loss_model < best_val:
            best_val = val_loss_model
            patience = 0
            torch.save(model.state_dict(), os.path.join(exp_dir, 'best_image_dit_model.pt'))
            torch.save(ema.state_dict(), os.path.join(exp_dir, 'best_image_dit_ema.pt'))
        else:
            patience += 1
        
        print(f'Epoch {epoch:3d}/{args.epochs} | train {train_loss:.4f} | val_model {val_loss_model:.4f} | val_ema {val_loss_ema:.4f} | best {best_val:.4f} | patience {patience}/{args.patience} | lr {lr_now:.2e} | {time.time()-start:.0f}s')
        
        if epoch % 25 == 0:
            save_grid(model, diffusion, device,
                     os.path.join(exp_dir, f'image_dit_resume_ep{epoch}.png'),
                     num_classes=36, cols=4, cfg=3.0, sample_steps=50)
        
        if patience >= args.patience:
            print(f'Early stopping at epoch {epoch}. Best val: {best_val:.4f}')
            break
    
    print(f'\nBest val (model): {best_val:.4f}')
    
    # final samples from best model
    model.load_state_dict(torch.load(os.path.join(exp_dir, 'best_image_dit_model.pt'), weights_only=True, map_location=device))
    for cfg in [1.0, 3.0, 5.0]:
        save_grid(model, diffusion, device,
                 os.path.join(exp_dir, f'image_dit_final_cfg{cfg}.png'),
                 num_classes=62, cols=4, cfg=cfg, sample_steps=50)
        print(f'Saved image_dit_final_cfg{cfg}.png')
    
    # also samples from EMA for comparison
    ema.load_state_dict(torch.load(os.path.join(exp_dir, 'best_image_dit_ema.pt'), weights_only=True, map_location=device))
    save_grid(ema, diffusion, device,
             os.path.join(exp_dir, 'image_dit_final_ema_cfg3.png'),
             num_classes=62, cols=4, cfg=3.0, sample_steps=50)
    print('Saved image_dit_final_ema_cfg3.png')
    
    print(f'Done! Total: {time.time()-start:.0f}s')
