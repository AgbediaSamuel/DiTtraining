"""
Fine-tune DiT v2 on augmented personal handwriting images.
Uses on-the-fly augmentation for 20x effective data expansion.
"""
import os
import torch
import torch.nn.functional as F
import numpy as np
import sys
import time
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dit_v2 import DiTv2, DiffusionV2, EMA, train_one_epoch, validate_model, save_grid
from augment import augment_char_image


class AugmentedPersonalDataset(Dataset):
    """Personal character images with on-the-fly augmentation."""
    def __init__(self, images, labels, label_map, augment=True):
        self.images = images  # uint8 numpy
        self.labels = [label_map[l] for l in labels]
        self.augment = augment
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img = self.images[idx]
        if self.augment:
            img = augment_char_image(img)
        img = torch.tensor(img, dtype=torch.float32).unsqueeze(0) / 255.0
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return img, label


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--pretrained', type=str, default='../best_emnist_v2_final.pt')
    parser.add_argument('--freeze_layers', type=int, default=3, help='freeze first N transformer blocks')
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    emnist_classes = [str(i) for i in range(10)] + [chr(i) for i in range(65, 91)] + [chr(i) for i in range(97, 123)]
    label_map = {c: i for i, c in enumerate(emnist_classes)}

    base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'personal_data')
    canvas_path = os.path.join(base_dir, 'personal_images.npz')
    data = np.load(canvas_path, allow_pickle=True)
    imgs = data['images']
    lbls = data['labels']

    mask = [i for i, l in enumerate(lbls) if len(str(l)) == 1 and str(l) in label_map]
    imgs = imgs[mask]
    lbls = [str(lbls[i]) for i in mask]
    print(f'Personal data: {len(imgs)} samples, {len(set(lbls))} classes')

    train_imgs, val_imgs, train_lbls, val_lbls = train_test_split(
        imgs, lbls, test_size=0.15, stratify=lbls, random_state=42
    )

    train_ds = AugmentedPersonalDataset(train_imgs, train_lbls, label_map, augment=True)
    val_ds = AugmentedPersonalDataset(val_imgs, val_lbls, label_map, augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=2)
    print(f'Train: {len(train_ds)} (augmented on-the-fly), Val: {len(val_ds)}')

    model = DiTv2(img_size=32, patch_size=4, num_classes=62).to(device)

    pretrained_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.pretrained)
    if os.path.exists(pretrained_path):
        state = torch.load(pretrained_path, weights_only=True, map_location=device)
        clean = {k.replace('_orig_mod.', ''): v for k, v in state.items()}
        model.load_state_dict(clean)
        print(f'Loaded pretrained weights')

    # freeze first N transformer blocks
    if args.freeze_layers > 0:
        frozen = 0
        for i, block in enumerate(model.blocks):
            if i < args.freeze_layers:
                for p in block.parameters():
                    p.requires_grad_(False)
                frozen += sum(p.numel() for p in block.parameters())
        # also freeze patch embedding and positional embedding
        model.patch_embed.weight.requires_grad_(False)
        model.patch_embed.bias.requires_grad_(False)
        model.pos_embed.requires_grad_(False)
        frozen += model.patch_embed.weight.numel() + model.patch_embed.bias.numel() + model.pos_embed.numel()
        
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f'Frozen: {frozen:,} params, Trainable: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)')

    diffusion = DiffusionV2(num_steps=1000, schedule='linear', prediction='epsilon', device=device)
    ema = EMA(model, decay=0.9999)
    
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    exp_dir = os.path.dirname(os.path.abspath(__file__))
    best_val = float('inf')
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, diffusion, train_loader, optimizer, device)
        ema.update(model)
        val_loss = validate_model(ema, diffusion, val_loader, device)
        scheduler.step()

        if val_loss < best_val:
            best_val = val_loss
            torch.save(ema.state_dict(), os.path.join(exp_dir, 'best_dit_personal_aug.pt'))

        if epoch % 10 == 0 or epoch == 1:
            elapsed = time.time() - start
            print(f'Epoch {epoch:3d} | Train: {train_loss:.4f} | Val: {val_loss:.4f} | Best: {best_val:.4f} | {elapsed:.0f}s')

        if epoch % 50 == 0:
            save_grid(ema, diffusion, device,
                     os.path.join(exp_dir, f'dit_personal_aug_ep{epoch}.png'),
                     num_classes=36, cols=4, cfg=3.0)

    print(f'\nBest val: {best_val:.4f}')
    ema.load_state_dict(torch.load(os.path.join(exp_dir, 'best_dit_personal_aug.pt'), weights_only=True, map_location=device))
    for cfg in [1.0, 3.0, 5.0]:
        save_grid(ema, diffusion, device,
                 os.path.join(exp_dir, f'dit_personal_aug_cfg{cfg}.png'),
                 num_classes=36, cols=4, cfg=cfg)
        print(f'Saved dit_personal_aug_cfg{cfg}.png')
    print(f'Done! Total: {time.time()-start:.0f}s')
