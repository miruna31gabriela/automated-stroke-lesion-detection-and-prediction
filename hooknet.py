import wandb
wandb.login()
import os
from pathlib import Path
from tqdm.auto import tqdm

import numpy as np
import cv2
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# =========================
#  Dataset AISD PNG
# =========================

class AISDPngDataset(Dataset):
    def __init__(self, images_dir, masks_dir, transform=None):
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.transform = transform

        # pacienții = numele folderelor din images_dir
        self.ids = sorted([p.name for p in self.images_dir.iterdir() if p.is_dir()])

        self.samples = []
        for pid in self.ids:
            img_folder = self.images_dir / pid
            for png_path in sorted(img_folder.glob("*.png")):
                slice_name = png_path.stem  # ex: "000"
                self.samples.append((pid, slice_name))

        print(f"[{self.images_dir}] Found {len(self.ids)} patients, {len(self.samples)} slices")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        pid, slice_name = self.samples[idx]
        img_path = self.images_dir / pid / f"{slice_name}.png"
        msk_path = self.masks_dir  / pid / f"{slice_name}.png"

        # citire grayscale
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        msk = cv2.imread(str(msk_path), cv2.IMREAD_GRAYSCALE)

        if img is None:
            raise RuntimeError(f"Nu pot citi imaginea: {img_path}")
        if msk is None:
            raise RuntimeError(f"Nu pot citi masca: {msk_path}")

        img = img.astype("float32")
        msk = msk.astype("int32")

        # masca binară: orice >0 devine leziune
        msk = (msk > 0).astype("float32")

        # normalizare simplă pe felie
        mean = img.mean()
        std = img.std()
        img = (img - mean) / (std + 1e-5)

        # adăugăm canal (1, H, W)
        img = np.expand_dims(img, axis=0)
        msk = np.expand_dims(msk, axis=0)

        img = torch.from_numpy(img)
        msk = torch.from_numpy(msk)

        if self.transform:
            img, msk = self.transform(img, msk)

        return img, msk


# =========================
#  UNet 2D simplu
# =========================

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet2D(nn.Module):
    def __init__(self, n_channels=1, n_classes=1):
        super().__init__()
        self.down1 = DoubleConv(n_channels, 32)
        self.pool1 = nn.MaxPool2d(2)
        self.down2 = DoubleConv(32, 64)
        self.pool2 = nn.MaxPool2d(2)
        self.down3 = DoubleConv(64, 128)
        self.pool3 = nn.MaxPool2d(2)

        self.bottleneck = DoubleConv(128, 256)

        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.conv3 = DoubleConv(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.conv2 = DoubleConv(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.conv1 = DoubleConv(64, 32)

        self.out = nn.Conv2d(32, n_classes, 1)

    def forward(self, x):
        c1 = self.down1(x)
        p1 = self.pool1(c1)

        c2 = self.down2(p1)
        p2 = self.pool2(c2)

        c3 = self.down3(p2)
        p3 = self.pool3(c3)

        bn = self.bottleneck(p3)

        u3 = self.up3(bn)
        u3 = torch.cat([u3, c3], dim=1)
        c3 = self.conv3(u3)

        u2 = self.up2(c3)
        u2 = torch.cat([u2, c2], dim=1)
        c2 = self.conv2(u2)

        u1 = self.up1(c2)
        u1 = torch.cat([u1, c1], dim=1)
        c1 = self.conv1(u1)

        logits = self.out(c1)  # (B,1,H,W)
        return logits


import torch
import torch.nn as nn
import torch.nn.functional as F

# Presupun că ai deja DoubleConv definită.
# Dacă nu, o pui pe asta:
# class DoubleConv(nn.Module):
#     def _init_(self, in_ch, out_ch):
#         super()._init_()
#         self.net = nn.Sequential(
#             nn.Conv2d(in_ch, out_ch, 3, padding=1),
#             nn.BatchNorm2d(out_ch),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(out_ch, out_ch, 3, padding=1),
#             nn.BatchNorm2d(out_ch),
#             nn.ReLU(inplace=True),
#         )
#     def forward(self, x):
#         return self.net(x)


class HookNet2D(nn.Module):
    """
    HookNet 2D following the original architecture:
    - Context branch: full encoder-decoder on 4x downsampled input (larger FOV, lower res)
    - Target branch: full encoder-decoder on original input (smaller FOV, higher res)
    - HOOK: features from context decoder are transferred to target decoder
    
    Reference: "HookNet: Multi-resolution convolutional neural networks for 
    semantic segmentation in histopathology whole-slide images"
    """

    def __init__(self, n_channels=1, n_classes=1, base_ch=32, hook_level=2):
        """
        Args:
            n_channels: input channels (1 for grayscale)
            n_classes: output classes (1 for binary segmentation)
            base_ch: base number of channels (doubles at each level)
            hook_level: decoder level where hook is applied (1=shallowest, 3=deepest)
        """
        super().__init__()
        self.hook_level = hook_level
        
        # Channel multipliers for each level
        ch = [base_ch, base_ch*2, base_ch*4, base_ch*8]  # 32, 64, 128, 256
        
        # =====================================
        # CONTEXT BRANCH (low-res, large FOV)
        # Full encoder-decoder on 4x downsampled input
        # =====================================
        
        # Context Encoder
        self.ctx_enc1 = DoubleConv(n_channels, ch[0])   # -> ch[0]
        self.ctx_pool1 = nn.MaxPool2d(2)
        self.ctx_enc2 = DoubleConv(ch[0], ch[1])        # -> ch[1]
        self.ctx_pool2 = nn.MaxPool2d(2)
        self.ctx_enc3 = DoubleConv(ch[1], ch[2])        # -> ch[2]
        self.ctx_pool3 = nn.MaxPool2d(2)
        
        # Context Bottleneck
        self.ctx_bottleneck = DoubleConv(ch[2], ch[3])  # -> ch[3]
        
        # Context Decoder
        self.ctx_up3 = nn.ConvTranspose2d(ch[3], ch[2], kernel_size=2, stride=2)
        self.ctx_dec3 = DoubleConv(ch[2] + ch[2], ch[2])  # skip from enc3
        
        self.ctx_up2 = nn.ConvTranspose2d(ch[2], ch[1], kernel_size=2, stride=2)
        self.ctx_dec2 = DoubleConv(ch[1] + ch[1], ch[1])  # skip from enc2
        
        self.ctx_up1 = nn.ConvTranspose2d(ch[1], ch[0], kernel_size=2, stride=2)
        self.ctx_dec1 = DoubleConv(ch[0] + ch[0], ch[0])  # skip from enc1
        
        # =====================================
        # TARGET BRANCH (high-res, small FOV)
        # Full encoder-decoder on original input
        # =====================================
        
        # Target Encoder
        self.tgt_enc1 = DoubleConv(n_channels, ch[0])   # -> ch[0]
        self.tgt_pool1 = nn.MaxPool2d(2)
        self.tgt_enc2 = DoubleConv(ch[0], ch[1])        # -> ch[1]
        self.tgt_pool2 = nn.MaxPool2d(2)
        self.tgt_enc3 = DoubleConv(ch[1], ch[2])        # -> ch[2]
        self.tgt_pool3 = nn.MaxPool2d(2)
        
        # Target Bottleneck
        self.tgt_bottleneck = DoubleConv(ch[2], ch[3])  # -> ch[3]
        
        # Target Decoder (with hook connections from context)
        self.tgt_up3 = nn.ConvTranspose2d(ch[3], ch[2], kernel_size=2, stride=2)
        # At hook level 3: concat with enc3 skip + context hook
        in_ch_dec3 = ch[2] + ch[2] + (ch[2] if hook_level == 3 else 0)
        self.tgt_dec3 = DoubleConv(in_ch_dec3, ch[2])
        
        self.tgt_up2 = nn.ConvTranspose2d(ch[2], ch[1], kernel_size=2, stride=2)
        # At hook level 2: concat with enc2 skip + context hook
        in_ch_dec2 = ch[1] + ch[1] + (ch[1] if hook_level == 2 else 0)
        self.tgt_dec2 = DoubleConv(in_ch_dec2, ch[1])
        
        self.tgt_up1 = nn.ConvTranspose2d(ch[1], ch[0], kernel_size=2, stride=2)
        # At hook level 1: concat with enc1 skip + context hook
        in_ch_dec1 = ch[0] + ch[0] + (ch[0] if hook_level == 1 else 0)
        self.tgt_dec1 = DoubleConv(in_ch_dec1, ch[0])
        
        # Hook adaptation conv (align channels if needed)
        if hook_level == 1:
            self.hook_conv = nn.Conv2d(ch[0], ch[0], kernel_size=1)
        elif hook_level == 2:
            self.hook_conv = nn.Conv2d(ch[1], ch[1], kernel_size=1)
        else:  # hook_level == 3
            self.hook_conv = nn.Conv2d(ch[2], ch[2], kernel_size=1)
        
        # Output layer
        self.out = nn.Conv2d(ch[0], n_classes, kernel_size=1)

    def forward(self, x):
        """
        Args:
            x: input tensor (B, 1, H, W) - high resolution target input
        Returns:
            logits: (B, n_classes, H, W)
        """
        # =====================================
        # CONTEXT BRANCH
        # Process 4x downsampled input for larger field of view
        # =====================================
        x_ctx = F.interpolate(x, scale_factor=0.25, mode="bilinear", align_corners=False)
        
        # Context Encoder
        ctx_e1 = self.ctx_enc1(x_ctx)           # (B, 32, H/4, W/4)
        ctx_p1 = self.ctx_pool1(ctx_e1)         # (B, 32, H/8, W/8)
        
        ctx_e2 = self.ctx_enc2(ctx_p1)          # (B, 64, H/8, W/8)
        ctx_p2 = self.ctx_pool2(ctx_e2)         # (B, 64, H/16, W/16)
        
        ctx_e3 = self.ctx_enc3(ctx_p2)          # (B, 128, H/16, W/16)
        ctx_p3 = self.ctx_pool3(ctx_e3)         # (B, 128, H/32, W/32)
        
        # Context Bottleneck
        ctx_bn = self.ctx_bottleneck(ctx_p3)    # (B, 256, H/32, W/32)
        
        # Context Decoder
        ctx_u3 = self.ctx_up3(ctx_bn)           # (B, 128, H/16, W/16)
        ctx_u3 = torch.cat([ctx_u3, ctx_e3], dim=1)
        ctx_d3 = self.ctx_dec3(ctx_u3)          # (B, 128, H/16, W/16)
        
        ctx_u2 = self.ctx_up2(ctx_d3)           # (B, 64, H/8, W/8)
        ctx_u2 = torch.cat([ctx_u2, ctx_e2], dim=1)
        ctx_d2 = self.ctx_dec2(ctx_u2)          # (B, 64, H/8, W/8)
        
        ctx_u1 = self.ctx_up1(ctx_d2)           # (B, 32, H/4, W/4)
        ctx_u1 = torch.cat([ctx_u1, ctx_e1], dim=1)
        ctx_d1 = self.ctx_dec1(ctx_u1)          # (B, 32, H/4, W/4)
        
        # =====================================
        # TARGET BRANCH
        # Process original high-resolution input
        # =====================================
        
        # Target Encoder
        tgt_e1 = self.tgt_enc1(x)               # (B, 32, H, W)
        tgt_p1 = self.tgt_pool1(tgt_e1)         # (B, 32, H/2, W/2)
        
        tgt_e2 = self.tgt_enc2(tgt_p1)          # (B, 64, H/2, W/2)
        tgt_p2 = self.tgt_pool2(tgt_e2)         # (B, 64, H/4, W/4)
        
        tgt_e3 = self.tgt_enc3(tgt_p2)          # (B, 128, H/4, W/4)
        tgt_p3 = self.tgt_pool3(tgt_e3)         # (B, 128, H/8, W/8)
        
        # Target Bottleneck
        tgt_bn = self.tgt_bottleneck(tgt_p3)    # (B, 256, H/8, W/8)
        
        # Target Decoder with HOOK from context branch
        # Level 3
        tgt_u3 = self.tgt_up3(tgt_bn)           # (B, 128, H/4, W/4)
        if self.hook_level == 3:
            # Upsample context decoder output to match target resolution
            hook_feat = F.interpolate(ctx_d3, size=tgt_u3.shape[2:], mode="bilinear", align_corners=False)
            hook_feat = self.hook_conv(hook_feat)
            tgt_u3 = torch.cat([tgt_u3, tgt_e3, hook_feat], dim=1)
        else:
            tgt_u3 = torch.cat([tgt_u3, tgt_e3], dim=1)
        tgt_d3 = self.tgt_dec3(tgt_u3)          # (B, 128, H/4, W/4)
        
        # Level 2 (default hook level)
        tgt_u2 = self.tgt_up2(tgt_d3)           # (B, 64, H/2, W/2)
        if self.hook_level == 2:
            # Upsample context decoder output to match target resolution
            hook_feat = F.interpolate(ctx_d2, size=tgt_u2.shape[2:], mode="bilinear", align_corners=False)
            hook_feat = self.hook_conv(hook_feat)
            tgt_u2 = torch.cat([tgt_u2, tgt_e2, hook_feat], dim=1)
        else:
            tgt_u2 = torch.cat([tgt_u2, tgt_e2], dim=1)
        tgt_d2 = self.tgt_dec2(tgt_u2)          # (B, 64, H/2, W/2)
        
        # Level 1
        tgt_u1 = self.tgt_up1(tgt_d2)           # (B, 32, H, W)
        if self.hook_level == 1:
            # Upsample context decoder output to match target resolution
            hook_feat = F.interpolate(ctx_d1, size=tgt_u1.shape[2:], mode="bilinear", align_corners=False)
            hook_feat = self.hook_conv(hook_feat)
            tgt_u1 = torch.cat([tgt_u1, tgt_e1, hook_feat], dim=1)
        else:
            tgt_u1 = torch.cat([tgt_u1, tgt_e1], dim=1)
        tgt_d1 = self.tgt_dec1(tgt_u1)          # (B, 32, H, W)
        
        # Output
        logits = self.out(tgt_d1)               # (B, 1, H, W)
        return logits

# =========================
#  Loss & metric
# =========================

def dice_coef(pred, target, eps=1e-5):
    """
    pred și target sunt tensori 0-1 (binari) sau [0,1].
    """
    # flatten
    pred = pred.contiguous().view(pred.shape[0], -1)
    target = target.contiguous().view(target.shape[0], -1)

    intersection = (pred * target).sum(dim=1)
    union = pred.sum(dim=1) + target.sum(dim=1)

    dice = (2 * intersection + eps) / (union + eps)
    return dice.mean()


def dice_loss_from_logits(logits, targets):
    probs = torch.sigmoid(logits)
    return 1.0 - dice_coef(probs, targets)


# =========================
#  Train & validate
# =========================

def train_one_epoch(model, loader, optimizer, device, epoch, total_epochs):
    model.train()
    bce = nn.BCEWithLogitsLoss()
    running_loss = 0.0
    running_dice = 0.0

    # progress bar pentru antrenare
    progress_bar = tqdm(
        loader,
        desc=f"Train epoch {epoch}/{total_epochs}",
        unit="batch"
    )

    for imgs, msks, *_ in progress_bar:   # * permite batch-uri cu sau fără pid/slice
        imgs = imgs.to(device)
        msks = msks.to(device)

        logits = model(imgs)
        loss_bce = bce(logits, msks)
        loss_dice = dice_loss_from_logits(logits, msks)
        loss = 0.5 * loss_bce + 0.5 * loss_dice

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * imgs.size(0)

        # Dice pe train (binarizat, ca la eval)
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()
        dice = dice_coef(preds, msks)
        running_dice += dice.item() * imgs.size(0)

        # actualizează informația afișată live în bară
        progress_bar.set_postfix(loss=loss.item(), dice=dice.item())

    epoch_loss = running_loss / len(loader.dataset)
    epoch_dice = running_dice / len(loader.dataset)
    return epoch_loss, epoch_dice


@torch.no_grad()
def eval_one_epoch(model, loader, device, epoch, total_epochs):
    model.eval()
    bce = nn.BCEWithLogitsLoss()

    running_loss = 0.0
    running_dice = 0.0

    # pentru clasification metrics
    tp = fp = tn = fn = 0.0

    # pentru regression-style metrics (probs vs mask)
    sse = 0.0        # sum of squared errors
    mae_sum = 0.0    # sum of absolute errors
    sum_y = 0.0      # sum of y (targets)
    sum_y2 = 0.0     # sum of y^2
    total_pixels = 0

    eps = 1e-7

    progress_bar = tqdm(
        loader,
        desc=f"Val   epoch {epoch}/{total_epochs}",
        unit="batch"
    )

    for imgs, msks, *_ in progress_bar:
        imgs = imgs.to(device)
        msks = msks.to(device)

        logits = model(imgs)
        loss_bce = bce(logits, msks)
        loss_dice = dice_loss_from_logits(logits, msks)
        loss = 0.5 * loss_bce + 0.5 * loss_dice

        running_loss += loss.item() * imgs.size(0)

        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()

        # Dice "clasic" pe predicții binare
        dice_batch = dice_coef(preds, msks)
        running_dice += dice_batch.item() * imgs.size(0)

        # flatten pentru metrics
        preds_flat = preds.view(-1)
        targets_flat = msks.view(-1)
        probs_flat = probs.view(-1)

        # confusion matrix components
        tp += (preds_flat * targets_flat).sum().item()
        fp += (preds_flat * (1 - targets_flat)).sum().item()
        fn += ((1 - preds_flat) * targets_flat).sum().item()
        tn += ((1 - preds_flat) * (1 - targets_flat)).sum().item()

        # regression metrics (probs vs target)
        diff = probs_flat - targets_flat
        sse += (diff ** 2).sum().item()
        mae_sum += diff.abs().sum().item()

        sum_y += targets_flat.sum().item()
        sum_y2 += (targets_flat ** 2).sum().item()
        total_pixels += targets_flat.numel()

        progress_bar.set_postfix(loss=loss.item(), dice=dice_batch.item())

    avg_loss = running_loss / len(loader.dataset)
    avg_dice = running_dice / len(loader.dataset)

    # classification-style metrics
    precision = tp / (tp + fp + eps)
    recall    = tp / (tp + fn + eps)
    f1        = 2 * precision * recall / (precision + recall + eps)
    accuracy  = (tp + tn) / (tp + tn + fp + fn + eps)
    iou       = tp / (tp + fp + fn + eps)

    # regression-style metrics
    mse = sse / (total_pixels + eps)
    mae = mae_sum / (total_pixels + eps)
    mean_y = sum_y / (total_pixels + eps)
    sst = sum_y2 - total_pixels * (mean_y ** 2)
    r2 = 1.0 - sse / (sst + eps)

    metrics = {
        "loss": avg_loss,
        "dice": avg_dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "mse": mse,
        "mae": mae,
        "r2": r2,
    }
    return metrics


# =========================
#  W&B helper pentru imagini
# =========================

@torch.no_grad()
def log_example_slices(model, loader, device, epoch):
    """
    Loghează o imagine + mask GT + predicție în W&B.
    Folosim doar primul batch ca exemplu.
    """
    model.eval()
    try:
        imgs, msks = next(iter(loader))
    except StopIteration:
        return

    imgs = imgs.to(device)
    msks = msks.to(device)

    logits = model(imgs)
    probs = torch.sigmoid(logits)
    preds = (probs > 0.5).float()

    # Luăm doar prima imagine din batch
    img_np = imgs[0, 0].detach().cpu().numpy()
    gt_np = msks[0, 0].detach().cpu().numpy()
    pred_np = preds[0, 0].detach().cpu().numpy()

    # W&B știe să pună transparență peste imagine pentru măști
    wandb.log({
        "examples": [
            wandb.Image(
                img_np,
                caption=f"Epoch {epoch}",
                masks={
                    "ground_truth": {"mask_data": gt_np},
                    "prediction": {"mask_data": pred_np},
                },
            )
        ]
    })


# =========================
#  Main
# =========================

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    # setează aici căile tale
    train_images = "data/train/images"
    train_masks  = "data/train/masks"
    val_images   = "data/val/images"
    val_masks    = "data/val/masks"

    train_dataset = AISDPngDataset(train_images, train_masks)
    val_dataset   = AISDPngDataset(val_images, val_masks)

    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=0)
    val_loader   = DataLoader(val_dataset,   batch_size=4, shuffle=False, num_workers=0)

    # pentru U-Net baseline
    # model = UNet2D(n_channels=1, n_classes=1).to(device)

    # pentru HookNet:
    model = HookNet2D(n_channels=1, n_classes=1, base_ch=32, hook_level=2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    num_epochs = 20
    best_val_dice = 0.0
    os.makedirs("checkpoints", exist_ok=True)

    # --- W&B: init run ---
    wandb.init(
        project="avc_ct_segmentation",      # schimbă cu numele tău de proiect
        name="hooknet2d_baseline",          # poți schimba pentru fiecare experiment
        config={
            "model": "HookNet2D",
            "loss": "0.5 * BCEWithLogits + 0.5 * DiceLoss",
            "lr": 1e-3,
            "batch_size": 4,
            "epochs": num_epochs,
            "base_channels": 32,
            "hook_level": 2,
            "context_scale": 0.25,  # 4x downsampling for context branch
            "train_images": str(train_images),
            "val_images": str(val_images),
        }
    )

    for epoch in range(1, num_epochs + 1):
        train_loss, train_dice = train_one_epoch(
            model, train_loader, optimizer, device, epoch, num_epochs
        )
        val_metrics = eval_one_epoch(
            model, val_loader, device, epoch, num_epochs
        )

        val_loss = val_metrics["loss"]
        val_dice = val_metrics["dice"]

        print(
            f"\nEpoch {epoch:02d}: "
            f"train_loss={train_loss:.4f} | "
            f"train_dice={train_dice:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_dice={val_dice:.4f} | "
            f"val_iou={val_metrics['iou']:.4f} | "
            f"val_f1={val_metrics['f1']:.4f}"
        )

        # --- W&B: log TOT ce vrei să vezi pe grafice ---
        current_lr = optimizer.param_groups[0]["lr"]
        wandb.log({
            "epoch": epoch,
            "train/loss": train_loss,
            "train/dice": train_dice,
            "val/loss": val_loss,
            "val/dice": val_dice,
            "val/iou": val_metrics["iou"],
            "val/precision": val_metrics["precision"],
            "val/recall": val_metrics["recall"],
            "val/f1": val_metrics["f1"],
            "val/accuracy": val_metrics["accuracy"],
            "val/mse": val_metrics["mse"],
            "val/mae": val_metrics["mae"],
            "val/r2": val_metrics["r2"],
            "lr": current_lr,
        })

        # salvează cel mai bun model după Dice pe val
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            torch.save(model.state_dict(), "checkpoints/best_hooknet.pth")
            print(f"  🔥 New best model saved (Dice={best_val_dice:.4f})")

    print("Training done. Best val Dice:", best_val_dice)
    # --- W&B: salvăm și în summary, ca să îl vezi ușor în UI ---
    wandb.summary["best_val_dice"] = best_val_dice

    wandb.finish()


if __name__ == "__main__":
    main()
