import wandb
wandb.login()
import os
from pathlib import Path
from tqdm.auto import tqdm

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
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
#  nnU-Net Building Blocks
# =========================

class ConvDropoutNormNonlin(nn.Module):
    """
    nnU-Net style convolutional block:
    Conv2d -> Dropout (optional) -> InstanceNorm2d -> LeakyReLU
    
    Based on nnUNet's ConvDropoutNormNonlin
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, 
                 padding=1, dropout_p=None, norm_op=nn.InstanceNorm2d,
                 nonlin=nn.LeakyReLU, nonlin_kwargs={'negative_slope': 1e-2, 'inplace': True}):
        super().__init__()
        
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, 
                              stride=stride, padding=padding, bias=False)
        
        self.dropout = nn.Dropout2d(p=dropout_p) if dropout_p is not None and dropout_p > 0 else None
        
        self.norm = norm_op(out_channels, affine=True)
        self.nonlin = nonlin(**nonlin_kwargs)
    
    def forward(self, x):
        x = self.conv(x)
        if self.dropout is not None:
            x = self.dropout(x)
        x = self.norm(x)
        x = self.nonlin(x)
        return x


class StackedConvLayers(nn.Module):
    """
    nnU-Net style stacked convolutional layers.
    First conv may have stride > 1 for downsampling.
    """
    def __init__(self, in_channels, out_channels, num_convs=2, 
                 first_stride=1, dropout_p=None):
        super().__init__()
        
        layers = []
        for i in range(num_convs):
            if i == 0:
                layers.append(
                    ConvDropoutNormNonlin(
                        in_channels, out_channels, 
                        kernel_size=3, stride=first_stride, padding=1,
                        dropout_p=dropout_p
                    )
                )
            else:
                layers.append(
                    ConvDropoutNormNonlin(
                        out_channels, out_channels,
                        kernel_size=3, stride=1, padding=1,
                        dropout_p=dropout_p
                    )
                )
        
        self.blocks = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.blocks(x)


class ResidualBlock(nn.Module):
    """
    Residual block used in nnU-Net ResEnc variant.
    """
    def __init__(self, in_channels, out_channels, stride=1, dropout_p=None):
        super().__init__()
        
        self.conv1 = ConvDropoutNormNonlin(
            in_channels, out_channels, kernel_size=3, 
            stride=stride, padding=1, dropout_p=dropout_p
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.InstanceNorm2d(out_channels, affine=True)
        )
        
        # Skip connection - downsample if needed
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.InstanceNorm2d(out_channels, affine=True)
            )
        else:
            self.skip = nn.Identity()
        
        self.nonlin = nn.LeakyReLU(negative_slope=1e-2, inplace=True)
    
    def forward(self, x):
        residual = self.skip(x)
        out = self.conv1(x)
        out = self.conv2(out)
        out = out + residual
        out = self.nonlin(out)
        return out


class UpsampleBlock(nn.Module):
    """
    nnU-Net style upsampling block using transposed convolution.
    """
    def __init__(self, in_channels, out_channels, kernel_size=2, stride=2):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(
            in_channels, out_channels, 
            kernel_size=kernel_size, stride=stride, bias=False
        )
        self.norm = nn.InstanceNorm2d(out_channels, affine=True)
        self.nonlin = nn.LeakyReLU(negative_slope=1e-2, inplace=True)
    
    def forward(self, x):
        x = self.upsample(x)
        x = self.norm(x)
        x = self.nonlin(x)
        return x


# =========================
#  nnU-Net 2D Architecture
# =========================

class nnUNet2D(nn.Module):
    """
    nnU-Net 2D implementation following the original architecture design.
    
    Architecture from diagram:
    - Encoder: 32 → 64 → 128 → 256 → 320 → 320 (bottleneck)
    - 5 pooling operations via strided convolutions
    - 3x3 convolutions with Instance Normalization + LeakyReLU
    - Transposed convolutions for upsampling
    - Skip connections with concatenation
    - Deep supervision outputs
    
    Reference: Isensee, F., et al. "nnU-Net: a self-configuring method for 
    deep learning-based biomedical image segmentation." Nature methods (2021).
    """
    
    def __init__(self, n_channels=1, n_classes=1, 
                 features_per_stage=None, num_conv_per_stage=2, 
                 deep_supervision=True, use_residual=False, 
                 dropout_p=None, use_strided_conv=True):
        """
        Args:
            n_channels: Number of input channels
            n_classes: Number of output classes  
            features_per_stage: List of features for each stage. 
                                Default: [32, 64, 128, 256, 320, 320] (as in nnU-Net diagram)
            num_conv_per_stage: Number of conv blocks per stage
            deep_supervision: Whether to use deep supervision outputs
            use_residual: Whether to use residual blocks instead of plain convs
            dropout_p: Dropout probability (None = no dropout)
            use_strided_conv: Use strided convolutions for downsampling (True) or MaxPool (False)
        """
        super().__init__()
        
        # Default nnU-Net feature progression from diagram:
        # 32 → 64 → 128 → 256 → 320 → 320
        if features_per_stage is None:
            features_per_stage = [32, 64, 128, 256, 320, 320]
        
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.deep_supervision = deep_supervision
        self.features_per_stage = features_per_stage
        self.num_pool = len(features_per_stage) - 1  # 5 pooling ops for 6 stages
        self.use_strided_conv = use_strided_conv
        
        # Build encoder
        self.encoder_stages = nn.ModuleList()
        self.downsample_ops = nn.ModuleList()
        
        in_feat = n_channels
        for i in range(len(features_per_stage)):
            out_feat = features_per_stage[i]
            
            if use_residual:
                stage = ResidualBlock(in_feat, out_feat, stride=1, dropout_p=dropout_p)
            else:
                stage = StackedConvLayers(
                    in_feat, out_feat, 
                    num_convs=num_conv_per_stage,
                    first_stride=1, dropout_p=dropout_p
                )
            
            self.encoder_stages.append(stage)
            
            # Add downsampling after each stage except the last (bottleneck)
            if i < self.num_pool:
                if use_strided_conv:
                    # Strided convolution for downsampling (as shown in diagram with "2,2")
                    self.downsample_ops.append(
                        nn.Sequential(
                            nn.Conv2d(out_feat, out_feat, kernel_size=3, stride=2, padding=1, bias=False),
                            nn.InstanceNorm2d(out_feat, affine=True),
                            nn.LeakyReLU(negative_slope=1e-2, inplace=True)
                        )
                    )
                else:
                    self.downsample_ops.append(nn.MaxPool2d(2, 2))
            
            in_feat = out_feat
        
        # Build decoder
        self.upsample_ops = nn.ModuleList()
        self.decoder_stages = nn.ModuleList()
        
        for i in range(self.num_pool - 1, -1, -1):
            in_feat = features_per_stage[i + 1]
            out_feat = features_per_stage[i]
            
            # Transposed convolution for upsampling (as shown in diagram)
            self.upsample_ops.append(UpsampleBlock(in_feat, out_feat))
            
            # After concat with skip connection: out_feat * 2 -> out_feat
            if use_residual:
                decoder_block = ResidualBlock(
                    out_feat * 2, out_feat, stride=1, dropout_p=dropout_p
                )
            else:
                decoder_block = StackedConvLayers(
                    out_feat * 2, out_feat,
                    num_convs=num_conv_per_stage,
                    first_stride=1, dropout_p=dropout_p
                )
            
            self.decoder_stages.append(decoder_block)
        
        # Segmentation outputs (1x1 conv as shown in diagram)
        # For deep supervision: outputs at multiple resolutions
        self.seg_outputs = nn.ModuleList()
        for i in range(self.num_pool):
            out_feat = features_per_stage[self.num_pool - 1 - i]
            self.seg_outputs.append(
                nn.Conv2d(out_feat, n_classes, kernel_size=1, bias=False)
            )
    
    def forward(self, x):
        """
        Forward pass following nnU-Net architecture:
        1. Encoder with skip connections stored
        2. Decoder with skip connections concatenated
        3. Deep supervision outputs at multiple scales
        """
        # Encoder path
        skips = []
        out = x
        
        for i in range(len(self.encoder_stages)):
            out = self.encoder_stages[i](out)
            
            if i < self.num_pool:
                skips.append(out)  # Store for skip connection
                out = self.downsample_ops[i](out)  # Strided conv or MaxPool
        
        # Decoder path with skip connections
        seg_outputs = []
        
        for i in range(len(self.decoder_stages)):
            # Upsample via transposed convolution
            out = self.upsample_ops[i](out)
            
            # Get corresponding skip connection (from encoder)
            skip = skips[-(i + 1)]
            
            # Handle size mismatch (crop or interpolate)
            if out.shape[2:] != skip.shape[2:]:
                # Center crop skip to match upsampled size (as in original nnU-Net)
                diff_h = skip.shape[2] - out.shape[2]
                diff_w = skip.shape[3] - out.shape[3]
                if diff_h > 0 or diff_w > 0:
                    skip = skip[:, :, 
                                diff_h//2 : skip.shape[2] - (diff_h - diff_h//2),
                                diff_w//2 : skip.shape[3] - (diff_w - diff_w//2)]
                else:
                    out = F.interpolate(out, size=skip.shape[2:], mode='bilinear', align_corners=False)
            
            # Concatenate skip connection
            out = torch.cat([out, skip], dim=1)
            
            # Decoder convolutions
            out = self.decoder_stages[i](out)
            
            # Segmentation output at this scale (1x1 conv)
            seg_outputs.append(self.seg_outputs[i](out))
        
        if self.deep_supervision and self.training:
            # Return all outputs for deep supervision loss (low-res to high-res)
            return seg_outputs
        else:
            # Return only final high-resolution output
            return seg_outputs[-1]


class nnUNetResEnc2D(nnUNet2D):
    """
    nnU-Net with Residual Encoder - uses residual blocks by default.
    Same architecture as nnUNet2D but with residual connections in encoder/decoder blocks.
    """
    def __init__(self, n_channels=1, n_classes=1, features_per_stage=None,
                 num_conv_per_stage=2, deep_supervision=True,
                 dropout_p=None, use_strided_conv=True):
        super().__init__(
            n_channels=n_channels,
            n_classes=n_classes,
            features_per_stage=features_per_stage,
            num_conv_per_stage=num_conv_per_stage,
            deep_supervision=deep_supervision,
            use_residual=True,
            dropout_p=dropout_p,
            use_strided_conv=use_strided_conv
        )


# =========================
#  Loss Functions
# =========================

def dice_coef(pred, target, eps=1e-5):
    """
    Compute Dice coefficient.
    pred and target are tensors with values in [0, 1].
    """
    pred = pred.contiguous().view(pred.shape[0], -1)
    target = target.contiguous().view(target.shape[0], -1)

    intersection = (pred * target).sum(dim=1)
    union = pred.sum(dim=1) + target.sum(dim=1)

    dice = (2 * intersection + eps) / (union + eps)
    return dice.mean()


def dice_loss_from_logits(logits, targets):
    probs = torch.sigmoid(logits)
    return 1.0 - dice_coef(probs, targets)


class DeepSupervisionLoss(nn.Module):
    """
    Deep supervision loss for nnU-Net.
    Applies loss at multiple scales with decreasing weights.
    """
    def __init__(self, loss_fn, weights=None):
        super().__init__()
        self.loss_fn = loss_fn
        self.weights = weights
    
    def forward(self, outputs, target):
        """
        Args:
            outputs: List of outputs at different scales (low res -> high res)
            target: Ground truth mask at highest resolution
        """
        if not isinstance(outputs, (list, tuple)):
            outputs = [outputs]
        
        # Compute weights if not provided
        if self.weights is None:
            # Weights decrease by half for each lower resolution
            n = len(outputs)
            weights = [1 / (2 ** i) for i in range(n)]
            # Normalize
            weight_sum = sum(weights)
            weights = [w / weight_sum for w in weights]
        else:
            weights = self.weights
        
        total_loss = 0
        for i, out in enumerate(outputs):
            # Downsample target to match output resolution if needed
            if out.shape[2:] != target.shape[2:]:
                target_scaled = F.interpolate(
                    target, size=out.shape[2:], 
                    mode='nearest'
                )
            else:
                target_scaled = target
            
            total_loss += weights[i] * self.loss_fn(out, target_scaled)
        
        return total_loss


def combined_loss(logits, targets):
    """Combined BCE + Dice loss."""
    bce = nn.BCEWithLogitsLoss()
    loss_bce = bce(logits, targets)
    loss_dice = dice_loss_from_logits(logits, targets)
    return 0.5 * loss_bce + 0.5 * loss_dice


# =========================
#  Train & Validate
# =========================

def train_one_epoch(model, loader, optimizer, device, epoch, total_epochs, deep_supervision=True):
    model.train()
    running_loss = 0.0
    running_dice = 0.0
    
    if deep_supervision:
        loss_fn = DeepSupervisionLoss(combined_loss)
    
    progress_bar = tqdm(
        loader,
        desc=f"Train epoch {epoch}/{total_epochs}",
        unit="batch"
    )

    for imgs, msks in progress_bar:
        imgs = imgs.to(device)
        msks = msks.to(device)

        outputs = model(imgs)
        
        if deep_supervision and isinstance(outputs, list):
            loss = loss_fn(outputs, msks)
            # Use final output for metrics
            logits = outputs[-1]
        else:
            logits = outputs
            loss = combined_loss(logits, msks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * imgs.size(0)

        # Dice on train (binarized)
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()
        dice = dice_coef(preds, msks)
        running_dice += dice.item() * imgs.size(0)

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

    # Classification metrics
    tp = fp = tn = fn = 0.0

    # Regression-style metrics
    sse = 0.0
    mae_sum = 0.0
    sum_y = 0.0
    sum_y2 = 0.0
    total_pixels = 0

    eps = 1e-7

    progress_bar = tqdm(
        loader,
        desc=f"Val   epoch {epoch}/{total_epochs}",
        unit="batch"
    )

    for imgs, msks in progress_bar:
        imgs = imgs.to(device)
        msks = msks.to(device)

        outputs = model(imgs)
        
        # In eval mode, model returns only final output
        if isinstance(outputs, list):
            logits = outputs[-1]
        else:
            logits = outputs

        loss_bce = bce(logits, msks)
        loss_dice = dice_loss_from_logits(logits, msks)
        loss = 0.5 * loss_bce + 0.5 * loss_dice

        running_loss += loss.item() * imgs.size(0)

        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()

        # Dice on binary predictions
        dice_batch = dice_coef(preds, msks)
        running_dice += dice_batch.item() * imgs.size(0)

        # Flatten for metrics
        preds_flat = preds.view(-1)
        targets_flat = msks.view(-1)
        probs_flat = probs.view(-1)

        # Confusion matrix
        tp += (preds_flat * targets_flat).sum().item()
        fp += (preds_flat * (1 - targets_flat)).sum().item()
        fn += ((1 - preds_flat) * targets_flat).sum().item()
        tn += ((1 - preds_flat) * (1 - targets_flat)).sum().item()

        # Regression metrics
        diff = probs_flat - targets_flat
        sse += (diff ** 2).sum().item()
        mae_sum += diff.abs().sum().item()

        sum_y += targets_flat.sum().item()
        sum_y2 += (targets_flat ** 2).sum().item()
        total_pixels += targets_flat.numel()

        progress_bar.set_postfix(loss=loss.item(), dice=dice_batch.item())

    avg_loss = running_loss / len(loader.dataset)
    avg_dice = running_dice / len(loader.dataset)

    # Classification metrics
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    accuracy = (tp + tn) / (tp + tn + fp + fn + eps)
    iou = tp / (tp + fp + fn + eps)

    # Regression metrics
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
#  W&B Helper for Images
# =========================

@torch.no_grad()
def log_example_slices(model, loader, device, epoch):
    """
    Log image + GT mask + prediction to W&B.
    Uses only first batch as example.
    """
    model.eval()
    try:
        imgs, msks = next(iter(loader))
    except StopIteration:
        return

    imgs = imgs.to(device)
    msks = msks.to(device)

    outputs = model(imgs)
    if isinstance(outputs, list):
        logits = outputs[-1]
    else:
        logits = outputs
    
    probs = torch.sigmoid(logits)
    preds = (probs > 0.5).float()

    # Take first image from batch
    img_np = imgs[0, 0].detach().cpu().numpy()
    gt_np = msks[0, 0].detach().cpu().numpy()
    pred_np = preds[0, 0].detach().cpu().numpy()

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

    # Paths
    train_images = "data/train/images"
    train_masks = "data/train/masks"
    val_images = "data/val/images"
    val_masks = "data/val/masks"

    train_dataset = AISDPngDataset(train_images, train_masks)
    val_dataset = AISDPngDataset(val_images, val_masks)

    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=0)

    # nnU-Net configuration (matching architecture diagram)
    # Feature progression: 32 → 64 → 128 → 256 → 320 → 320
    # 5 pooling operations, strided convolutions for downsampling
    use_residual = False  # Set to True for nnUNet ResEnc variant
    deep_supervision = True
    features_per_stage = [32, 64, 128, 256, 320, 320]  # As shown in diagram
    
    if use_residual:
        model = nnUNetResEnc2D(
            n_channels=1, 
            n_classes=1, 
            features_per_stage=features_per_stage,
            deep_supervision=deep_supervision,
            use_strided_conv=True  # Strided conv for downsampling as in diagram
        ).to(device)
        model_name = "nnUNet_ResEnc_2D"
    else:
        model = nnUNet2D(
            n_channels=1, 
            n_classes=1, 
            features_per_stage=features_per_stage,
            deep_supervision=deep_supervision,
            use_strided_conv=True  # Strided conv for downsampling as in diagram
        ).to(device)
        model_name = "nnUNet_2D"
    
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    # Learning rate scheduler (nnU-Net uses polynomial LR decay)
    num_epochs = 80
    scheduler = torch.optim.lr_scheduler.PolynomialLR(
        optimizer, total_iters=num_epochs, power=0.9
    )

    best_val_dice = 0.0
    os.makedirs("checkpoints", exist_ok=True)

    # --- W&B: init run ---
    wandb.init(
        project="avc_ct_segmentation",
        name=f"{model_name.lower()}_baseline",
        config={
            "model": model_name,
            "loss": "DeepSupervision(0.5*BCE + 0.5*Dice)" if deep_supervision else "0.5*BCE + 0.5*Dice",
            "lr": 1e-3,
            "lr_scheduler": "PolynomialLR (power=0.9)",
            "batch_size": 4,
            "epochs": num_epochs,
            "features_per_stage": str(features_per_stage),
            "num_pool": len(features_per_stage) - 1,
            "deep_supervision": deep_supervision,
            "use_residual": use_residual,
            "use_strided_conv": True,
            "train_images": str(train_images),
            "val_images": str(val_images),
        }
    )

    for epoch in range(1, num_epochs + 1):
        train_loss, train_dice = train_one_epoch(
            model, train_loader, optimizer, device, epoch, num_epochs, 
            deep_supervision=deep_supervision
        )
        val_metrics = eval_one_epoch(
            model, val_loader, device, epoch, num_epochs
        )
        
        # Step scheduler
        scheduler.step()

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

        # --- W&B: log metrics ---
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

        # Log example images every 10 epochs
        if epoch % 10 == 0:
            log_example_slices(model, val_loader, device, epoch)

        # Save best model
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            torch.save(model.state_dict(), "checkpoints/best_nnunet.pth")
            print(f"  🔥 New best model saved (Dice={best_val_dice:.4f})")

    print("Training done. Best val Dice:", best_val_dice)
    
    # --- W&B: save summary ---
    wandb.summary["best_val_dice"] = best_val_dice
    wandb.finish()


if __name__ == "__main__":
    main()
