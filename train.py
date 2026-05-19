"""
Training script for U-Net on Stanford Background Dataset.

Trains with three loss configurations sequentially:
  1. Cross-Entropy Loss only
  2. Dice Loss only
  3. Combined CE + Dice Loss

Logs all metrics to SwanLab.

Usage:
    python train.py --data_root ./iccv09Data --loss_config ce
    python train.py --data_root ./iccv09Data --loss_config dice
    python train.py --data_root ./iccv09Data --loss_config ce_dice

Or run all three experiments:
    python train.py --data_root ./iccv09Data --loss_config all
"""

import os
import argparse
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from dataset import get_dataloaders, StanfordBackgroundDataset
from model import UNet
from losses import get_loss_function
from metrics import compute_miou, compute_pixel_accuracy, compute_map

import swanlab


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    total_samples = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        bs = images.size(0)
        total_loss += loss.item() * bs
        total_samples += bs

    return total_loss / max(total_samples, 1)


@torch.no_grad()
def validate(model, loader, criterion, device, num_classes):
    model.eval()
    total_loss = 0.0
    total_samples = 0

    # For mIoU computation: accumulate confusion matrix
    conf_matrix = torch.zeros(num_classes, num_classes, dtype=torch.long)
    # Store logits/labels for mAP (computed per-epoch)
    all_logits = []
    all_labels = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        loss = criterion(logits, labels)

        bs = images.size(0)
        total_loss += loss.item() * bs
        total_samples += bs

        # Accumulate confusion matrix: conf_matrix[gt, pred]
        preds = logits.argmax(dim=1)  # (B, H, W)
        valid_mask = (labels != 255)
        preds_flat = preds[valid_mask].cpu()
        labels_flat = labels[valid_mask].cpu()

        indices = labels_flat * num_classes + preds_flat
        conf_matrix += torch.bincount(indices, minlength=num_classes**2).reshape(num_classes, num_classes)

        # Save for mAP
        all_logits.append(logits.cpu())
        all_labels.append(labels.cpu())

    avg_loss = total_loss / max(total_samples, 1)
    miou = compute_miou(conf_matrix, num_classes)
    pixel_acc = compute_pixel_accuracy(conf_matrix)

    # Compute mAP from accumulated logits/labels
    all_logits_cat = torch.cat(all_logits, dim=0)
    all_labels_cat = torch.cat(all_labels, dim=0)
    map_val = compute_map(all_logits_cat, all_labels_cat, num_classes, ignore_index=255)

    return avg_loss, miou, pixel_acc, map_val


def run_experiment(args, loss_config):
    """Run a single training experiment with the given loss configuration."""

    # SwanLab init
    run_name = f"unet_{loss_config}"
    swanlab.init(
        project="unet-stanford-bg",
        experiment_name=run_name,
        config={
            "loss_config": loss_config,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "crop_size": args.crop_size,
            "optimizer": "Adam",
            "scheduler": "CosineAnnealingLR",
            "model": "UNet",
            "num_classes": StanfordBackgroundDataset.NUM_CLASSES,
            "dataset": "Stanford Background",
            "train_val_split": "80/20",
        },
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"Experiment: {loss_config} | Device: {device}")
    print(f"{'='*60}")

    num_classes = StanfordBackgroundDataset.NUM_CLASSES

    # Data
    train_loader, val_loader = get_dataloaders(
        args.data_root,
        batch_size=args.batch_size,
        crop_size=args.crop_size,
        num_workers=args.num_workers,
    )

    # Model (random initialization, no pretrained weights)
    # Use base_channels=32 to reduce overfitting on small dataset (7.7M vs 31M params)
    model = UNet(in_channels=3, num_classes=num_classes, base_channels=32)
    model = model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    # Compute class weights for weighted CE to handle imbalance
    class_weights = compute_class_weights(train_loader, num_classes, device)
    print(f"Class weights: {[f'{w:.3f}' for w in class_weights.tolist()]}")

    # Loss
    criterion = get_loss_function(loss_config, ignore_index=255, class_weights=class_weights)

    # Optimizer & Scheduler
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    # Training loop
    best_miou = 0.0
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_miou, val_acc, val_map = validate(model, val_loader, criterion, device, num_classes)
        scheduler.step()

        # Log to SwanLab
        swanlab.log({
            "train/loss": train_loss,
            "val/loss": val_loss,
            "val/mIoU": val_miou,
            "val/pixel_acc": val_acc,
            "val/mAP": val_map,
            "train/lr": optimizer.param_groups[0]["lr"],
            "epoch": epoch,
        })

        print(f"Epoch [{epoch:3d}/{args.epochs}] "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"Val mIoU: {val_miou:.4f} | "
              f"Val Acc: {val_acc:.4f} | "
              f"Val mAP: {val_map:.4f}")

        # Save best model
        if val_miou > best_miou:
            best_miou = val_miou
            save_dir = os.path.join(args.save_dir, loss_config)
            os.makedirs(save_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(save_dir, "best_model.pth"))
            print(f"  -> New best mIoU: {best_miou:.4f}, model saved.")

    print(f"\n[{loss_config}] Best Val mIoU: {best_miou:.4f}\n")
    swanlab.finish()
    return best_miou


def compute_class_weights(train_loader, num_classes, device):
    """Pre-computed class weights based on full dataset pixel distribution.
    Distribution: sky=14.55%, tree=14.10%, road=22.64%, grass=6.88%,
                  water=4.02%, building=22.73%, mountain=1.35%, foreground=13.73%
    Weights = sqrt(1/freq), normalized to mean=1.
    """
    freqs = torch.tensor([0.1455, 0.1410, 0.2264, 0.0688,
                          0.0402, 0.2273, 0.0135, 0.1373])
    weights = 1.0 / freqs
    weights = torch.sqrt(weights)
    weights = weights / weights.mean()
    weights = torch.clamp(weights, min=0.5, max=3.0)
    return weights.to(device)


def main():
    parser = argparse.ArgumentParser(description="U-Net Training on Stanford Background")
    parser.add_argument("--data_root", type=str, default="./iccv09Data",
                        help="Path to iccv09Data directory")
    parser.add_argument("--loss_config", type=str, default="all",
                        choices=["ce", "dice", "ce_dice", "all"],
                        help="Loss configuration to train with")
    parser.add_argument("--epochs", type=int, default=100,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8,
                        help="Batch size for training")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Learning rate")
    parser.add_argument("--crop_size", type=int, default=256,
                        help="Training crop size (H=W)")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="DataLoader num_workers")
    parser.add_argument("--save_dir", type=str, default="./checkpoints",
                        help="Directory to save model checkpoints")
    args = parser.parse_args()

    if args.loss_config == "all":
        configs = ["ce", "dice", "ce_dice"]
    else:
        configs = [args.loss_config]

    results = {}
    for cfg in configs:
        best_miou = run_experiment(args, cfg)
        results[cfg] = best_miou

    # Summary
    print("\n" + "=" * 60)
    print("EXPERIMENT SUMMARY")
    print("=" * 60)
    for cfg, miou in results.items():
        print(f"  {cfg:10s} -> Best Val mIoU: {miou:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
