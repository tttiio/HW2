"""
Loss functions for semantic segmentation:
  - DiceLoss: manually implemented Dice Loss
  - CombinedLoss: CE + Dice weighted sum
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Manually implemented Dice Loss for multi-class semantic segmentation.

    Dice coefficient per class:
        D_c = (2 * sum(p_c * g_c) + smooth) / (sum(p_c) + sum(g_c) + smooth)
    where p_c is the softmax probability for class c, and g_c is the one-hot
    ground truth for class c.

    Dice Loss = 1 - mean(D_c over valid classes)

    Args:
        smooth:   smoothing constant to avoid division by zero
        ignore_index: label value to ignore (e.g., 255 for unknown pixels)
    """

    def __init__(self, smooth=1.0, ignore_index=255):
        super().__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, logits, targets):
        """
        Args:
            logits:  (B, C, H, W) raw model output
            targets: (B, H, W) integer class labels
        Returns:
            scalar dice loss
        """
        num_classes = logits.size(1)

        # Create valid mask (exclude ignore_index pixels)
        valid_mask = (targets != self.ignore_index)  # (B, H, W)

        # Replace ignored labels with 0 so one_hot doesn't blow up
        targets_clamped = targets.clone()
        targets_clamped[~valid_mask] = 0

        # One-hot encode targets: (B, H, W) -> (B, C, H, W)
        targets_one_hot = F.one_hot(targets_clamped, num_classes)  # (B, H, W, C)
        targets_one_hot = targets_one_hot.permute(0, 3, 1, 2).float()  # (B, C, H, W)

        # Softmax probabilities
        probs = F.softmax(logits, dim=1)  # (B, C, H, W)

        # Zero out ignored pixels
        valid_mask_expanded = valid_mask.unsqueeze(1).float()  # (B, 1, H, W)
        probs = probs * valid_mask_expanded
        targets_one_hot = targets_one_hot * valid_mask_expanded

        # Compute per-class Dice coefficient
        dims = (0, 2, 3)  # batch, height, width dimensions
        intersection = (probs * targets_one_hot).sum(dim=dims)    # (C,)
        union = probs.sum(dim=dims) + targets_one_hot.sum(dim=dims)  # (C,)

        dice_per_class = (2.0 * intersection + self.smooth) / (union + self.smooth)

        # Only average over classes that actually appear in the batch
        # (classes with zero union contribute dice=1 due to smoothing, skip them)
        active_classes = (union > self.smooth * 0.5).float()
        n_active = active_classes.sum().clamp(min=1.0)
        dice_mean = (dice_per_class * active_classes).sum() / n_active

        return 1.0 - dice_mean


class CombinedLoss(nn.Module):
    """
    Combined Loss = alpha * CE + beta * Dice

    Args:
        alpha: weight for Cross-Entropy Loss
        beta:  weight for Dice Loss
        ignore_index: label value to ignore
        class_weights: optional per-class weights for CE
    """

    def __init__(self, alpha=1.0, beta=1.0, ignore_index=255, class_weights=None):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.ce_loss = nn.CrossEntropyLoss(weight=class_weights, ignore_index=ignore_index)
        self.dice_loss = DiceLoss(ignore_index=ignore_index)

    def forward(self, logits, targets):
        ce = self.ce_loss(logits, targets)
        dice = self.dice_loss(logits, targets)
        return self.alpha * ce + self.beta * dice


def get_loss_function(loss_config="ce", ignore_index=255, class_weights=None):
    """
    Args:
        loss_config: one of 'ce', 'dice', 'ce_dice'
        ignore_index: label value to ignore
        class_weights: optional per-class weights for CE
    Returns:
        loss module
    """
    if loss_config == "ce":
        return nn.CrossEntropyLoss(weight=class_weights, ignore_index=ignore_index)
    elif loss_config == "dice":
        return DiceLoss(ignore_index=ignore_index)
    elif loss_config == "ce_dice":
        return CombinedLoss(alpha=0.5, beta=1.0, ignore_index=ignore_index, class_weights=class_weights)
    else:
        raise ValueError(f"Unknown loss_config: {loss_config}")


if __name__ == "__main__":
    # Quick sanity check
    B, C, H, W = 4, 8, 64, 64
    logits = torch.randn(B, C, H, W)
    targets = torch.randint(0, C, (B, H, W))
    # Add some ignore pixels
    targets[:, 0, 0] = 255

    for name in ["ce", "dice", "ce_dice"]:
        loss_fn = get_loss_function(name)
        loss = loss_fn(logits, targets)
        print(f"{name:8s} loss = {loss.item():.4f}")
