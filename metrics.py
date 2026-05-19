"""
Evaluation metrics for semantic segmentation:
  - mIoU (mean Intersection over Union)
  - Pixel Accuracy
  - mAP (mean Average Precision, macro-averaged per-class AP)
"""

import torch
import torch.nn.functional as F


def compute_miou(conf_matrix, num_classes):
    """
    Compute mean IoU from a confusion matrix.

    Args:
        conf_matrix: (C, C) tensor where conf_matrix[i,j] = count of
                     pixels with true class i predicted as class j
        num_classes: number of valid classes
    Returns:
        mIoU: float
    """
    iou_per_class = []
    for c in range(num_classes):
        tp = conf_matrix[c, c].item()
        fp = conf_matrix[:, c].sum().item() - tp
        fn = conf_matrix[c, :].sum().item() - tp
        union = tp + fp + fn
        if union == 0:
            continue  # class not present, skip
        iou = tp / union
        iou_per_class.append(iou)

    if len(iou_per_class) == 0:
        return 0.0
    return sum(iou_per_class) / len(iou_per_class)


def compute_pixel_accuracy(conf_matrix):
    """
    Compute pixel accuracy from a confusion matrix.

    pixel_acc = sum(diagonal) / sum(all)
    """
    total = conf_matrix.sum().item()
    correct = conf_matrix.diagonal().sum().item()
    if total == 0:
        return 0.0
    return correct / total


def compute_map(logits, labels, num_classes, ignore_index=255):
    """
    Compute mean Average Precision (mAP) for semantic segmentation.

    Treats each class as a binary classification problem, computes AP
    for each class using softmax probabilities as confidence scores,
    then averages across classes.

    Args:
        logits:  (B, C, H, W) raw model output on GPU/CPU
        labels:  (B, H, W) integer class labels (same device)
        num_classes: number of classes
        ignore_index: label value to ignore
    Returns:
        mAP: float
    """
    probs = F.softmax(logits, dim=1)  # (B, C, H, W)
    valid_mask = (labels != ignore_index)  # (B, H, W)

    ap_per_class = []
    for c in range(num_classes):
        pred_scores = probs[:, c]  # (B, H, W)
        gt_binary = (labels == c).float()  # (B, H, W)

        # Only consider valid pixels
        pred_valid = pred_scores[valid_mask]
        gt_valid = gt_binary[valid_mask]

        if gt_valid.sum() == 0:
            continue  # class not present

        # Sort by predicted score descending
        sorted_indices = torch.argsort(pred_valid, descending=True)
        sorted_gt = gt_valid[sorted_indices]

        # Compute precision/recall curve
        tp_cumsum = torch.cumsum(sorted_gt, dim=0)
        fp_cumsum = torch.cumsum(1.0 - sorted_gt, dim=0)

        total_positives = gt_valid.sum().item()
        recall = tp_cumsum / total_positives
        precision = tp_cumsum / (tp_cumsum + fp_cumsum)

        # Compute AP using 11-point interpolation
        ap = 0.0
        for t in torch.arange(0, 1.1, 0.1).tolist():
            mask = recall >= t
            if mask.any():
                ap += precision[mask].max().item()
        ap /= 11.0
        ap_per_class.append(ap)

    if len(ap_per_class) == 0:
        return 0.0
    return sum(ap_per_class) / len(ap_per_class)
