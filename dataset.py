"""
Stanford Background Dataset loader for semantic segmentation.
Classes: 0=sky, 1=tree, 2=road, 3=grass, 4=water, 5=building, 6=mountain, 7=foreground object
Negative values = unknown/ignore (mapped to 255 as ignore index).
"""

import os
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as TF
import torch


class StanfordBackgroundDataset(Dataset):
    NUM_CLASSES = 8

    CLASS_NAMES = [
        "sky", "tree", "road", "grass",
        "water", "building", "mountain", "foreground object"
    ]

    def __init__(self, image_dir, label_dir, split="train", split_ratio=0.8,
                 crop_size=256, seed=42):
        """
        Args:
            image_dir: path to iccv09Data/images/
            label_dir: path to iccv09Data/labels/
            split: 'train' or 'val'
            split_ratio: fraction used for training
            crop_size: resize / crop size
            seed: random seed for reproducible splits
        """
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.crop_size = crop_size
        self.split = split

        # Discover all valid image-label pairs
        all_ids = []
        for fname in sorted(os.listdir(image_dir)):
            if not fname.endswith(".jpg"):
                continue
            img_id = fname.replace(".jpg", "")
            region_path = os.path.join(label_dir, f"{img_id}.regions.txt")
            if os.path.exists(region_path):
                all_ids.append(img_id)

        # Deterministic train/val split
        rng = np.random.RandomState(seed)
        rng.shuffle(all_ids)
        split_idx = int(len(all_ids) * split_ratio)
        if split == "train":
            self.ids = all_ids[:split_idx]
        else:
            self.ids = all_ids[split_idx:]

        print(f"[{split}] {len(self.ids)} images loaded.")

    def __len__(self):
        return len(self.ids)

    def _read_region_label(self, path):
        """Read .regions.txt and convert to numpy array.
        Negative values (unknown) are mapped to 255 (ignore index).
        """
        with open(path, "r") as f:
            lines = f.read().strip().split("\n")
        rows = []
        for line in lines:
            row = [int(x) for x in line.strip().split()]
            rows.append(row)
        label = np.array(rows, dtype=np.int64)
        # Map negative (unknown) to ignore index 255
        label[label < 0] = 255
        # Any class index >= NUM_CLASSES also becomes ignore
        label[label >= self.NUM_CLASSES] = 255
        return label

    def __getitem__(self, idx):
        img_id = self.ids[idx]

        # Load image
        img_path = os.path.join(self.image_dir, f"{img_id}.jpg")
        image = Image.open(img_path).convert("RGB")

        # Load label
        label_path = os.path.join(self.label_dir, f"{img_id}.regions.txt")
        label = self._read_region_label(label_path)
        label = Image.fromarray(label, mode="L")

        # --- Synchronized transforms ---
        if self.split == "train":
            # Random resize (0.5 ~ 1.5), but ensure >= crop_size
            scale = 0.5 + torch.rand(1).item() * 1.0
            new_h = max(int(image.height * scale), self.crop_size)
            new_w = max(int(image.width * scale), self.crop_size)
            image = TF.resize(image, (new_h, new_w))
            label = TF.resize(label, (new_h, new_w), interpolation=T.InterpolationMode.NEAREST)

            # Random crop
            i, j, h, w = T.RandomCrop.get_params(
                image, output_size=(self.crop_size, self.crop_size)
            )
            image = TF.crop(image, i, j, h, w)
            label = TF.crop(label, i, j, h, w)

            # Random horizontal flip
            if torch.rand(1) < 0.5:
                image = TF.hflip(image)
                label = TF.hflip(label)
        else:
            # Val: resize to crop_size
            image = TF.resize(image, (self.crop_size, self.crop_size))
            label = TF.resize(label, (self.crop_size, self.crop_size),
                              interpolation=T.InterpolationMode.NEAREST)

        image = TF.to_tensor(image)
        # Normalize with ImageNet stats for stable training from scratch
        image = TF.normalize(image, mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])

        label = torch.from_numpy(np.array(label, dtype=np.int64))
        return image, label


def get_dataloaders(data_root, batch_size=8, crop_size=256, num_workers=4):
    image_dir = os.path.join(data_root, "images")
    label_dir = os.path.join(data_root, "labels")

    train_dataset = StanfordBackgroundDataset(
        image_dir, label_dir, split="train", crop_size=crop_size
    )
    val_dataset = StanfordBackgroundDataset(
        image_dir, label_dir, split="val", crop_size=crop_size
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    return train_loader, val_loader
