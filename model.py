"""
U-Net implementation from scratch (no pretrained weights).
Reference: Ronneberger et al., "U-Net: Convolutional Networks for Biomedical
Image Segmentation", MICCAI 2015.

Architecture:
  Encoder (downsampling): 4 blocks, each = DoubleConv + MaxPool2d
  Bottleneck: DoubleConv
  Decoder (upsampling): 4 blocks, each = ConvTranspose2d + cat(skip) + DoubleConv
  Head: 1x1 Conv -> num_classes

All weights are randomly initialized (kaiming normal).
"""

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """Two 3x3 convolutions, each followed by BatchNorm and ReLU."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    """MaxPool2d -> DoubleConv (encoder block)."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x):
        x = self.pool(x)
        x = self.conv(x)
        return x


class Up(nn.Module):
    """ConvTranspose2d (upsample) -> cat with skip connection -> DoubleConv."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x1, x2):
        """x1: from previous decoder layer, x2: skip connection from encoder."""
        x1 = self.up(x1)
        # Handle size mismatch due to rounding
        diff_h = x2.size()[2] - x1.size()[2]
        diff_w = x2.size()[3] - x1.size()[3]
        x1 = nn.functional.pad(x1, [diff_w // 2, diff_w - diff_w // 2,
                                     diff_h // 2, diff_h - diff_h // 2])
        # Skip connection: concatenate along channel dimension
        x = torch.cat([x2, x1], dim=1)
        x = self.conv(x)
        return x


class UNet(nn.Module):
    """
    U-Net for semantic segmentation.

    Encoder channels:  64 -> 128 -> 256 -> 512
    Bottleneck:        1024
    Decoder channels:  512 -> 256 -> 128 -> 64
    """

    def __init__(self, in_channels=3, num_classes=8, base_channels=64):
        super().__init__()
        c = base_channels

        # Encoder
        self.inc = DoubleConv(in_channels, c)        # -> c
        self.down1 = Down(c, c * 2)                   # -> 2c
        self.down2 = Down(c * 2, c * 4)               # -> 4c
        self.down3 = Down(c * 4, c * 8)               # -> 8c

        # Bottleneck
        self.down4 = Down(c * 8, c * 16)              # -> 16c

        # Decoder with skip connections
        self.up1 = Up(c * 16, c * 8)                  # skip from down3
        self.up2 = Up(c * 8, c * 4)                   # skip from down2
        self.up3 = Up(c * 4, c * 2)                   # skip from down1
        self.up4 = Up(c * 2, c)                       # skip from inc

        # Segmentation head
        self.outc = nn.Conv2d(c, num_classes, kernel_size=1)

        # Kaiming initialization (for training from scratch)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        # Encoder
        e1 = self.inc(x)          # (B, 64, H, W)
        e2 = self.down1(e1)       # (B, 128, H/2, W/2)
        e3 = self.down2(e2)       # (B, 256, H/4, W/4)
        e4 = self.down3(e3)       # (B, 512, H/8, W/8)
        e5 = self.down4(e4)       # (B, 1024, H/16, W/16)

        # Decoder with skip connections
        d1 = self.up1(e5, e4)     # (B, 512, H/8, W/8)
        d2 = self.up2(d1, e3)     # (B, 256, H/4, W/4)
        d3 = self.up3(d2, e2)     # (B, 128, H/2, W/2)
        d4 = self.up4(d3, e1)     # (B, 64, H, W)

        # Output logits
        out = self.outc(d4)       # (B, num_classes, H, W)
        return out


if __name__ == "__main__":
    model = UNet(in_channels=3, num_classes=8)
    x = torch.randn(2, 3, 256, 256)
    y = model(x)
    print(f"Input:  {x.shape}")
    print(f"Output: {y.shape}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
