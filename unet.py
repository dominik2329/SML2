"""Deeper U-Net for the ETH-mugs project.

A 4-down-stage U-Net with configurable base channel width. Built from scratch
(no pretrained weights, no pretrained submodules). Uses bilinear upsampling so
the parameter count stays modest and inference is fast on MPS / CPU.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """(Conv → BN → ReLU) × 2."""

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if mid_channels is None:
            mid_channels = out_channels
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    """Maxpool then DoubleConv."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x):
        return self.block(x)


class Up(nn.Module):
    """Bilinear upsample, concat skip, then DoubleConv."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        # in_channels here = channels of the up-path tensor BEFORE concatenation.
        # After concatenating with the skip (same channels as `out_channels` slot),
        # the conv input is in_channels + skip_channels. We follow the standard
        # convention: caller passes ``in_channels`` = sum of (upsampled + skip).
        self.conv = DoubleConv(in_channels, out_channels, mid_channels=in_channels // 2)

    def forward(self, x_up, x_skip):
        x_up = self.up(x_up)
        # Pad in case sizes drift (they shouldn't if input is divisible by 16).
        dy = x_skip.size(-2) - x_up.size(-2)
        dx = x_skip.size(-1) - x_up.size(-1)
        if dy != 0 or dx != 0:
            x_up = F.pad(x_up, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        x = torch.cat([x_skip, x_up], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """4-stage U-Net with configurable base width.

    Channel progression: C → 2C → 4C → 8C → 8C (bottleneck), mirrored on the way up.
    With C=64 this is the standard textbook width; with C=32 it's a lighter
    config used for the second comparison run.
    """

    def __init__(self, in_channels=3, n_classes=1, base_channels=64, dropout=0.2):
        super().__init__()
        c = base_channels

        self.inc = DoubleConv(in_channels, c)
        self.down1 = Down(c, 2 * c)
        self.down2 = Down(2 * c, 4 * c)
        self.down3 = Down(4 * c, 8 * c)
        # Bottleneck keeps 8C with bilinear upsampling (factor=2 trick).
        self.down4 = Down(8 * c, 8 * c)

        self.dropout = nn.Dropout2d(p=dropout) if dropout > 0 else nn.Identity()

        # in_channels for each Up = up-path channels + skip channels.
        # Path going up: 8C -(up1)-> 4C -(up2)-> 2C -(up3)-> C -(up4)-> C
        self.up1 = Up(8 * c + 8 * c, 4 * c)
        self.up2 = Up(4 * c + 4 * c, 2 * c)
        self.up3 = Up(2 * c + 2 * c, c)
        self.up4 = Up(c + c, c)

        self.outc = nn.Conv2d(c, n_classes, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x5 = self.dropout(x5)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)
