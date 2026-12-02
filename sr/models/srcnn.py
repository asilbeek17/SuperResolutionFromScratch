"""SRCNN (Dong et al., 2014): 3 conv layers (9-5-5) applied to a bicubic-upsampled input."""
import torch.nn as nn
import torch.nn.functional as F


class SRCNN(nn.Module):
    def __init__(self, scale=4, in_ch=3, n1=64, n2=32, f1=9, f2=5, f3=5, residual=False):
        super().__init__()
        self.scale = scale
        self.residual = residual  # False = faithful to the paper; True = VDSR-style global skip
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, n1, f1, padding=f1 // 2), nn.ReLU(inplace=True),
            nn.Conv2d(n1, n2, f2, padding=f2 // 2), nn.ReLU(inplace=True),
            nn.Conv2d(n2, in_ch, f3, padding=f3 // 2),
        )

    def forward(self, x):
        up = F.interpolate(x, scale_factor=self.scale, mode="bicubic", align_corners=False).clamp(0, 1)
        out = self.body(up)
        return up + out if self.residual else out
