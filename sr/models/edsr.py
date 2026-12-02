"""EDSR (Lim et al., 2017): residual blocks without BatchNorm, residual scaling, sub-pixel upsampling."""
import math
import torch
import torch.nn as nn


class ResBlock(nn.Module):
    def __init__(self, nf, res_scale=1.0):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(nf, nf, 3, 1, 1), nn.ReLU(inplace=True), nn.Conv2d(nf, nf, 3, 1, 1)
        )
        self.res_scale = res_scale

    def forward(self, x):
        return x + self.body(x) * self.res_scale


class Upsampler(nn.Sequential):
    def __init__(self, scale, nf):
        layers = []
        if scale & (scale - 1) == 0:  # power of two
            for _ in range(int(math.log2(scale))):
                layers += [nn.Conv2d(nf, 4 * nf, 3, 1, 1), nn.PixelShuffle(2)]
        elif scale == 3:
            layers += [nn.Conv2d(nf, 9 * nf, 3, 1, 1), nn.PixelShuffle(3)]
        else:
            raise ValueError(f"Unsupported scale {scale}")
        super().__init__(*layers)


class EDSR(nn.Module):
    def __init__(self, scale=4, n_resblocks=32, n_feats=256, res_scale=0.1, in_ch=3,
                 rgb_mean=(0.4488, 0.4371, 0.4040)):
        super().__init__()
        self.scale = scale
        self.register_buffer("mean", torch.tensor(rgb_mean).view(1, 3, 1, 1))
        self.head = nn.Conv2d(in_ch, n_feats, 3, 1, 1)
        body = [ResBlock(n_feats, res_scale) for _ in range(n_resblocks)]
        body.append(nn.Conv2d(n_feats, n_feats, 3, 1, 1))
        self.body = nn.Sequential(*body)
        self.tail = nn.Sequential(Upsampler(scale, n_feats), nn.Conv2d(n_feats, in_ch, 3, 1, 1))

    def forward(self, x):
        x = x - self.mean
        x = self.head(x)
        x = x + self.body(x)
        return self.tail(x) + self.mean
