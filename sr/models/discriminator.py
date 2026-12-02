"""VGG-style discriminator (ESRGAN). Works for any HR patch size that is a multiple of 32 (>=128)."""
import torch.nn as nn


class VGGDiscriminator(nn.Module):
    def __init__(self, in_ch=3, nf=64):
        super().__init__()
        spec = [  # (out_mult, kernel, stride)
            (1, 3, 1), (1, 4, 2),
            (2, 3, 1), (2, 4, 2),
            (4, 3, 1), (4, 4, 2),
            (8, 3, 1), (8, 4, 2),
            (8, 3, 1), (8, 4, 2),
        ]
        layers, c = [], in_ch
        for i, (m, k, s) in enumerate(spec):
            layers.append(nn.Conv2d(c, nf * m, k, s, 1, bias=(i == 0)))
            if i > 0:
                layers.append(nn.BatchNorm2d(nf * m))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            c = nf * m
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(4)
        self.classifier = nn.Sequential(
            nn.Linear(c * 16, 100), nn.LeakyReLU(0.2, inplace=True), nn.Linear(100, 1)
        )

    def forward(self, x):
        x = self.pool(self.features(x))
        return self.classifier(x.flatten(1))
