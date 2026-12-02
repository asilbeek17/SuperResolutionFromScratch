import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class VGGPerceptualLoss(nn.Module):
    """L1 distance between VGG19 conv5_4 features *before* the activation (as in ESRGAN).
    Note: the VGG network is only a fixed feature extractor for the loss; the SR models themselves
    are always trained from scratch."""

    def __init__(self, pretrained=True, layer_idx=34):
        super().__init__()
        try:
            weights = torchvision.models.VGG19_Weights.IMAGENET1K_V1 if pretrained else None
            vgg = torchvision.models.vgg19(weights=weights)
        except AttributeError:  # old torchvision
            vgg = torchvision.models.vgg19(pretrained=pretrained)
        self.features = vgg.features[: layer_idx + 1].eval()
        for p in self.features.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def train(self, mode=True):  # keep the extractor in eval mode always
        return super().train(False)

    def forward(self, sr, hr):
        f_sr = self.features((sr - self.mean) / self.std)
        with torch.no_grad():
            f_hr = self.features((hr - self.mean) / self.std)
        return F.l1_loss(f_sr, f_hr.detach())


def ragan_d_loss(real_logits, fake_logits):
    """Relativistic average GAN loss, discriminator side."""
    l_real = F.binary_cross_entropy_with_logits(real_logits - fake_logits.mean(), torch.ones_like(real_logits))
    l_fake = F.binary_cross_entropy_with_logits(fake_logits - real_logits.mean(), torch.zeros_like(fake_logits))
    return 0.5 * (l_real + l_fake)


def ragan_g_loss(real_logits, fake_logits):
    """Relativistic average GAN loss, generator side (labels swapped)."""
    l_real = F.binary_cross_entropy_with_logits(real_logits - fake_logits.mean(), torch.zeros_like(real_logits))
    l_fake = F.binary_cross_entropy_with_logits(fake_logits - real_logits.mean(), torch.ones_like(fake_logits))
    return 0.5 * (l_real + l_fake)
