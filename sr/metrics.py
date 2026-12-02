"""PSNR / SSIM following the standard SR protocol: Y channel (BT.601), `scale` pixels shaved from borders."""
import cv2
import numpy as np


def rgb_to_y(img):
    img = img.astype(np.float64)
    return (65.481 * img[..., 0] + 128.553 * img[..., 1] + 24.966 * img[..., 2]) / 255.0 + 16.0


def calc_psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(20 * np.log10(255.0 / np.sqrt(mse)))


def _ssim_2d(a, b):
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    k = cv2.getGaussianKernel(11, 1.5)
    win = k @ k.T
    a, b = a.astype(np.float64), b.astype(np.float64)
    f = lambda x: cv2.filter2D(x, -1, win)[5:-5, 5:-5]
    mu1, mu2 = f(a), f(b)
    mu1_sq, mu2_sq, mu12 = mu1 ** 2, mu2 ** 2, mu1 * mu2
    s1, s2, s12 = f(a * a) - mu1_sq, f(b * b) - mu2_sq, f(a * b) - mu12
    ssim_map = ((2 * mu12 + c1) * (2 * s12 + c2)) / ((mu1_sq + mu2_sq + c1) * (s1 + s2 + c2))
    return float(ssim_map.mean())


def calc_ssim(a, b):
    if a.ndim == 2:
        return _ssim_2d(a, b)
    return float(np.mean([_ssim_2d(a[..., c], b[..., c]) for c in range(a.shape[2])]))


def evaluate_pair(sr, hr, shave=0, y_only=True):
    """sr, hr: uint8 HxWx3 RGB. Returns (psnr, ssim)."""
    if shave > 0:
        sr, hr = sr[shave:-shave, shave:-shave], hr[shave:-shave, shave:-shave]
    if y_only:
        sr, hr = rgb_to_y(sr), rgb_to_y(hr)
    return calc_psnr(sr, hr), calc_ssim(sr, hr)
