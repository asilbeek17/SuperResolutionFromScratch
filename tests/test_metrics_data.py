import numpy as np
import pytest

from sr.data.degradation import bicubic_down, realistic_degradation
from sr.metrics import calc_psnr, calc_ssim, evaluate_pair, rgb_to_y


def _imgs():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    b = np.clip(a.astype(int) + rng.integers(-12, 13, a.shape), 0, 255).astype(np.uint8)
    return a, b


def test_psnr_identity_and_value():
    a, b = _imgs()
    assert calc_psnr(a, a) == float("inf")
    mse = np.mean((a.astype(float) - b.astype(float)) ** 2)
    assert abs(calc_psnr(a, b) - 20 * np.log10(255 / np.sqrt(mse))) < 1e-9


def test_ssim_matches_skimage():
    skimage = pytest.importorskip("skimage.metrics")
    a, b = _imgs()
    ya, yb = rgb_to_y(a), rgb_to_y(b)
    ref = skimage.structural_similarity(ya, yb, data_range=255, gaussian_weights=True,
                                        sigma=1.5, use_sample_covariance=False)
    assert abs(calc_ssim(ya, yb) - ref) < 5e-3
    assert abs(calc_ssim(a, a) - 1.0) < 1e-9


def test_y_channel_range():
    white, black = np.full((8, 8, 3), 255, np.uint8), np.zeros((8, 8, 3), np.uint8)
    assert abs(rgb_to_y(white).mean() - 235) < 1e-6
    assert abs(rgb_to_y(black).mean() - 16) < 1e-6


def test_degradation_shapes():
    hr = np.random.default_rng(1).integers(0, 256, (96, 96, 3), dtype=np.uint8)
    assert bicubic_down(hr, 4).shape == (24, 24, 3)
    for _ in range(30):
        lr = realistic_degradation(hr, 4)
        assert lr.shape == (24, 24, 3) and lr.dtype == np.uint8


def test_evaluate_pair_shave():
    a, b = _imgs()
    p, s = evaluate_pair(a, b, shave=4)
    assert np.isfinite(p) and 0 < s < 1
