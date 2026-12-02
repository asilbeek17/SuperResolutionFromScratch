"""Needs PyTorch. Run:  pytest -q tests/test_torch_pipeline.py
Uses tiny models + synthetic images, so it takes a minute on CPU. No downloads required."""
import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")

from sr.models import build_model, count_params
from sr.utils import load_model_from_ckpt, self_ensemble, super_resolve, tile_forward

TINY = {
    "srcnn": {"name": "srcnn", "scale": 4},
    "edsr": {"name": "edsr", "scale": 4, "n_resblocks": 2, "n_feats": 8, "res_scale": 1.0},
    "rrdb": {"name": "rrdbnet", "scale": 4, "nf": 8, "nb": 1, "gc": 4},
}


@pytest.mark.parametrize("key", list(TINY))
def test_forward_shape(key):
    m = build_model(TINY[key]).eval()
    out = m(torch.rand(1, 3, 20, 24))
    assert out.shape == (1, 3, 80, 96)


@pytest.mark.parametrize("scale", [2, 3, 4])
def test_edsr_scales(scale):
    m = build_model({"name": "edsr", "scale": scale, "n_resblocks": 1, "n_feats": 8})
    assert m(torch.rand(1, 3, 10, 10)).shape == (1, 3, 10 * scale, 10 * scale)


def test_discriminator_sizes():
    d = build_model({"name": "vgg_d", "nf": 8})
    for s in (128, 160, 192):
        assert d(torch.rand(2, 3, s, s)).shape == (2, 1)


@pytest.mark.parametrize("key", ["edsr", "rrdb", "srcnn"])
def test_tiled_matches_full(key):
    torch.manual_seed(0)
    m = build_model(TINY[key]).eval()
    x = torch.rand(1, 3, 50, 61)
    full = super_resolve(m, x, 4, tile=0)
    tiled = super_resolve(m, x, 4, tile=16, overlap=24)
    assert (full - tiled).abs().max() < 1e-4


def test_self_ensemble_equivariant_model():
    # an identity-like function must be unchanged by the x8 ensemble
    x = torch.rand(1, 3, 9, 7)
    assert torch.allclose(self_ensemble(lambda t: t, x), x)


def _make_images(folder, n=3, size=160):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for i in range(n):
        Image.fromarray(rng.integers(0, 256, (size, size, 3), dtype=np.uint8)).save(folder / f"{i}.png")


@pytest.mark.parametrize("mode", ["psnr", "gan", "perceptual"])
def test_trainer_end_to_end(tmp_path, mode):
    from sr.trainer import Trainer
    _make_images(tmp_path / "train")
    _make_images(tmp_path / "val", n=2)
    cfg = {
        "experiment": {"name": mode, "out_dir": str(tmp_path / "exp"), "seed": 0},
        "model": TINY["rrdb"] if mode != "psnr" else TINY["edsr"],
        "discriminator": {"name": "vgg_d", "nf": 8},
        "data": {"train_dir": str(tmp_path / "train"), "val_dir": str(tmp_path / "val"),
                 "repeat": 2, "num_workers": 0, "val_crop": 64, "val_limit": 2},
        "train": {"mode": "psnr" if mode == "psnr" else "gan", "batch_size": 2, "lr_patch": 32,
                  "iterations": 4, "lr": 1e-4, "lr_d": 1e-4, "schedule": "cosine", "warmup": 1,
                  "grad_clip": 1.0, "amp": "none", "val_freq": 4, "save_freq": 4, "log_freq": 2},
        "loss": {"pixel_weight": 1.0, "perceptual_weight": 0.0 if mode == "psnr" else 1.0,
                 "gan_weight": 0.005 if mode == "gan" else 0.0, "vgg_pretrained": False},
    }
    tr = Trainer(cfg)
    tr.run()
    ck = tmp_path / "exp" / mode / "checkpoints" / "latest.pth"
    assert ck.exists()
    model = load_model_from_ckpt(str(ck), torch.device("cpu"))
    assert model(torch.rand(1, 3, 16, 16)).shape == (1, 3, 64, 64)
    # resume works
    cfg["train"]["iterations"] = 6
    Trainer(cfg, resume=str(ck)).run()
