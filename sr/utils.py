import copy
import logging
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from .models import build_model


# ----------------------------------------------------------------------------- config / misc
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(path, overrides=None):
    """YAML config; overrides like ['train.batch_size=8', 'data.num_workers=4']."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for ov in overrides or []:
        key, val = ov.split("=", 1)
        d = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = yaml.safe_load(val)
    return cfg


def get_logger(name, log_file=None):
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_file:
        fh = logging.FileHandler(log_file)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def get_amp_dtype(name, device):
    """'auto' -> bf16 if supported else fp16; 'none' disables. CPU: always disabled."""
    if device.type != "cuda" or name in (None, "none", False):
        return None
    if name in ("bf16", "bfloat16"):
        return torch.bfloat16
    if name in ("fp16", "float16"):
        return torch.float16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


# ----------------------------------------------------------------------------- EMA
class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model, step=None):
        d = self.decay if step is None else min(self.decay, (1 + step) / (10 + step))
        for e, m in zip(self.shadow.parameters(), model.parameters()):
            e.mul_(d).add_(m.detach(), alpha=1 - d)
        for eb, mb in zip(self.shadow.buffers(), model.buffers()):
            eb.copy_(mb)


# ----------------------------------------------------------------------------- checkpoints
def save_checkpoint(state, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # very old torch
        return torch.load(path, map_location="cpu")


def load_model_from_ckpt(path, device, use_ema=True):
    """Rebuild a generator from a training checkpoint (the config is stored inside)."""
    ck = torch_load(path)
    model = build_model(ck["config"]["model"])
    sd = ck["G_ema"] if (use_ema and ck.get("G_ema") is not None) else ck["G"]
    model.load_state_dict(sd)
    return model.to(device).eval()


# ----------------------------------------------------------------------------- inference helpers
def tensor_to_uint8(t):
    return t.squeeze(0).clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()


def uint8_to_tensor(img):
    return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div(255.0).unsqueeze(0)


def tile_forward(fn, x, scale, tile=0, overlap=24):
    """Run `fn` on overlapping tiles; the context margin is discarded so seams are (nearly) invisible.
    Exact when `overlap` >= receptive-field radius of the network."""
    _, _, h, w = x.shape
    if tile <= 0 or (h <= tile and w <= tile):
        return fn(x)
    out = None
    for y0 in range(0, h, tile):
        for x0 in range(0, w, tile):
            y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
            ya, yb = max(y0 - overlap, 0), min(y1 + overlap, h)
            xa, xb = max(x0 - overlap, 0), min(x1 + overlap, w)
            sr = fn(x[..., ya:yb, xa:xb])
            if out is None:
                out = x.new_zeros(x.shape[0], sr.shape[1], h * scale, w * scale)
            out[..., y0 * scale:y1 * scale, x0 * scale:x1 * scale] = sr[
                ..., (y0 - ya) * scale:(y1 - ya) * scale, (x0 - xa) * scale:(x1 - xa) * scale
            ]
    return out


def self_ensemble(fn, x):
    """x8 geometric self-ensemble (flips + transpose), averaged in the output space (EDSR+)."""
    outs = []
    for k in range(8):
        t = x
        if k & 1:
            t = t.flip(-1)
        if k & 2:
            t = t.flip(-2)
        if k & 4:
            t = t.transpose(-1, -2)
        y = fn(t)
        if k & 4:
            y = y.transpose(-1, -2)
        if k & 2:
            y = y.flip(-2)
        if k & 1:
            y = y.flip(-1)
        outs.append(y)
    return torch.stack(outs).mean(0)


@torch.no_grad()
def super_resolve(model, lr, scale, tile=0, overlap=24, ensemble=False, amp_dtype=None):
    """lr: 1x3xHxW float in [0,1] on the model's device -> 1x3x(sH)x(sW) float in [0,1]."""
    device = lr.device

    def fwd(x):
        with torch.autocast(device_type=device.type, dtype=amp_dtype or torch.float16,
                            enabled=amp_dtype is not None):
            return model(x).float()

    run = (lambda x: self_ensemble(fwd, x)) if ensemble else fwd
    return tile_forward(run, lr, scale, tile, overlap).clamp(0, 1)
