"""Side-by-side zoom comparison figure (like the one in the project description).

  python compare.py --image data/benchmark/Set14/baboon.png --scale 4 --box auto \
      --models SRCNN=exp/srcnn_x4/checkpoints/best.pth EDSR=exp/edsr_x4/checkpoints/best.pth \
               ESRGAN=exp/esrgan_x4/checkpoints/latest.pth --out figures/baboon.png
  --box x y w h   -> crop in HR pixel coordinates;  --box auto -> most detailed region
"""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch

from sr.data import bicubic_down, bicubic_up, load_rgb
from sr.metrics import evaluate_pair
from sr.utils import (get_amp_dtype, load_model_from_ckpt, super_resolve, tensor_to_uint8, uint8_to_tensor)


def auto_box(img, size):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    energy = np.abs(cv2.Laplacian(g, cv2.CV_32F))
    m = cv2.boxFilter(energy, -1, (size, size), normalize=True)
    h, w = g.shape
    m[: size // 2] = 0; m[h - size // 2:] = 0; m[:, : size // 2] = 0; m[:, w - size // 2:] = 0
    cy, cx = np.unravel_index(np.argmax(m), m.shape)
    return max(cx - size // 2, 0), max(cy - size // 2, 0), size, size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="HR ground-truth image")
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--box", nargs="+", default=["auto"])
    ap.add_argument("--box_size", type=int, default=64, help="HR crop size for --box auto")
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--out", default="figures/comparison.png")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = get_amp_dtype("auto", device)
    s = args.scale

    hr = load_rgb(args.image)
    hr = hr[: hr.shape[0] - hr.shape[0] % s, : hr.shape[1] - hr.shape[1] % s]
    lr = bicubic_down(hr, s)
    outs = {"Bicubic": bicubic_up(lr, (hr.shape[1], hr.shape[0]))}
    for item in args.models:
        name, path = item.split("=", 1)
        model = load_model_from_ckpt(path, device)
        sr = super_resolve(model, uint8_to_tensor(lr).to(device), s, args.tile, 24, False, amp)
        outs[name] = tensor_to_uint8(sr)
        del model
    outs["HR"] = hr

    if args.box == ["auto"]:
        x, y, w, h = auto_box(hr, args.box_size)
    else:
        x, y, w, h = map(int, args.box)

    names = list(outs)
    ncol = (len(names) + 1) // 2
    fig = plt.figure(figsize=(3 + 2.4 * ncol, 5.2))
    gs = fig.add_gridspec(2, ncol + 1, width_ratios=[2.2] + [1] * ncol, wspace=0.05, hspace=0.35)
    ax = fig.add_subplot(gs[:, 0])
    ax.imshow(hr)
    ax.add_patch(patches.Rectangle((x, y), w, h, fill=False, ec="yellow", lw=2))
    ax.set_title(Path(args.image).stem, fontsize=11)
    ax.axis("off")
    for i, n in enumerate(names):
        a = fig.add_subplot(gs[i % 2, 1 + i // 2])
        a.imshow(outs[n][y:y + h, x:x + w], interpolation="nearest")
        if n == "HR":
            cap = "HR\n(PSNR / SSIM)"
        else:
            p, ss = evaluate_pair(outs[n], hr, shave=s)
            cap = f"{n}\n({p:.2f} / {ss:.4f})"
        a.set_title(cap, fontsize=9)
        a.axis("off")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, bbox_inches="tight")
    print(f"Saved {args.out}  (box x={x} y={y} w={w} h={h})")


if __name__ == "__main__":
    main()
