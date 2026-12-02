"""Upscale images with a trained model.
  python upscale.py --ckpt experiments/esrgan_x4/checkpoints/latest.pth --input photo.jpg --output results/
  python upscale.py --ckpt ... --input folder/ --tile 256 --self_ensemble
"""
import argparse
from pathlib import Path

import torch
from PIL import Image

from sr.data import list_images, load_rgb
from sr.utils import get_amp_dtype, load_model_from_ckpt, super_resolve, tensor_to_uint8, uint8_to_tensor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default="results")
    ap.add_argument("--tile", type=int, default=256, help="LR tile size; lower it if you run out of memory (0 = off)")
    ap.add_argument("--overlap", type=int, default=24)
    ap.add_argument("--self_ensemble", action="store_true")
    ap.add_argument("--no_ema", action="store_true")
    ap.add_argument("--fp32", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model_from_ckpt(args.ckpt, device, use_ema=not args.no_ema)
    scale = model.scale
    amp = None if args.fp32 else get_amp_dtype("auto", device)

    inp = Path(args.input)
    files = [inp] if inp.is_file() else list_images(inp)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    for f in files:
        lr = uint8_to_tensor(load_rgb(f)).to(device)
        sr = super_resolve(model, lr, scale, args.tile, args.overlap, args.self_ensemble, amp)
        dst = out / f"{f.stem}_x{scale}.png"
        Image.fromarray(tensor_to_uint8(sr)).save(dst)
        print(f"{f.name}: {lr.shape[-1]}x{lr.shape[-2]} -> {sr.shape[-1]}x{sr.shape[-2]}  saved {dst}")


if __name__ == "__main__":
    main()
