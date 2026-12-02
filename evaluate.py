"""Benchmark evaluation: PSNR/SSIM (Y channel, border shaved) [+ LPIPS] on Set5/Set14/BSD100/Urban100.

Example:
  python evaluate.py --scale 4 --data_root data/benchmark \
      --models SRCNN=experiments/srcnn_x4/checkpoints/best.pth \
               EDSR=experiments/edsr_x4/checkpoints/best.pth \
               ESRGAN=experiments/esrgan_x4/checkpoints/latest.pth --lpips
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from sr.data import PairedEvalDataset, bicubic_up
from sr.metrics import evaluate_pair
from sr.models import count_params
from sr.utils import (get_amp_dtype, load_model_from_ckpt, super_resolve, tensor_to_uint8)

BENCH = ["Set5", "Set14", "BSD100", "Urban100"]


def kv(items):
    out = []
    for it in items or []:
        k, v = it.split("=", 1)
        out.append((k, v))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--models", nargs="+", required=True, help="Name=checkpoint.pth ...")
    ap.add_argument("--data_root", default=None, help="folder containing Set5, Set14, BSD100, Urban100 subfolders")
    ap.add_argument("--datasets", nargs="*", default=None, help="Name=path ... (overrides --data_root)")
    ap.add_argument("--tile", type=int, default=256, help="LR tile size for inference (0 = whole image)")
    ap.add_argument("--overlap", type=int, default=24)
    ap.add_argument("--self_ensemble", action="store_true", help="x8 geometric self-ensemble")
    ap.add_argument("--no_ema", action="store_true")
    ap.add_argument("--fp32", action="store_true", help="disable mixed precision")
    ap.add_argument("--lpips", action="store_true")
    ap.add_argument("--save_images", default=None)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = None if args.fp32 else get_amp_dtype("auto", device)

    datasets = kv(args.datasets)
    if not datasets:
        root = Path(args.data_root or "data/benchmark")
        for name in BENCH:
            cand = [p for p in root.glob("*") if p.name.lower() == name.lower()]
            if cand:
                datasets.append((name, str(cand[0])))
    if not datasets:
        raise SystemExit("No benchmark datasets found. Use --data_root or --datasets Name=path")

    models = {name: load_model_from_ckpt(p, device, use_ema=not args.no_ema) for name, p in kv(args.models)}
    params = {n: count_params(m) / 1e6 for n, m in models.items()}

    lp = None
    if args.lpips:
        import lpips
        lp = lpips.LPIPS(net="alex").to(device).eval()

    methods = ["Bicubic"] + list(models)
    res = {m: {} for m in methods}
    for dname, dpath in datasets:
        ds = PairedEvalDataset(dpath, args.scale)
        acc = {m: {"psnr": [], "ssim": [], "lpips": []} for m in methods}
        for lr, hr, name in DataLoader(ds, batch_size=1):
            hr_u8 = tensor_to_uint8(hr)
            lr_u8 = tensor_to_uint8(lr)
            outs = {"Bicubic": bicubic_up(lr_u8, (hr_u8.shape[1], hr_u8.shape[0]))}
            for mname, model in models.items():
                sr = super_resolve(model, lr.to(device), args.scale, args.tile, args.overlap,
                                   args.self_ensemble, amp)
                outs[mname] = tensor_to_uint8(sr)
            for m, sr_u8 in outs.items():
                p, s = evaluate_pair(sr_u8, hr_u8, shave=args.scale)
                acc[m]["psnr"].append(p)
                acc[m]["ssim"].append(s)
                if lp is not None:
                    t = lambda a: torch.from_numpy(a).permute(2, 0, 1)[None].float().div(127.5).sub(1).to(device)
                    with torch.no_grad():
                        acc[m]["lpips"].append(lp(t(sr_u8), t(hr_u8)).item())
                if args.save_images:
                    d = Path(args.save_images) / m / dname
                    d.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(sr_u8).save(d / f"{name[0]}.png")
        for m in methods:
            r = {k: float(np.mean(v)) for k, v in acc[m].items() if v}
            res[m][dname] = r
            print(f"{dname:9s} {m:14s} PSNR {r['psnr']:.2f}  SSIM {r['ssim']:.4f}"
                  + (f"  LPIPS {r['lpips']:.4f}" if 'lpips' in r else ""))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    (out / f"results_x{args.scale}_{stamp}.json").write_text(json.dumps(res, indent=2))

    names = [d for d, _ in datasets]
    head = "| Method | Params (M) | " + " | ".join(f"{n} PSNR/SSIM" + ("/LPIPS" if lp else "") for n in names) + " |"
    lines = [head, "|" + "---|" * (len(names) + 2)]
    for m in methods:
        cells = []
        for n in names:
            r = res[m][n]
            c = f"{r['psnr']:.2f} / {r['ssim']:.4f}"
            if lp:
                c += f" / {r['lpips']:.3f}"
            cells.append(c)
        lines.append(f"| {m} | {params.get(m, 0):.2f} | " + " | ".join(cells) + " |")
    table = "\n".join(lines)
    (out / f"results_x{args.scale}_{stamp}.md").write_text(table + "\n")
    print("\n" + table)


if __name__ == "__main__":
    main()
