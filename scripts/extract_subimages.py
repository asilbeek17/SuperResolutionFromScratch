"""Optional but recommended: cut the 2K DIV2K images into 480x480 crops (stride 240).
Decoding small PNGs is far faster than decoding 2K PNGs, which removes the data-loading bottleneck.
  python scripts/extract_subimages.py --src data/DIV2K/DIV2K_train_HR --dst data/DIV2K/train_sub
then set data.train_dir to the destination folder."""
import argparse
from pathlib import Path

from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--size", type=int, default=480)
    ap.add_argument("--stride", type=int, default=240)
    args = ap.parse_args()
    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in Path(args.src).iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    n = 0
    for f in files:
        im = Image.open(f).convert("RGB")
        w, h = im.size
        ys = list(range(0, max(h - args.size, 0) + 1, args.stride))
        xs = list(range(0, max(w - args.size, 0) + 1, args.stride))
        if ys[-1] + args.size < h: ys.append(h - args.size)
        if xs[-1] + args.size < w: xs.append(w - args.size)
        for y in ys:
            for x in xs:
                im.crop((x, y, x + args.size, y + args.size)).save(dst / f"{f.stem}_{y}_{x}.png")
                n += 1
        print(f"\r{f.name}  total crops: {n}", end="", flush=True)
    print(f"\nWrote {n} crops to {dst}")


if __name__ == "__main__":
    main()
