"""Download DIV2K (train HR 800 images, valid HR 100 images) from the official ETH server.
  python scripts/download_data.py --out data
Benchmark sets (Set5, Set14, BSD100, Urban100) are small; see README for where to get them."""
import argparse
import urllib.request
import zipfile
from pathlib import Path

URLS = {
    "DIV2K_train_HR": "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip",
    "DIV2K_valid_HR": "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip",
}


def hook(count, block, total):
    if total > 0:
        print(f"\r  {min(100, count * block * 100 // total)}%", end="", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    root = Path(args.out) / "DIV2K"
    root.mkdir(parents=True, exist_ok=True)
    for name, url in URLS.items():
        if (root / name).is_dir() and any((root / name).iterdir()):
            print(f"{name}: already present, skipping")
            continue
        z = root / f"{name}.zip"
        print(f"Downloading {url}")
        urllib.request.urlretrieve(url, z, hook)
        print("\n  extracting ...")
        with zipfile.ZipFile(z) as f:
            f.extractall(root)
        z.unlink()
    print(f"Done. Data in {root}")


if __name__ == "__main__":
    main()
