"""Usage:
    python train.py --config configs/edsr_x4.yaml
    python train.py --config configs/edsr_x4.yaml --resume auto
    python train.py --config configs/edsr_x4.yaml --opt train.batch_size=8 data.num_workers=4
"""
import argparse
from pathlib import Path

from sr.trainer import Trainer
from sr.utils import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", default=None, help="checkpoint path, or 'auto' to continue from latest.pth")
    ap.add_argument("--opt", nargs="*", default=[], help="config overrides, e.g. train.lr=2e-4")
    args = ap.parse_args()

    cfg = load_config(args.config, args.opt)
    resume = args.resume
    if resume == "auto":
        p = Path(cfg["experiment"]["out_dir"]) / cfg["experiment"]["name"] / "checkpoints" / "latest.pth"
        resume = str(p) if p.exists() else None
    Trainer(cfg, resume=resume).run()


if __name__ == "__main__":
    main()
