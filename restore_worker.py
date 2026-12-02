"""Pretrained restoration worker (NOT part of the from-scratch models).
Runs GFPGAN (faces) or Real-ESRGAN (general) inside the separate .venv_restore environment.
Usage: python restore_worker.py --input in.png --output out.png --mode face|general
"""
import argparse, sys, types, urllib.request
from pathlib import Path

# basicsr still imports a torchvision module that newer torchvision removed
try:
    import torchvision.transforms.functional_tensor  # noqa: F401
except ImportError:
    import torchvision.transforms.functional as F
    shim = types.ModuleType("torchvision.transforms.functional_tensor")
    shim.rgb_to_grayscale = F.rgb_to_grayscale
    sys.modules["torchvision.transforms.functional_tensor"] = shim

import cv2

WEIGHTS = {
    "RealESRGAN_x4plus.pth": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
    "GFPGANv1.4.pth": "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth",
}
WEIGHT_DIR = Path(__file__).resolve().parent / "pretrained_weights"


def fetch(name):
    path = WEIGHT_DIR / name
    if not path.is_file():
        WEIGHT_DIR.mkdir(exist_ok=True)
        print(f"Downloading {name} (first run only)...", flush=True)
        urllib.request.urlretrieve(WEIGHTS[name], path)
    return str(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--mode", choices=["face", "general"], required=True)
    a = ap.parse_args()

    from basicsr.archs.rrdbnet_arch import RRDBNet
    from realesrgan import RealESRGANer

    img = cv2.imread(a.input, cv2.IMREAD_COLOR)
    if img is None:
        sys.exit("Could not read the input image.")
    net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
    bg = RealESRGANer(scale=4, model_path=fetch("RealESRGAN_x4plus.pth"), model=net,
                      tile=256, tile_pad=10, pre_pad=0, half=False, device="cpu")
    if a.mode == "face":
        from gfpgan import GFPGANer
        restorer = GFPGANer(model_path=fetch("GFPGANv1.4.pth"), upscale=4, arch="clean",
                            channel_multiplier=2, bg_upsampler=bg, device="cpu")
        _, _, out = restorer.enhance(img, has_aligned=False, only_center_face=False, paste_back=True)
    else:
        out, _ = bg.enhance(img, outscale=4)
    cv2.imwrite(a.output, out)
    print("done")


if __name__ == "__main__":
    main()
