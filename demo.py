"""Gradio demo with before/after view.
  python demo.py --models "SRCNN=exp/srcnn_x4/checkpoints/best.pth" "EDSR=exp/edsr_x4/checkpoints/best.pth" \
                 "ESRGAN=exp/esrgan_x4/checkpoints/latest.pth"
"""
import argparse

import gradio as gr
import torch

from sr.data import bicubic_up
from sr.utils import get_amp_dtype, load_model_from_ckpt, super_resolve, tensor_to_uint8, uint8_to_tensor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = get_amp_dtype("auto", device)
    models = {}
    for it in args.models:
        n, p = it.split("=", 1)
        models[n] = load_model_from_ckpt(p, device)

    def run(img, name, tile, ensemble):
        if img is None:
            return None
        m = models[name]
        sr = super_resolve(m, uint8_to_tensor(img).to(device), m.scale, int(tile), 24, ensemble, amp)
        sr = tensor_to_uint8(sr)
        bic = bicubic_up(img, (sr.shape[1], sr.shape[0]))
        return (bic, sr) if hasattr(gr, "ImageSlider") else sr

    out = gr.ImageSlider(label="Bicubic (left)  vs  Super-resolved (right)") if hasattr(gr, "ImageSlider") \
        else gr.Image(label="Super-resolved")
    demo = gr.Interface(
        run,
        [gr.Image(type="numpy", label="Low-resolution input"),
         gr.Dropdown(list(models), value=list(models)[-1], label="Model"),
         gr.Slider(0, 512, value=256, step=32, label="Tile size (0 = off, lower if out of memory)"),
         gr.Checkbox(False, label="x8 self-ensemble (slower, slightly better)")],
        out, title="Image Super-Resolution", allow_flagging="never",
    )
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
