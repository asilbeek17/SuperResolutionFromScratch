"""Unified trainer.
  train.mode = 'psnr' : pixel (L1) training -> SRCNN / EDSR / RRDB-PSNR
  train.mode = 'gan'  : L1 + perceptual (+ relativistic GAN if loss.gan_weight > 0) -> ESRGAN and its ablations
"""
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from .data import PairedEvalDataset, TrainDataset, bicubic_up
from .losses import VGGPerceptualLoss, ragan_d_loss, ragan_g_loss
from .metrics import evaluate_pair
from .models import build_model, count_params
from .utils import (EMA, get_amp_dtype, get_logger, load_config, save_checkpoint, set_seed,
                    super_resolve, tensor_to_uint8, torch_load)

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # tensorboard optional
    SummaryWriter = None


def lr_at(it, base, total, warmup, schedule, min_lr, milestones, gamma):
    if warmup and it <= warmup:
        return base * it / warmup
    if schedule == "cosine":
        p = (it - warmup) / max(1, total - warmup)
        return min_lr + 0.5 * (base - min_lr) * (1 + math.cos(math.pi * min(1.0, p)))
    if schedule == "multistep":
        return base * gamma ** sum(it >= m for m in milestones)
    return base


def infinite(loader):
    while True:
        for batch in loader:
            yield batch


class Trainer:
    def __init__(self, cfg, resume=None):
        self.cfg = cfg
        t = self.t = cfg["train"]
        ex = cfg["experiment"]
        self.scale = cfg["model"]["scale"]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.out = Path(ex["out_dir"]) / ex["name"]
        self.ckpt_dir = self.out / "checkpoints"
        self.sample_dir = self.out / "samples"
        for d in (self.ckpt_dir, self.sample_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.log = get_logger(ex["name"], self.out / "train.log")
        set_seed(ex.get("seed", 0))
        torch.backends.cudnn.benchmark = True

        # ---- losses
        lc = cfg.get("loss", {})
        self.w_pix = lc.get("pixel_weight", 1.0)
        self.w_per = lc.get("perceptual_weight", 0.0)
        self.w_gan = lc.get("gan_weight", 0.0)
        self.mode = t.get("mode", "psnr")
        self.use_gan = self.mode == "gan" and self.w_gan > 0
        self.perc = (VGGPerceptualLoss(pretrained=lc.get("vgg_pretrained", True)).to(self.device)
                     if self.w_per > 0 else None)

        # ---- models
        self.G = build_model(cfg["model"]).to(self.device)
        self.log.info(f"Generator: {cfg['model']['name']}  params={count_params(self.G) / 1e6:.2f}M  "
                      f"device={self.device}  mode={self.mode}  gan={self.use_gan}")
        if t.get("pretrain"):
            ck = torch_load(t["pretrain"])
            self.G.load_state_dict(ck["G_ema"] if ck.get("G_ema") is not None else ck["G"])
            self.log.info(f"Initialised generator from {t['pretrain']}")
        self.ema = EMA(self.G, t.get("ema_decay", 0.999)) if t.get("ema", True) else None

        betas = tuple(t.get("betas", [0.9, 0.999]))
        self.opt_g = torch.optim.Adam(self.G.parameters(), lr=t["lr"], betas=betas)
        self.D = self.opt_d = None
        if self.use_gan:
            self.D = build_model(cfg["discriminator"]).to(self.device)
            self.opt_d = torch.optim.Adam(self.D.parameters(), lr=t.get("lr_d", t["lr"]), betas=betas)

        # ---- mixed precision (bf16 needs no scaler; fp16 does)
        self.amp_dtype = get_amp_dtype(t.get("amp", "auto"), self.device)
        use_scaler = self.amp_dtype == torch.float16
        self.scaler_g = torch.cuda.amp.GradScaler(enabled=use_scaler)
        self.scaler_d = torch.cuda.amp.GradScaler(enabled=use_scaler)
        self.log.info(f"AMP dtype: {self.amp_dtype}")

        # ---- data
        d = cfg["data"]
        ds = TrainDataset(d["train_dir"], self.scale, t["lr_patch"], repeat=d.get("repeat", 20),
                          degradation=d.get("degradation", "bicubic"))
        nw = d.get("num_workers", 8)
        self.loader = DataLoader(ds, batch_size=t["batch_size"], shuffle=True, num_workers=nw,
                                 pin_memory=self.device.type == "cuda", drop_last=True,
                                 persistent_workers=nw > 0)
        self.val_ds = PairedEvalDataset(d["val_dir"], self.scale, max_hr_size=d.get("val_crop", 512),
                                        limit=d.get("val_limit", 100))
        self.log.info(f"Train images: {len(ds.files)}  Val images: {len(self.val_ds)}  "
                      f"degradation={d.get('degradation', 'bicubic')}")

        self.tb = SummaryWriter(str(self.out / "tb")) if SummaryWriter else None
        self.it, self.best_psnr = 0, -1.0
        if resume:
            self.resume(resume)

    # ------------------------------------------------------------------ checkpointing
    def state(self):
        s = {"iter": self.it, "best_psnr": self.best_psnr, "config": self.cfg,
             "G": self.G.state_dict(), "G_ema": self.ema.shadow.state_dict() if self.ema else None,
             "opt_g": self.opt_g.state_dict(), "scaler_g": self.scaler_g.state_dict()}
        if self.use_gan:
            s.update({"D": self.D.state_dict(), "opt_d": self.opt_d.state_dict(),
                      "scaler_d": self.scaler_d.state_dict()})
        return s

    def resume(self, path):
        ck = torch_load(path)
        self.G.load_state_dict(ck["G"])
        if self.ema and ck.get("G_ema") is not None:
            self.ema.shadow.load_state_dict(ck["G_ema"])
        self.opt_g.load_state_dict(ck["opt_g"])
        self.scaler_g.load_state_dict(ck["scaler_g"])
        if self.use_gan and "D" in ck:
            self.D.load_state_dict(ck["D"])
            self.opt_d.load_state_dict(ck["opt_d"])
            self.scaler_d.load_state_dict(ck["scaler_d"])
        self.it, self.best_psnr = ck["iter"], ck.get("best_psnr", -1.0)
        self.log.info(f"Resumed from {path} at iter {self.it}")

    def save(self, name="latest.pth", snapshot=False):
        save_checkpoint(self.state(), self.ckpt_dir / name)
        if snapshot:
            save_checkpoint(self.state(), self.ckpt_dir / f"iter_{self.it}.pth")
            keep = self.t.get("keep_last", 3)
            snaps = sorted(self.ckpt_dir.glob("iter_*.pth"), key=lambda p: int(p.stem.split("_")[1]))
            for p in snaps[:-keep]:
                p.unlink()

    # ------------------------------------------------------------------ training steps
    def _autocast(self):
        return torch.autocast(device_type=self.device.type, dtype=self.amp_dtype or torch.float16,
                              enabled=self.amp_dtype is not None)

    def _optimize(self, loss, opt, scaler, params):
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        clip = self.t.get("grad_clip", 0)
        if clip:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, clip)
        scaler.step(opt)
        scaler.update()

    def step_psnr(self, lr, hr):
        with self._autocast():
            sr = self.G(lr)
        loss = F.l1_loss(sr.float(), hr) * self.w_pix
        self._optimize(loss, self.opt_g, self.scaler_g, self.G.parameters())
        return {"l_pix": loss.item()}

    def step_gan(self, lr, hr):
        logs = {}
        if self.use_gan:
            for p in self.D.parameters():
                p.requires_grad_(False)
        with self._autocast():
            sr = self.G(lr)
            sr_f = sr.float()
            loss = F.l1_loss(sr_f, hr) * self.w_pix
            logs["l_pix"] = loss.item()
            if self.perc is not None:
                l_per = self.perc(sr_f.clamp(0, 1), hr) * self.w_per
                loss = loss + l_per
                logs["l_per"] = l_per.item()
            if self.use_gan:
                with torch.no_grad():
                    real_logits = self.D(hr)
                l_gan = ragan_g_loss(real_logits.float(), self.D(sr_f).float()) * self.w_gan
                loss = loss + l_gan
                logs["l_gan"] = l_gan.item()
        self._optimize(loss, self.opt_g, self.scaler_g, self.G.parameters())

        if self.use_gan:
            for p in self.D.parameters():
                p.requires_grad_(True)
            with self._autocast():
                real_logits = self.D(hr)
                fake_logits = self.D(sr_f.detach())
                l_d = ragan_d_loss(real_logits.float(), fake_logits.float())
            self._optimize(l_d, self.opt_d, self.scaler_d, self.D.parameters())
            logs["l_d"] = l_d.item()
            logs["D_real"] = torch.sigmoid(real_logits.detach().float()).mean().item()
            logs["D_fake"] = torch.sigmoid(fake_logits.detach().float()).mean().item()
        return logs

    # ------------------------------------------------------------------ validation
    @torch.no_grad()
    def validate(self):
        model = self.ema.shadow if self.ema else self.G
        was_training = self.G.training
        model.eval()
        ps, ss = [], []
        for i, (lr, hr, name) in enumerate(torch.utils.data.DataLoader(self.val_ds, batch_size=1)):
            sr = super_resolve(model, lr.to(self.device), self.scale, tile=256, amp_dtype=self.amp_dtype)
            sr_u8, hr_u8 = tensor_to_uint8(sr), tensor_to_uint8(hr)
            p, s = evaluate_pair(sr_u8, hr_u8, shave=self.scale)
            ps.append(p)
            ss.append(s)
            if i == 0:
                lr_u8 = tensor_to_uint8(lr)
                bic = bicubic_up(lr_u8, (hr_u8.shape[1], hr_u8.shape[0]))
                strip = np.concatenate([bic, sr_u8, hr_u8], axis=1)
                Image.fromarray(strip).save(self.sample_dir / f"iter_{self.it:07d}.png")
                if self.tb:
                    self.tb.add_image("val/bicubic|sr|hr", strip.transpose(2, 0, 1), self.it)
        self.G.train(was_training)
        return float(np.mean(ps)), float(np.mean(ss))

    # ------------------------------------------------------------------ main loop
    def run(self):
        t = self.t
        total = t["iterations"]
        milestones, gamma = t.get("milestones", []), t.get("gamma", 0.5)
        data = infinite(self.loader)
        self.G.train()
        if self.D is not None:
            self.D.train()
        agg, n, t0 = {}, 0, time.time()
        step_fn = self.step_gan if self.mode == "gan" else self.step_psnr

        while self.it < total:
            self.it += 1
            lr_g = lr_at(self.it, t["lr"], total, t.get("warmup", 0), t.get("schedule", "cosine"),
                         t.get("min_lr", 1e-7), milestones, gamma)
            for g in self.opt_g.param_groups:
                g["lr"] = lr_g
            if self.opt_d is not None:
                lr_d = lr_at(self.it, t.get("lr_d", t["lr"]), total, t.get("warmup", 0),
                             t.get("schedule", "cosine"), t.get("min_lr", 1e-7), milestones, gamma)
                for g in self.opt_d.param_groups:
                    g["lr"] = lr_d

            lr, hr = next(data)
            lr, hr = lr.to(self.device, non_blocking=True), hr.to(self.device, non_blocking=True)
            logs = step_fn(lr, hr)
            if self.ema:
                self.ema.update(self.G, self.it)

            for k, v in logs.items():
                agg[k] = agg.get(k, 0.0) + v
            n += 1
            if self.it % t.get("log_freq", 100) == 0:
                msg = " ".join(f"{k}={v / n:.4f}" for k, v in agg.items())
                speed = n / (time.time() - t0)
                self.log.info(f"[{self.it}/{total}] lr={lr_g:.2e} {msg} ({speed:.2f} it/s)")
                if self.tb:
                    for k, v in agg.items():
                        self.tb.add_scalar(f"train/{k}", v / n, self.it)
                    self.tb.add_scalar("train/lr", lr_g, self.it)
                agg, n, t0 = {}, 0, time.time()

            if self.it % t.get("val_freq", 5000) == 0 or self.it == total:
                psnr, ssim = self.validate()
                self.log.info(f"==> VAL iter {self.it}: PSNR(Y)={psnr:.3f} SSIM(Y)={ssim:.4f}")
                if self.tb:
                    self.tb.add_scalar("val/psnr", psnr, self.it)
                    self.tb.add_scalar("val/ssim", ssim, self.it)
                if psnr > self.best_psnr:
                    self.best_psnr = psnr
                    if self.mode == "psnr":  # for GAN runs PSNR is not the selection criterion
                        self.save("best.pth")
            if self.it % t.get("save_freq", 10000) == 0 or self.it == total:
                self.save("latest.pth", snapshot=self.it % t.get("snapshot_freq", 50000) == 0)
        self.log.info("Training finished.")
