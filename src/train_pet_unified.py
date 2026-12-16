"""Unified 151/17/36 3D PET Reconstruction Trainer (Baselines + Improved HAM-DCF).

Supports:
  1. Missing Table 5 baselines under unified 151/17/36 whole-volume 3D protocol:
       - deeppet3d (encoder-decoder 3D CNN, L1)
       - eagan3d   (3D Edge-Aware GAN: L1 + Sobel edge L1 + PatchGAN-3D LSGAN)
       - ddpm3d    (conditional 3D DDPM x0-prediction + 20-step DDIM validation/test)
  2. Completing Table 7 3-seed standard runs:
       - mamba, mamba_dcf (seed=2026, 50 ep, standard L1)
  3. Improved HAM-DCF end-to-end single-model recipe (NO test-set refinement):
       - ham_dcf, base, ham, dcf, mamba, mamba_dcf
       - Composite volumetric loss (uptake-weighted L1 + 3D SSIM + 3D Sobel gradient)
       - Cosine annealing with linear warmup + Exponential Moving Average (EMA) weights
       - Optional 4x axial-plane flip TTA (scale-consistent within each 64x128x128 half)

Strict experimental discipline:
  - Validation selection uses ONLY the 17 internal validation cases (whole-volume 3D PSNR).
  - The 36 official test cases are scored ONCE after training finishes via the pinned
    `reconstruction_metrics` whole-volume 3D evaluator (`data_range=1.0`, `win_size=7`).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

CAMPUS = Path("/8t/sunjingzheng/hamdcf_rebuild_20261106")
SRC_DIR = Path(__file__).resolve().parent
for p in [
    SRC_DIR,
    CAMPUS / "pet_paper_supplement_20261208",
    CAMPUS / "pet_table5_ablation_20261124",
    CAMPUS / "pet_ham_repeat_20261130",
    CAMPUS / "seg_shared_validation_20261118/source",
]:
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from pet_baselines_ext import PatchDiscriminator3D, Sobel3D, build_extended_baseline
from pet_losses import PETCompositeLoss
from dcf_res_patch import upgrade_model_dcf_to_res


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def minmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    lo, hi = float(x.min()), float(x.max())
    return np.zeros_like(x) if hi == lo else (x - lo) / (hi - lo)


def split_pet(volume: np.ndarray, layout: str = "DHW"):
    hwd = np.moveaxis(volume, 0, -1) if layout == "DHW" else volume
    return hwd[..., :64], hwd[..., 64:]


def merge_pet(halves, layout: str = "DHW"):
    hwd = np.concatenate(halves, axis=-1)
    return np.moveaxis(hwd, -1, 0) if layout == "DHW" else hwd


class PETHalfDataset(Dataset):
    """Loads 151 training cases (2 independent halves per case = 302 volumes/epoch)."""

    def __init__(self, manifest_path: Path, split: str = "train", augment: bool = True, drf: int = 100):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.root = Path(manifest["root"])
        self.layout = manifest["volume_layout"]
        self.augment = augment
        self.drf = int(drf)
        self.alpha = math.sqrt((self.drf - 1.0) / 99.0)
        self.items = []
        for row in manifest["records"]:
            if row["split"] != split:
                continue
            for half_idx in (0, 1):
                self.items.append((row, half_idx))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int):
        row, half_idx = self.items[idx]
        with h5py.File(self.root / row["input"], "r") as f:
            x_vol = np.asarray(f[row["input_key"]][...], dtype=np.float32)
        with h5py.File(self.root / row["target"], "r") as f:
            y_vol = np.asarray(f[row["target_key"]][...], dtype=np.float32)
        if self.drf != 100:
            x_vol = np.clip(y_vol + self.alpha * (x_vol - y_vol), 0.0, None).astype(np.float32)
        x = minmax(split_pet(x_vol, self.layout)[half_idx])
        y = minmax(split_pet(y_vol, self.layout)[half_idx])
        if self.augment:
            if random.random() < 0.5:
                x = np.flip(x, axis=0)
                y = np.flip(y, axis=0)
            if random.random() < 0.5:
                x = np.flip(x, axis=1)
                y = np.flip(y, axis=1)
            if random.random() < 0.5:
                x = np.flip(x, axis=2)
                y = np.flip(y, axis=2)
            k = random.randint(0, 3)
            if k:
                x = np.rot90(x, k=k, axes=(0, 1))
                y = np.rot90(y, k=k, axes=(0, 1))
        x_t = torch.from_numpy(np.ascontiguousarray(x[None], dtype=np.float32))
        y_t = torch.from_numpy(np.ascontiguousarray(y[None], dtype=np.float32))
        return x_t, y_t


def build_model(arch: str, seed: int, initialize_matched: bool = True) -> nn.Module:
    if arch in ("deeppet3d", "eagan3d", "ddpm3d", "unet3d"):
        return build_extended_baseline(arch)
    if arch in ("dcf_res", "ham_dcf_res", "mamba_dcf_res"):
        import train_151_arm as t151
        base_arch = arch.replace("_res", "")
        cfg = t151.build_cfg(base_arch, seed)
        model = t151.build_net(base_arch, cfg, initialize=initialize_matched)
        n_rep = upgrade_model_dcf_to_res(model)
        print(f"[DCF-Res] Upgraded {n_rep} DCF stages in {base_arch} -> {arch}", flush=True)
        return model
    if arch in ("base", "ham", "dcf", "ham_dcf", "mamba", "mamba_dcf", "edcnn3d"):
        import train_151_arm as t151
        cfg = t151.build_cfg(arch, seed)
        return t151.build_net(arch, cfg, initialize=initialize_matched)
    raise ValueError(f"Unsupported arch: {arch}")


def infer_half(model: nn.Module, half_np: np.ndarray, device: torch.device, tta_flip: bool = False) -> np.ndarray:
    t = torch.from_numpy(np.ascontiguousarray(half_np[None, None], dtype=np.float32)).to(device)
    if not tta_flip:
        return model(t)[0, 0].float().cpu().numpy()
    # 4x axial-plane flip TTA (scale-consistent within each half)
    preds = []
    for flips in ([], [2], [3], [2, 3]):
        inp = torch.flip(t, dims=flips) if flips else t
        out = model(inp)
        if flips:
            out = torch.flip(out, dims=flips)
        preds.append(out)
    return torch.stack(preds, dim=0).mean(dim=0)[0, 0].float().cpu().numpy()


@torch.inference_mode()
def evaluate_split_whole_volume(
    model: nn.Module,
    manifest_path: Path,
    split: str,
    device: torch.device,
    tta_flip: bool = False,
    drf: int = 100,
):
    import score_table as scorer
    metrics_mod, _ = scorer.metric_modules()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    root = Path(manifest["root"])
    layout = manifest["volume_layout"]
    alpha = math.sqrt((int(drf) - 1.0) / 99.0)
    was_training = model.training
    model.eval()
    rows = {}
    try:
        for row in manifest["records"]:
            if row["split"] != split:
                continue
            with h5py.File(root / row["input"], "r") as f:
                x_vol = np.asarray(f[row["input_key"]][...], dtype=np.float32)
            with h5py.File(root / row["target"], "r") as f:
                y_vol = np.asarray(f[row["target_key"]][...], dtype=np.float32)
            if int(drf) != 100:
                x_vol = np.clip(y_vol + alpha * (x_vol - y_vol), 0.0, None).astype(np.float32)
            x_halves = [minmax(h) for h in split_pet(x_vol, layout)]
            y_halves = [minmax(h) for h in split_pet(y_vol, layout)]
            p_halves = [infer_half(model, h, device, tta_flip=tta_flip) for h in x_halves]
            pred = merge_pet(p_halves, layout)
            gt = merge_pet(y_halves, layout)
            prim = metrics_mod.reconstruction_metrics(pred, gt)
            arch = metrics_mod.archived_reconstruction_metrics(pred, gt)
            rows[row["case_id"]] = {
                "primary": {k: float(prim[k]) for k in ("psnr_db", "ssim", "nmse")},
                "archived": {k: float(arch[k]) for k in ("psnr_db", "ssim", "nmse")},
            }
    finally:
        if was_training:
            model.train()
    summary = {
        mode: {
            k: float(np.mean([rows[c][mode][k] for c in rows]))
            for k in ("psnr_db", "ssim", "nmse")
        }
        for mode in ("primary", "archived")
    }
    return summary, rows


@torch.inference_mode()
def evaluate_official_36(
    model: nn.Module,
    device: torch.device,
    pred_dir: Path,
    tta_flip: bool = False,
    drf: int = 100,
):
    import score_table as scorer
    metrics_mod, _ = scorer.metric_modules()
    inv = scorer.official_inventory()
    alpha = math.sqrt((int(drf) - 1.0) / 99.0)
    pred_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    rows = {}
    for row in inv:
        case = row["case"]
        with h5py.File(CAMPUS / "data/pet" / row["input"]["name"], "r") as f:
            x_vol = np.asarray(f[row["input"]["key"]][...], dtype=np.float32)
        with h5py.File(CAMPUS / "data/pet" / row["target"]["name"], "r") as f:
            y_vol = np.asarray(f[row["target"]["key"]][...], dtype=np.float32)
        if int(drf) != 100:
            x_vol = np.clip(y_vol + alpha * (x_vol - y_vol), 0.0, None).astype(np.float32)
        x_halves = [minmax(h) for h in split_pet(x_vol, "DHW")]
        y_halves = [minmax(h) for h in split_pet(y_vol, "DHW")]
        p_halves = [infer_half(model, h, device, tta_flip=tta_flip) for h in x_halves]
        pred = merge_pet(p_halves, "DHW").astype(np.float32)
        gt = merge_pet(y_halves, "DHW").astype(np.float32)
        np.save(pred_dir / f"{case}.npy", pred)
        prim = metrics_mod.reconstruction_metrics(pred, gt)
        arch = metrics_mod.archived_reconstruction_metrics(pred, gt)
        rows[case] = {
            "primary": {k: float(prim[k]) for k in ("psnr_db", "ssim", "nmse")},
            "archived": {k: float(arch[k]) for k in ("psnr_db", "ssim", "nmse")},
        }
    summary = {
        mode: {
            k: float(np.mean([rows[c][mode][k] for c in rows]))
            for k in ("psnr_db", "ssim", "nmse")
        }
        for mode in ("primary", "archived")
    }
    return summary, rows


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        d = self.decay
        msd = model.state_dict()
        for k, v in self.shadow.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=[
        "deeppet3d", "eagan3d", "ddpm3d", "unet3d", "edcnn3d",
        "base", "ham", "dcf", "ham_dcf", "mamba", "mamba_dcf",
        "dcf_res", "ham_dcf_res", "mamba_dcf_res",
    ])
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--out-root", type=Path, default=CAMPUS / "pet_improve_20261211")
    ap.add_argument("--manifest", type=Path, default=CAMPUS / "manifests/pet_internal.json")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--loss", choices=["l1", "composite"], default="l1")
    ap.add_argument("--lambda-ssim", type=float, default=0.15)
    ap.add_argument("--lambda-grad", type=float, default=0.05)
    ap.add_argument("--hotspot-alpha", type=float, default=0.5)
    ap.add_argument("--ema", type=float, default=0.0, help="EMA decay (0 disables EMA)")
    ap.add_argument("--warmup-epochs", type=int, default=3)
    ap.add_argument("--val-every", type=int, default=1)
    ap.add_argument("--drf", type=int, default=100, choices=[10, 20, 25, 50, 100])
    ap.add_argument("--eval-tta", action="store_true", help="Also evaluate 4x axial flip TTA")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--amp", action="store_true", default=True)
    args = ap.parse_args()

    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_dir = args.out_root / "runs" / args.run_name
    train_dir = run_dir / "training"
    result_path = run_dir / "RESULT_WHOLE_VOLUME.json"
    if result_path.exists():
        print(f"[SKIP] Already finished: {result_path}", flush=True)
        return

    train_dir.mkdir(parents=True, exist_ok=True)
    lock_fh = None
    if os.name != "nt":
        import fcntl
        lock_fh = (run_dir / "RUN.lock").open("w")
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"[SKIP] Run currently locked by another GPU worker: {args.run_name}", flush=True)
            return
        if result_path.exists():
            print(f"[SKIP] Already finished after lock check: {result_path}", flush=True)
            return
    (run_dir / "config.json").write_text(
        json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=2) + "\n",
        encoding="utf-8",
    )

    last_ckpt = train_dir / "last.pth"
    sel_ckpt = train_dir / "selected.pth"
    model = build_model(args.arch, args.seed, initialize_matched=not last_ckpt.exists()).to(device)
    ema = ModelEMA(model, decay=args.ema) if args.ema > 0 else None

    is_gan = args.arch == "eagan3d"
    is_ddpm = args.arch == "ddpm3d"
    disc = PatchDiscriminator3D(in_ch=3, base=24).to(device) if is_gan else None
    sobel = Sobel3D().to(device) if is_gan else None

    opt_g = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr * 0.5, betas=(0.5, 0.999), weight_decay=1e-4) if is_gan else None

    def lr_lambda(ep: int):
        if ep < args.warmup_epochs:
            return float(ep + 1) / float(max(1, args.warmup_epochs))
        prog = float(ep - args.warmup_epochs) / float(max(1, args.epochs - args.warmup_epochs))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched_g = torch.optim.lr_scheduler.LambdaLR(opt_g, lr_lambda)
    sched_d = torch.optim.lr_scheduler.LambdaLR(opt_d, lr_lambda) if is_gan else None

    if args.loss == "composite":
        criterion = PETCompositeLoss(
            lambda_ssim=args.lambda_ssim,
            lambda_grad=args.lambda_grad,
            hotspot_alpha=args.hotspot_alpha,
        ).to(device)
    else:
        criterion = nn.L1Loss()

    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda", init_scale=2.0 ** 12)
    scaler_d = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda", init_scale=2.0 ** 12) if is_gan else None

    start_epoch = 1
    best_val_psnr = -1.0
    best_epoch = 0
    history = []

    if last_ckpt.exists():
        st = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt_g.load_state_dict(st["opt_g"])
        sched_g.load_state_dict(st["sched_g"])
        if ema is not None and "ema" in st:
            ema.shadow.load_state_dict(st["ema"])
        if is_gan and "disc" in st:
            disc.load_state_dict(st["disc"])
            opt_d.load_state_dict(st["opt_d"])
            sched_d.load_state_dict(st["sched_d"])
        start_epoch = int(st["epoch"]) + 1
        best_val_psnr = float(st.get("best_val_psnr", -1.0))
        best_epoch = int(st.get("best_epoch", 0))
        hist_p = train_dir / "history.json"
        if hist_p.exists():
            history = json.loads(hist_p.read_text(encoding="utf-8"))
        print(f"[RESUME] {args.run_name} from epoch {start_epoch} (best_val_psnr={best_val_psnr:.4f} @ ep {best_epoch})", flush=True)

    ds_train = PETHalfDataset(args.manifest, split="train", augment=True, drf=args.drf)
    loader = DataLoader(ds_train, batch_size=1, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=False)

    print(
        f"[START] {args.run_name} | arch={args.arch} params={sum(p.numel() for p in model.parameters()):,} "
        f"loss={args.loss} ema={args.ema} epochs={args.epochs} seed={args.seed} device={device}",
        flush=True,
    )

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        model.train()
        if disc is not None:
            disc.train()
        loss_sum, n_steps, n_updated = 0.0, 0, 0

        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            prev_step_count = getattr(opt_g, "_step_count", 0)

            if is_ddpm:
                opt_g.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=args.amp and device.type == "cuda"):
                    loss = model.training_loss(x, y)
                if torch.isfinite(loss):
                    scale_before = scaler.get_scale()
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt_g)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt_g)
                    scaler.update()
                    stepped = (not scaler.is_enabled()) or (scaler.get_scale() >= scale_before)
                    if stepped:
                        n_updated += 1
                        if ema is not None:
                            ema.update(model)
                    loss_sum += float(loss.item())
                    n_steps += 1
            elif is_gan:
                # 1. Discriminator update
                opt_d.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=args.amp and device.type == "cuda"):
                    with torch.no_grad():
                        fake = model(x)
                    real_in = torch.cat([x, y, sobel.magnitude(y)], dim=1)
                    fake_in = torch.cat([x, fake.detach(), sobel.magnitude(fake.detach())], dim=1)
                    pred_real = disc(real_in)
                    pred_fake = disc(fake_in)
                    loss_d = 0.5 * (F.mse_loss(pred_real.float(), torch.ones_like(pred_real, dtype=torch.float32)) + F.mse_loss(pred_fake.float(), torch.zeros_like(pred_fake, dtype=torch.float32)))
                if torch.isfinite(loss_d):
                    scaler_d.scale(loss_d).backward()
                    scaler_d.unscale_(opt_d)
                    nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
                    scaler_d.step(opt_d)
                    scaler_d.update()

                # 2. Generator update (L1 + Edge L1 + 0.01 LSGAN)
                opt_g.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=args.amp and device.type == "cuda"):
                    fake = model(x)
                with torch.amp.autocast("cuda", enabled=False):
                    fake_f, y_f, x_f = fake.float(), y.float(), x.float()
                    fake_edge = sobel.magnitude(fake_f)
                    real_edge = sobel.magnitude(y_f)
                    pred_fake_g = disc(torch.cat([x_f, fake_f, fake_edge], dim=1))
                    loss_adv = F.mse_loss(pred_fake_g, torch.ones_like(pred_fake_g))
                    loss_g = F.l1_loss(fake_f, y_f) + 0.1 * F.l1_loss(fake_edge, real_edge) + 0.01 * loss_adv
                if torch.isfinite(loss_g):
                    scale_before = scaler.get_scale()
                    scaler.scale(loss_g).backward()
                    scaler.unscale_(opt_g)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt_g)
                    scaler.update()
                    stepped = (not scaler.is_enabled()) or (scaler.get_scale() >= scale_before)
                    if stepped:
                        n_updated += 1
                        if ema is not None:
                            ema.update(model)
                    loss_sum += float(loss_g.item())
                    n_steps += 1
            else:
                opt_g.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=args.amp and device.type == "cuda"):
                    pred = model(x)
                loss = criterion(pred.float(), y.float())
                if torch.isfinite(loss):
                    scale_before = scaler.get_scale()
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt_g)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt_g)
                    scaler.update()
                    stepped = (not scaler.is_enabled()) or (scaler.get_scale() >= scale_before)
                    if stepped:
                        n_updated += 1
                        if ema is not None:
                            ema.update(model)
                    loss_sum += float(loss.item())
                    n_steps += 1

        if n_updated == 0:
            raise RuntimeError(f"Zero optimizer steps succeeded in epoch {epoch} (all steps skipped due to overflow/NaN)")
        sched_g.step()
        if sched_d is not None:
            sched_d.step()

        train_sec = time.time() - t0
        eval_model = ema.shadow if ema is not None else model
        do_val = (epoch % args.val_every == 0) or (epoch == args.epochs)
        val_summary = None
        if do_val:
            tv0 = time.time()
            val_summary, _ = evaluate_split_whole_volume(eval_model, args.manifest, "validation", device, tta_flip=False, drf=args.drf)
            val_sec = time.time() - tv0
            vp = val_summary["primary"]["psnr_db"]
            vs = val_summary["primary"]["ssim"]
            vn = val_summary["primary"]["nmse"]
            is_best = vp > best_val_psnr
            if is_best:
                best_val_psnr = vp
                best_epoch = epoch
                torch.save({"epoch": epoch, "model": eval_model.state_dict(), "val_summary": val_summary}, sel_ckpt)
            print(
                f"  ep {epoch:03d}/{args.epochs} | loss={loss_sum/max(n_steps,1):.5f} upd={n_updated}/{len(loader)} lr={sched_g.get_last_lr()[0]:.2e} "
                f"| val3D PSNR={vp:.4f} SSIM={vs:.5f} NMSE={vn:.5f} {'*BEST*' if is_best else ''} "
                f"| tr={train_sec:.1f}s val={val_sec:.1f}s",
                flush=True,
            )
            history.append({
                "epoch": epoch,
                "loss": loss_sum / max(n_steps, 1),
                "lr": sched_g.get_last_lr()[0],
                "train_seconds": round(train_sec, 2),
                "val_seconds": round(val_sec, 2),
                "validation": val_summary,
            })
            (train_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

        ckpt_state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "opt_g": opt_g.state_dict(),
            "sched_g": sched_g.state_dict(),
            "best_val_psnr": best_val_psnr,
            "best_epoch": best_epoch,
        }
        if ema is not None:
            ckpt_state["ema"] = ema.shadow.state_dict()
        if is_gan:
            ckpt_state["disc"] = disc.state_dict()
            ckpt_state["opt_d"] = opt_d.state_dict()
            ckpt_state["sched_d"] = sched_d.state_dict()
        torch.save(ckpt_state, last_ckpt)

    # Final frozen evaluation on official 36-case test set (selected + last, and optional TTA)
    print(f"[EVAL-36] Scoring {args.run_name} on official 36 test cases...", flush=True)
    eval_results = {}
    for kind, ckpt_p in [("selected", sel_ckpt), ("last", last_ckpt)]:
        st = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        sd = st["ema"] if (kind == "last" and "ema" in st) else st["model"]
        model.load_state_dict(sd, strict=True)
        model.to(device).eval()
        pdir = args.out_root / "predictions" / f"{args.run_name}_{kind}"
        summ, rows = evaluate_official_36(model, device, pdir, tta_flip=False, drf=args.drf)
        eval_results[kind] = {
            "epoch": int(st["epoch"]),
            "checkpoint_sha256": hashlib.sha256(ckpt_p.read_bytes()).hexdigest(),
            "summary": summ,
            "per_case": rows,
        }
        p = summ["primary"]
        print(f"  [TEST-36 {kind:8s}] whole-volume 3D: PSNR={p['psnr_db']:.6f} SSIM={p['ssim']:.6f} NMSE={p['nmse']:.6f}", flush=True)

        if args.eval_tta and kind == "selected":
            val_tta, _ = evaluate_split_whole_volume(model, args.manifest, "validation", device, tta_flip=True, drf=args.drf)
            pdir_tta = args.out_root / "predictions" / f"{args.run_name}_{kind}_tta4x"
            summ_tta, rows_tta = evaluate_official_36(model, device, pdir_tta, tta_flip=True, drf=args.drf)
            eval_results["selected_tta4x"] = {
                "epoch": int(st["epoch"]),
                "val_summary_tta4x": val_tta,
                "summary": summ_tta,
                "per_case": rows_tta,
            }
            pt = summ_tta["primary"]
            print(f"  [TEST-36 tta4x   ] whole-volume 3D: PSNR={pt['psnr_db']:.6f} SSIM={pt['ssim']:.6f} NMSE={pt['nmse']:.6f}", flush=True)

    final_payload = {
        "complete": True,
        "run_name": args.run_name,
        "arch": args.arch,
        "seed": args.seed,
        "epochs": args.epochs,
        "loss": args.loss,
        "ema": args.ema,
        "params": int(sum(p.numel() for p in model.parameters())),
        "ptt_whole_volume_epoch": best_epoch,
        "peak_val_whole_volume_psnr_db": best_val_psnr,
        "official_36": eval_results,
    }
    result_path.write_text(json.dumps(final_payload, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Saved -> {result_path}", flush=True)


if __name__ == "__main__":
    main()
