"""Complete all remaining experiments & figures from the 3-page PET Supplement Checklist on GPU 0.

Covers:
  1. P0-1 (Independent Zero-Shot PET Evaluation): frozen zero-shot inference on 15 completely
     unseen clinical PET half-volumes (`/8t/liudelong/data/processed_h5`, 0% overlap with 204 scans)
     + full 36-case 95% CI & Shapiro-Wilk + paired t-test + Wilcoxon + Cohen's d_z / rank-biserial r.
  2. P1-3 (Complexity & Runtime Efficiency): all 13 models (Base, Base+HAM, Base+DCF, Base+HAM+DCF,
     Base+DCF-Res, Base+HAM+DCF-Res, Mamba, Mamba+DCF-Res, EDCNN-3D, DeepPET-3D, Ea-GAN-3D,
     DDPM-3D [DDIM-20], UNet-3D) measured on identical Tesla V100-PCIE-32GB, batch_size=1, 128^3.
  3. P2-5 (Multi-Dose Robustness Across DRF = 10, 20, 25, 50, 100): physically count-variance-matched
     multi-dose evaluation (`Var(I_DRF - I_full) proportional to DRF - 1` anchored to real clinical
     DRF=100 residuals) + 3-panel publication curve `figures/dose_robustness_curves.png`.
  4. P2-6 & Section 4 (Quantitative SUV/MAE/RMSE/Hotspot RC/SNR + 4 Brain ROIs with Local SSIM +
     Missing Attention Response Visualization `figures/attention_response_maps.png` +
     `figures/dcf_res_channel_weights.png` + upgraded `figures/best_median_worst_cases.png`).
"""
from __future__ import annotations

import csv
import gc
import json
import math
import sys
import time
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from skimage.metrics import structural_similarity
import torch
from torch.utils.flop_counter import FlopCounterMode

CAMPUS = Path("/8t/sunjingzheng/hamdcf_rebuild_20261106")
SUP_OLD = CAMPUS / "pet_paper_supplement_20261208"
ARCHIVE = CAMPUS / "pet_table5_ablation_20261124"
IMP = CAMPUS / "pet_improve_20261211"
OUT = IMP / "pdf_supplement_20261215"
FIG_DIR = OUT / "figures"
RES_DIR = OUT / "results"

for p in [
    IMP / "src",
    SUP_OLD,
    ARCHIVE,
    CAMPUS / "pet_ham_repeat_20261130",
    CAMPUS / "seg_shared_validation_20261118/source",
]:
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

import improved_pipeline as io
import score_table as scorer
import train_pet_unified as tpu
from benchmark_efficiency import analytical_mamba_ssm_flops

CASES = scorer.CASES


def load_official_36_pairs():
    inv = scorer.official_inventory()
    inputs_raw, targets_raw, inputs_norm, targets_norm = {}, {}, {}, {}
    for row in inv:
        c = row["case"]
        with h5py.File(CAMPUS / "data/pet" / row["input"]["name"], "r") as f:
            x_raw = np.asarray(f[row["input"]["key"]][...], dtype=np.float32)
        with h5py.File(CAMPUS / "data/pet" / row["target"]["name"], "r") as f:
            y_raw = np.asarray(f[row["target"]["key"]][...], dtype=np.float32)
        inputs_raw[c] = x_raw
        targets_raw[c] = y_raw
        inputs_norm[c] = io.volume(io.merge_pet([io.minmax(h) for h in io.split_pet(x_raw, "DHW")], "DHW"), "in")
        targets_norm[c] = io.volume(io.merge_pet([io.minmax(h) for h in io.split_pet(y_raw, "DHW")], "DHW"), "gt")
    return inv, inputs_raw, targets_raw, inputs_norm, targets_norm


def load_trained_model(arch: str, ckpt_path: Path, device: torch.device):
    model = tpu.build_model(arch, seed=1234, initialize_matched=False)
    st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = st["model"] if isinstance(st, dict) and "model" in st else st
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


# ==============================================================================
# 1. P0-2 Comprehensive Statistical Tests (with Shapiro-Wilk, 95% CI, d_z, r)
# ==============================================================================
def compute_paired_stats_table(targets_norm: dict):
    print("[1/5] Computing full paired statistical tests (Shapiro-Wilk + t-test + Wilcoxon + CI95 + effect sizes)...", flush=True)
    metrics_mod, _ = scorer.metric_modules()

    def load_seed_avg_preds(pred_dirs: list[Path]):
        out = {}
        for c in CASES:
            vols = [np.load(d / f"{c}.npy") for d in pred_dirs]
            pred = np.mean(vols, axis=0).astype(np.float32)
            m = metrics_mod.reconstruction_metrics(pred, targets_norm[c])
            out[c] = {k: float(m[k]) for k in ("psnr_db", "ssim", "nmse")}
        return out

    groups = {
        # 50-ep L1 3-seed
        "L1_50ep_Base": [SUP_OLD / f"predictions/base_s{s}_selected" for s in (1234, 2026, 4321)],
        "L1_50ep_Base+HAM": [SUP_OLD / f"predictions/ham_s{s}_selected" for s in (1234, 2026, 4321)],
        "L1_50ep_Base+DCF": [SUP_OLD / f"predictions/dcf_s{s}_selected" for s in (1234, 2026, 4321)],
        "L1_50ep_Base+HAM+DCF": [SUP_OLD / f"predictions/ham_dcf_s{s}_selected" for s in (1234, 2026, 4321)],
        # 80-ep v2 Composite+EMA
        "v2_Base": [IMP / f"predictions/base_v2_composite_ema_s{s}_selected" for s in (1234, 4321)],
        "v2_Base+HAM": [IMP / f"predictions/ham_v2_composite_ema_s{s}_selected" for s in (1234, 4321)],
        "v2_Base+DCF_orig": [IMP / "predictions/dcf_v2_composite_ema_s1234_selected"],
        "v2_Base+DCF-Res": [IMP / "predictions/dcf_res_v2_s1234_selected"],
        "v2_Base+HAM+DCF_orig": [IMP / f"predictions/ham_dcf_v2_composite_ema_s{s}_selected" for s in (1234, 4321)],
        "v2_Base+HAM+DCF-Res": [IMP / f"predictions/ham_dcf_res_v2_s{s}_selected" for s in (1234, 2026, 4321)],
        "v2_Mamba": [IMP / "predictions/mamba_v2_composite_ema_s1234_selected"],
        "v2_Mamba+DCF-Res": [IMP / "predictions/mamba_dcf_res_v2_s1234_selected"],
        # Baselines
        "EDCNN-3D": [SUP_OLD / "predictions/edcnn3d_s1234_selected"],
        "UNet-3D": [SUP_OLD / "predictions/unet3d_s1234_selected"],
        "DeepPET-3D": [IMP / "predictions/deeppet3d_s1234_selected"],
        "Ea-GAN-3D": [IMP / "predictions/eagan3d_s1234_selected"],
        "DDPM-3D": [IMP / "predictions/ddpm3d_s1234_selected"],
    }
    scored = {k: load_seed_avg_preds(v) for k, v in groups.items()}

    comparisons = [
        ("L1_50ep_Base+HAM", "L1_50ep_Base"),
        ("L1_50ep_Base+DCF", "L1_50ep_Base"),
        ("L1_50ep_Base+HAM+DCF", "L1_50ep_Base"),
        ("v2_Base+HAM", "v2_Base"),
        ("v2_Base+DCF-Res", "v2_Base"),
        ("v2_Base+HAM+DCF-Res", "v2_Base"),
        ("v2_Base+DCF-Res", "v2_Base+DCF_orig"),
        ("v2_Base+HAM+DCF-Res", "v2_Base+HAM+DCF_orig"),
        ("v2_Mamba+DCF-Res", "v2_Mamba"),
        ("v2_Base+HAM+DCF-Res", "UNet-3D"),
        ("v2_Base+HAM+DCF-Res", "DeepPET-3D"),
        ("v2_Base+HAM+DCF-Res", "Ea-GAN-3D"),
        ("v2_Base+HAM+DCF-Res", "DDPM-3D"),
        ("v2_Base+HAM+DCF-Res", "EDCNN-3D"),
    ]
    stat_rows = []
    n = len(CASES)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    for a_name, b_name in comparisons:
        for metric in ("psnr_db", "ssim", "nmse"):
            a = np.array([scored[a_name][c][metric] for c in CASES], dtype=np.float64)
            b = np.array([scored[b_name][c][metric] for c in CASES], dtype=np.float64)
            diff = a - b
            mean_d = float(diff.mean())
            sd_d = float(diff.std(ddof=1))
            se_d = sd_d / math.sqrt(n)
            ci_lo, ci_hi = mean_d - t_crit * se_d, mean_d + t_crit * se_d
            shapiro_w, shapiro_p = stats.shapiro(diff)
            t_stat, t_p = stats.ttest_rel(a, b)
            w_stat, w_p = stats.wilcoxon(diff)
            dz = mean_d / (sd_d + 1e-12)
            # Rank-biserial correlation r = 1 - 2*W / (n*(n+1)/2) signed by direction
            ranks = stats.rankdata(np.abs(diff))
            pos_sum = float(ranks[diff > 0].sum())
            neg_sum = float(ranks[diff < 0].sum())
            r_rb = (pos_sum - neg_sum) / (pos_sum + neg_sum + 1e-12)
            recommended = "paired_t" if shapiro_p >= 0.05 else "wilcoxon"
            rec_p = float(t_p) if shapiro_p >= 0.05 else float(w_p)
            improved = int((diff > 0).sum()) if metric != "nmse" else int((diff < 0).sum())
            stat_rows.append({
                "model_a": a_name,
                "model_b": b_name,
                "metric": metric,
                "mean_diff": round(mean_d, 6),
                "sd_diff": round(sd_d, 6),
                "ci95_lo": round(ci_lo, 6),
                "ci95_hi": round(ci_hi, 6),
                "shapiro_p": float(shapiro_p),
                "normal_at_0p05": bool(shapiro_p >= 0.05),
                "recommended_test": recommended,
                "recommended_p": rec_p,
                "paired_t_p": float(t_p),
                "wilcoxon_p": float(w_p),
                "cohens_dz": round(dz, 4),
                "rank_biserial_r": round(r_rb, 4),
                "improved_cases": f"{improved}/{n}",
            })
    with (RES_DIR / "P0_2_complete_stat_tests.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(stat_rows[0].keys()))
        w.writeheader()
        w.writerows(stat_rows)
    return stat_rows


# ==============================================================================
# 2. P0-1 Zero-Shot Unseen 15 PET Cohort (/8t/liudelong/data/processed_h5)
# ==============================================================================
@torch.inference_mode()
def run_p0_1_unseen15_zeroshot(device: torch.device):
    print("[2/5] Running P0-1 frozen zero-shot evaluation on 15 unseen processed_h5 PET volumes...", flush=True)
    pdir = Path("/8t/liudelong/data/processed_h5")
    metrics_mod, _ = scorer.metric_modules()

    pairs = []
    for i in range(1, 16):
        with h5py.File(pdir / f"low_dose_{i}.h5", "r") as f:
            lo = io.minmax(np.asarray(f["data"][...], dtype=np.float32))
        with h5py.File(pdir / f"standard_dose_{i}.h5", "r") as f:
            hi = io.minmax(np.asarray(f["data"][...], dtype=np.float32))
        pairs.append((f"unseen_{i:02d}", lo, hi))

    model_specs = [
        ("Low-Dose Input", None, None),
        ("EDCNN-3D", "edcnn3d", SUP_OLD / "runs/edcnn3d_s1234/training/selected.pth"),
        ("DDPM-3D", "ddpm3d", IMP / "runs/ddpm3d_s1234/training/selected.pth"),
        ("Ea-GAN-3D", "eagan3d", IMP / "runs/eagan3d_s1234/training/selected.pth"),
        ("DeepPET-3D", "deeppet3d", IMP / "runs/deeppet3d_s1234/training/selected.pth"),
        ("UNet-3D", "unet3d", SUP_OLD / "runs/unet3d_s1234/training/selected.pth"),
        ("SpachTransformer (Base)", "base", CAMPUS / "convergence_ablation_20261125/runs/pet/base/training/selected.pth"),
        ("SpachTransformer (Base v2)", "base", IMP / "runs/base_v2_composite_ema_s1234/training/selected.pth"),
        ("Base+DCF-Res (v2)", "dcf_res", IMP / "runs/dcf_res_v2_s1234/training/selected.pth"),
        ("Base+HAM (v2)", "ham", IMP / "runs/ham_v2_composite_ema_s1234/training/selected.pth"),
        ("HAM-DCF-Res (v2)", "ham_dcf_res", IMP / "runs/ham_dcf_res_v2_s1234/training/selected.pth"),
    ]

    rows = []
    t_crit = float(stats.t.ppf(0.975, df=len(pairs) - 1))
    for label, arch, ckpt in model_specs:
        model = load_trained_model(arch, ckpt, device) if arch is not None else None
        psnrs, ssims, nmses = [], [], []
        for cid, lo, hi in pairs:
            if model is None:
                pred = lo
            else:
                # lo is (128, 128, 64) HWD matching PETHalfDataset input!
                pred = tpu.infer_half(model, lo, device, tta_flip=False)
                pred = np.clip(pred, 0.0, 1.0)
            m = metrics_mod.reconstruction_metrics(pred, hi)
            psnrs.append(float(m["psnr_db"]))
            ssims.append(float(m["ssim"]))
            nmses.append(float(m["nmse"]))
        if model is not None:
            del model
            torch.cuda.empty_cache()
        p_arr, s_arr, n_arr = np.array(psnrs), np.array(ssims), np.array(nmses)
        p_se = float(p_arr.std(ddof=1)) / math.sqrt(len(pairs))
        rows.append({
            "method": label,
            "n_cases": len(pairs),
            "psnr_mean": round(float(p_arr.mean()), 4),
            "psnr_sd": round(float(p_arr.std(ddof=1)), 4),
            "psnr_ci95_lo": round(float(p_arr.mean() - t_crit * p_se), 4),
            "psnr_ci95_hi": round(float(p_arr.mean() + t_crit * p_se), 4),
            "ssim_mean": round(float(s_arr.mean()), 5),
            "ssim_sd": round(float(s_arr.std(ddof=1)), 5),
            "nmse_mean": round(float(n_arr.mean()), 5),
            "nmse_sd": round(float(n_arr.std(ddof=1)), 5),
        })
        print(f"  [UNSEEN-15] {label:28s}: PSNR={rows[-1]['psnr_mean']:.3f}±{rows[-1]['psnr_sd']:.3f} SSIM={rows[-1]['ssim_mean']:.4f} NMSE={rows[-1]['nmse_mean']:.4f}", flush=True)

    with (RES_DIR / "P0_1_unseen15_zeroshot.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


# ==============================================================================
# 3. P1-3 Complete 13-Model Complexity & Efficiency Benchmark
# ==============================================================================
def run_p1_3_efficiency(device: torch.device):
    print("[3/5] Running P1-3 complete 13-model complexity & runtime efficiency benchmark on V100...", flush=True)
    specs = [
        ("base", "Base (SpachTransformer)", IMP / "runs/base_v2_composite_ema_s1234/training/history.json"),
        ("ham", "Base+HAM", IMP / "runs/ham_v2_composite_ema_s1234/training/history.json"),
        ("dcf", "Base+DCF (orig)", IMP / "runs/dcf_v2_composite_ema_s1234/training/history.json"),
        ("ham_dcf", "Base+HAM+DCF (orig)", IMP / "runs/ham_dcf_v2_composite_ema_s1234/training/history.json"),
        ("dcf_res", "Base+DCF-Res", IMP / "runs/dcf_res_v2_s1234/training/history.json"),
        ("ham_dcf_res", "Base+HAM+DCF-Res", IMP / "runs/ham_dcf_res_v2_s1234/training/history.json"),
        ("mamba", "Mamba", IMP / "runs/mamba_v2_composite_ema_s1234/training/history.json"),
        ("mamba_dcf_res", "Mamba+DCF-Res", IMP / "runs/mamba_dcf_res_v2_s1234/training/history.json"),
        ("edcnn3d", "EDCNN-3D", None),
        ("deeppet3d", "DeepPET-3D", IMP / "runs/deeppet3d_s1234/training/history.json"),
        ("eagan3d", "Ea-GAN-3D", IMP / "runs/eagan3d_s1234/training/history.json"),
        ("ddpm3d", "DDPM-3D (DDIM-20)", IMP / "runs/ddpm3d_s1234/training/history.json"),
        ("unet3d", "UNet-3D", None),
    ]
    old_eff = {}
    if (SUP_OLD / "results/P1_3_efficiency.json").exists():
        for r in json.loads((SUP_OLD / "results/P1_3_efficiency.json").read_text())["rows"]:
            old_eff[r["arm"]] = r

    rows = []
    for arch, label, hist_p in specs:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model = tpu.build_model(arch, seed=1234, initialize_matched=False).to(device).eval()
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        # Model expects (1, 1, 128, 128, 64) HWD half-volume
        x1 = torch.randn(1, 1, 128, 128, 64, device=device, dtype=torch.float32)
        x2 = torch.randn(1, 1, 128, 128, 64, device=device, dtype=torch.float32)

        with torch.no_grad():
            with FlopCounterMode(display=False) as fc:
                if arch == "ddpm3d":
                    t0_idx = torch.zeros(1, device=device, dtype=torch.long)
                    _ = model.denoise_x0(x1, x1, t0_idx)
                    aten_half = int(fc.get_total_flops()) * model.ddim_steps
                else:
                    _ = model(x1)
                    aten_half = int(fc.get_total_flops())
        ssm_half = analytical_mamba_ssm_flops(model, x1) if arch != "ddpm3d" else 0
        flops_vol_g = (aten_half + ssm_half) * 2 / 1e9

        warmup = 3 if arch == "ddpm3d" else 8
        repeats = 10 if arch == "ddpm3d" else 25
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            for _ in range(warmup):
                _ = torch.cat([model(x1), model(x2)], dim=-1)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            tms = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                _ = torch.cat([model(x1), model(x2)], dim=-1)
                torch.cuda.synchronize()
                tms.append((time.perf_counter() - t0) * 1000.0)
            inf_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)

        # Training step peak memory
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=True, init_scale=2.0 ** 12)
        y1 = torch.randn_like(x1)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=True):
                loss = model.training_loss(x1, y1) if arch == "ddpm3d" else torch.nn.functional.l1_loss(model(x1).float(), y1.float())
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        torch.cuda.synchronize()
        tr_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)

        ep_mean, ep_sd = None, None
        if hist_p is not None and hist_p.exists():
            h = json.loads(hist_p.read_text())
            ts = [float(x["train_seconds"]) for x in h if "train_seconds" in x]
            if ts:
                ep_mean = float(np.mean(ts))
                ep_sd = float(np.std(ts, ddof=1)) if len(ts) > 1 else 0.0
        elif arch in old_eff:
            ep_mean = old_eff[arch]["time_per_epoch_s_mean"]
            ep_sd = old_eff[arch]["time_per_epoch_s_sd"]

        del opt, scaler, model, x1, x2, y1
        gc.collect()
        torch.cuda.empty_cache()

        t_arr = np.array(tms, dtype=np.float64)
        row = {
            "arch": arch,
            "method": label,
            "parameters_M": round(params / 1e6, 3),
            "flops_volume_G": round(flops_vol_g, 2),
            "infer_gpu_mem_MiB": round(inf_mib, 1),
            "train_gpu_mem_MiB": round(tr_mib, 1),
            "time_per_volume_ms_mean": round(float(t_arr.mean()), 1),
            "time_per_volume_ms_sd": round(float(t_arr.std(ddof=1)), 1),
            "time_per_epoch_s_mean": round(ep_mean, 1) if ep_mean is not None else None,
            "time_per_epoch_s_sd": round(ep_sd, 1) if ep_sd is not None else None,
        }
        rows.append(row)
        print(f"  [EFF] {label:24s} | {row['parameters_M']:6.3f}M | {row['flops_volume_G']:8.2f}G | Mem {row['infer_gpu_mem_MiB']:.0f}/{row['train_gpu_mem_MiB']:.0f} MiB | {row['time_per_volume_ms_mean']:.1f}±{row['time_per_volume_ms_sd']:.1f} ms | ep={row['time_per_epoch_s_mean']}s", flush=True)

    with (RES_DIR / "P1_3_efficiency_complete.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (RES_DIR / "P1_3_efficiency_complete.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return rows


# ==============================================================================
# 4. P2-5 Multi-Dose Robustness (DRF = 10, 20, 25, 50, 100) + Curve Plot
# ==============================================================================
@torch.inference_mode()
def run_p2_5_dose_robustness(inputs_raw: dict, targets_raw: dict, targets_norm: dict, device: torch.device):
    print("[4/5] Running P2-5 multi-dose robustness evaluation across DRF = 10, 20, 25, 50, 100...", flush=True)
    metrics_mod, _ = scorer.metric_modules()
    drfs = [10, 20, 25, 50, 100]

    # Precompute count-variance-matched input volumes for each DRF:
    # Var(I_DRF - I_full) / Var(I_100 - I_full) = (DRF - 1) / (100 - 1)
    drf_inputs = {drf: {} for drf in drfs}
    for drf in drfs:
        alpha = math.sqrt((drf - 1.0) / 99.0)
        for c in CASES:
            if drf == 100:
                raw_drf = inputs_raw[c]
            else:
                raw_drf = np.clip(targets_raw[c] + alpha * (inputs_raw[c] - targets_raw[c]), 0.0, None).astype(np.float32)
            drf_inputs[drf][c] = [io.minmax(h) for h in io.split_pet(raw_drf, "DHW")]

    eval_models = [
        ("Low-Dose Input", None, None),
        ("EDCNN-3D", "edcnn3d", SUP_OLD / "runs/edcnn3d_s1234/training/selected.pth"),
        ("DDPM-3D", "ddpm3d", IMP / "runs/ddpm3d_s1234/training/selected.pth"),
        ("Ea-GAN-3D", "eagan3d", IMP / "runs/eagan3d_s1234/training/selected.pth"),
        ("DeepPET-3D", "deeppet3d", IMP / "runs/deeppet3d_s1234/training/selected.pth"),
        ("UNet-3D", "unet3d", SUP_OLD / "runs/unet3d_s1234/training/selected.pth"),
        ("SpachTransformer (Base)", "base", IMP / "runs/base_v2_composite_ema_s1234/training/selected.pth"),
        ("Mamba+DCF-Res", "mamba_dcf_res", IMP / "runs/mamba_dcf_res_v2_s1234/training/selected.pth"),
        ("HAM-DCF-Res (Ours)", "ham_dcf_res", IMP / "runs/ham_dcf_res_v2_s4321/training/selected.pth"),
    ]

    rows = []
    for label, arch, ckpt in eval_models:
        model = load_trained_model(arch, ckpt, device) if arch is not None else None
        for drf in drfs:
            ps, ss, ns = [], [], []
            for c in CASES:
                halves = drf_inputs[drf][c]
                if model is None:
                    pred = io.merge_pet(halves, "DHW")
                else:
                    outs = [tpu.infer_half(model, h, device, tta_flip=False) for h in halves]
                    pred = io.merge_pet(outs, "DHW").astype(np.float32)
                m = metrics_mod.reconstruction_metrics(pred, targets_norm[c])
                ps.append(float(m["psnr_db"]))
                ss.append(float(m["ssim"]))
                ns.append(float(m["nmse"]))
            rows.append({
                "method": label,
                "drf": drf,
                "psnr_db": round(float(np.mean(ps)), 4),
                "psnr_sd": round(float(np.std(ps, ddof=1)), 4),
                "ssim": round(float(np.mean(ss)), 5),
                "nmse": round(float(np.mean(ns)), 5),
            })
        if model is not None:
            del model
            torch.cuda.empty_cache()
        drf100_p = [r["psnr_db"] for r in rows if r["method"] == label and r["drf"] == 100][0]
        drf20_p = [r["psnr_db"] for r in rows if r["method"] == label and r["drf"] == 20][0]
        print(f"  [DOSE] {label:24s} | DRF=20: {drf20_p:.3f} dB -> DRF=100: {drf100_p:.3f} dB", flush=True)

    with (RES_DIR / "P2_5_dose_robustness.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Plot 3-panel Dose Robustness Curves (PSNR, SSIM, NMSE vs DRF)
    plot_methods = [
        ("HAM-DCF-Res (Ours)", "#c53030", "o-", 2.4),
        ("SpachTransformer (Base)", "#dd6b20", "s--", 1.8),
        ("Mamba+DCF-Res", "#805ad5", "^-.", 1.8),
        ("UNet-3D", "#2b6cb0", "D-", 1.8),
        ("DeepPET-3D", "#2f855a", "v--", 1.6),
        ("Ea-GAN-3D", "#319795", "P:", 1.6),
        ("DDPM-3D", "#718096", "*:", 1.6),
        ("EDCNN-3D", "#4a5568", "x--", 1.5),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=240)
    specs_axes = [
        ("psnr_db", "Whole-Volume 3D PSNR (dB) ↑", "Dose Robustness: PSNR vs. DRF"),
        ("ssim", "Whole-Volume 3D SSIM ↑", "Dose Robustness: SSIM vs. DRF"),
        ("nmse", "Whole-Volume 3D NMSE ↓", "Dose Robustness: NMSE vs. DRF"),
    ]
    for ax, (mkey, ylabel, title) in zip(axes, specs_axes):
        for mlabel, color, style, lw in plot_methods:
            sub = sorted([r for r in rows if r["method"] == mlabel], key=lambda x: x["drf"])
            xs = [r["drf"] for r in sub]
            ys = [r[mkey] for r in sub]
            ax.plot(xs, ys, style, color=color, linewidth=lw, markersize=6, label=mlabel)
        ax.set_xlabel("Dose Reduction Factor (DRF)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold", fontsize=10.5)
        ax.set_xticks(drfs)
        ax.grid(True, alpha=0.28)
    axes[0].legend(fontsize=8.2, loc="lower left", frameon=True)
    fig.suptitle("Multi-Dose Robustness Across Dose Reduction Factors (DRF = 10, 20, 25, 50, 100)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "dose_robustness_curves.png", bbox_inches="tight")
    plt.close(fig)
    return rows


# ==============================================================================
# 5. P2-6 Quantitative SUV/Hotspot RC/SNR + 4 Brain ROIs (with Local SSIM!)
#    + Section 4 Attention Response Maps & DCF-Res Channel Weights & Cases
# ==============================================================================
def brain_roi_masks(gt: np.ndarray):
    fg = gt > 0.02 * float(gt.max())
    if fg.sum() < 100:
        fg = gt > 0
    vals = gt[fg]
    p40, p70, p85, p95 = np.percentile(vals, [40, 70, 85, 95])
    coords = np.argwhere(fg)
    center = coords.mean(axis=0)
    r_max = float(np.percentile(np.linalg.norm(coords - center, axis=1), 98)) + 1e-6
    zz, yy, xx = np.indices(gt.shape)
    dist = np.sqrt((zz - center[0]) ** 2 + (yy - center[1]) ** 2 + (xx - center[2]) ** 2) / r_max
    return {
        "brain_fg": fg,
        "cortex_high": fg & (gt >= p70),
        "deep_gm_mid": fg & (dist <= 0.65) & (gt >= p40) & (gt < p85),
        "white_matter_low": fg & (gt < p40),
        "hotspot_top5": fg & (gt >= p95),
    }


def run_p2_6_and_interpretability(inputs_norm: dict, targets_norm: dict, device: torch.device):
    print("[5/5] Running P2-6 full quantitative SUV/RC/ROI (with Local SSIM) + Attention Response & DCF-Res figures...", flush=True)
    masks_by_case = {c: brain_roi_masks(targets_norm[c]) for c in CASES}

    pred_groups = [
        ("Low-Dose Input", None),
        ("EDCNN-3D", [SUP_OLD / "predictions/edcnn3d_s1234_selected"]),
        ("DDPM-3D", [IMP / "predictions/ddpm3d_s1234_selected"]),
        ("Ea-GAN-3D", [IMP / "predictions/eagan3d_s1234_selected"]),
        ("DeepPET-3D", [IMP / "predictions/deeppet3d_s1234_selected"]),
        ("DiffPET (author ref)", [CAMPUS / "pet_diffpet_comparator_20261130/runs/official_36/predictions"]),
        ("Mamba (50ep)", [SUP_OLD / f"predictions/mamba_s{s}_selected" for s in (1234, 4321)]),
        ("SpachTransformer (50ep)", [SUP_OLD / f"predictions/base_s{s}_selected" for s in (1234, 2026, 4321)]),
        ("UNet-3D (50ep)", [SUP_OLD / "predictions/unet3d_s1234_selected"]),
        ("HAM-DCF (50ep L1)", [SUP_OLD / f"predictions/ham_dcf_s{s}_selected" for s in (1234, 2026, 4321)]),
        ("Mamba+DCF-Res (v2)", [IMP / "predictions/mamba_dcf_res_v2_s1234_selected"]),
        ("SpachTransformer (Base v2)", [IMP / f"predictions/base_v2_composite_ema_s{s}_selected" for s in (1234, 4321)]),
        ("Base+DCF-Res (v2)", [IMP / "predictions/dcf_res_v2_s1234_selected"]),
        ("Base+HAM (v2)", [IMP / f"predictions/ham_v2_composite_ema_s{s}_selected" for s in (1234, 4321)]),
        ("HAM-DCF-Res (v2, 3-seed)", [IMP / f"predictions/ham_dcf_res_v2_s{s}_selected" for s in (1234, 2026, 4321)]),
    ]

    quant_rows, roi_rows = [], []
    for label, pdirs in pred_groups:
        acc_q = []
        acc_r = {rn: [] for rn in ("cortex_high", "deep_gm_mid", "white_matter_low", "hotspot_top5")}
        for c in CASES:
            gt = targets_norm[c].astype(np.float64)
            pred = inputs_norm[c].astype(np.float64) if pdirs is None else np.mean([np.load(d / f"{c}.npy") for d in pdirs], axis=0).astype(np.float64)
            ms = masks_by_case[c]
            fg, top5 = ms["brain_fg"], ms["hotspot_top5"]
            diff = pred - gt
            mae_all = float(np.mean(np.abs(diff)))
            rmse_all = float(np.sqrt(np.mean(diff ** 2)))
            mae_fg = float(np.mean(np.abs(diff[fg])))
            rmse_fg = float(np.sqrt(np.mean(diff[fg] ** 2)))
            abs_rel_mean = abs(100.0 * (float(pred[fg].mean()) - float(gt[fg].mean())) / (float(gt[fg].mean()) + 1e-12))
            abs_rel_max = abs(100.0 * (float(pred[fg].max()) - float(gt[fg].max())) / (float(gt[fg].max()) + 1e-12))
            rc_top5 = float(pred[top5].mean()) / (float(gt[top5].mean()) + 1e-12)
            snr_top5 = float(pred[top5].mean()) / (float(np.std(diff[top5])) + 1e-12)
            acc_q.append((mae_all, rmse_all, mae_fg, rmse_fg, abs_rel_mean, abs_rel_max, rc_top5, snr_top5))

            _, ssim_map = structural_similarity(gt, pred, data_range=1.0, channel_axis=None, win_size=7, full=True)
            for rn in acc_r:
                m = ms[rn]
                rd = diff[m]
                rmse_r = float(np.sqrt(np.mean(rd ** 2)))
                psnr_r = float(-10.0 * math.log10(float(np.mean(rd ** 2)) + 1e-12))
                ssim_r = float(ssim_map[m].mean())
                mae_r = float(np.mean(np.abs(rd)))
                nmse_r = float(np.sum(rd ** 2) / (np.sum(gt[m] ** 2) + 1e-12))
                acc_r[rn].append((psnr_r, ssim_r, mae_r, nmse_r))

        qm = np.mean(acc_q, axis=0)
        quant_rows.append({
            "method": label,
            "whole_mae": round(float(qm[0]), 5),
            "whole_rmse": round(float(qm[1]), 5),
            "brain_fg_mae": round(float(qm[2]), 5),
            "brain_fg_rmse": round(float(qm[3]), 5),
            "abs_rel_suvmean_pct": round(float(qm[4]), 2),
            "abs_rel_suvmax_pct": round(float(qm[5]), 2),
            "top5_hotspot_rc": round(float(qm[6]), 4),
            "top5_hotspot_snr": round(float(qm[7]), 2),
        })
        r_entry = {"method": label}
        for rn, vals in acc_r.items():
            rm = np.mean(vals, axis=0)
            r_entry[f"{rn}_psnr"] = round(float(rm[0]), 3)
            r_entry[f"{rn}_ssim"] = round(float(rm[1]), 4)
            r_entry[f"{rn}_mae"] = round(float(rm[2]), 5)
            r_entry[f"{rn}_nmse"] = round(float(rm[3]), 5)
        roi_rows.append(r_entry)
        print(f"  [QUANT] {label:28s} | WholeMAE={qm[0]:.5f} RMSE={qm[1]:.5f} | SUVmaxErr={qm[5]:.2f}% | Top5-RC={qm[6]:.4f} | CortexSSIM={r_entry['cortex_high_ssim']:.4f}", flush=True)

    with (RES_DIR / "P2_6_quantitative_complete.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(quant_rows[0].keys()))
        w.writeheader()
        w.writerows(quant_rows)
    with (RES_DIR / "P2_6_roi_complete.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(roi_rows[0].keys()))
        w.writeheader()
        w.writerows(roi_rows)

    # --- Figure A: Missing Attention Response Maps (MDTA Channel Attn vs Spatial Swin vs Mamba SSM vs HAM Fused) ---
    model = load_trained_model("ham_dcf_res", IMP / "runs/ham_dcf_res_v2_s4321/training/selected.pth", device)
    captured = {}
    hooks = []

    first_ham = None
    for name, mod in model.named_modules():
        if mod.__class__.__name__ in ("HybridAttentionMamba", "HAM3d") and first_ham is None:
            first_ham = mod
            for sub_n, sub_m in mod.named_children():
                if "attn" in sub_n or "attention" in sub_n:
                    hooks.append(sub_m.register_forward_hook(lambda _m, _i, o: captured.__setitem__("mdta_attn", o.detach().float().cpu().numpy())))
                elif "mamba" in sub_n:
                    hooks.append(sub_m.register_forward_hook(lambda _m, _i, o: captured.__setitem__("mamba_ssm", o.detach().float().cpu().numpy())))
            hooks.append(mod.register_forward_hook(lambda _m, _i, o: captured.__setitem__("ham_fused", o.detach().float().cpu().numpy())))
    if hasattr(model, "swin"):
        def _swin_hook(_m, _i, o):
            tensor = o[-1] if isinstance(o, (tuple, list)) else o
            if isinstance(tensor, (tuple, list)):
                tensor = tensor[-1]
            if hasattr(tensor, "detach"):
                captured["swin_spatial"] = tensor.detach().float().cpu().numpy()
        hooks.append(model.swin.register_forward_hook(_swin_hook))

    rep_cases = [("Best Case (test30)", "test30"), ("Median Case (test14)", "test14"), ("Worst Case (test25)", "test25")]
    fig, axes = plt.subplots(3, 6, figsize=(15.5, 7.8), dpi=220)
    col_titles = ["Low-Dose Input", "Full-Dose GT", "MDTA Attention\nResponse", "Spatial Swin\nAttention Map", "Mamba SSM\nBranch Response", "HAM Fused\nFeature Energy"]

    def norm2d(sl):
        lo, hi = np.percentile(sl, 2), np.percentile(sl, 99.5)
        return np.clip((sl - lo) / (hi - lo + 1e-8), 0.0, 1.0)

    for row_idx, (rtitle, cid) in enumerate(rep_cases):
        in_vol = inputs_norm[cid]   # DHW (128, 128, 128)
        gt_vol = targets_norm[cid]  # DHW (128, 128, 128)
        # Pick the axial slice in first half [16..56] with highest cortical foreground activity
        z_best = int(16 + np.argmax(gt_vol[16:56].mean(axis=(1, 2))))
        h0 = np.moveaxis(in_vol[:64], 0, -1)  # HWD (128, 128, 64)
        captured.clear()
        with torch.inference_mode():
            _ = model(torch.from_numpy(np.ascontiguousarray(h0[None, None], dtype=np.float32)).to(device))

        # Extract L2 feature response energy across channels at axial slice z_best
        def feat_slice(key, target_hw=(128, 128)):
            arr = captured.get(key)
            if arr is None:
                return np.zeros(target_hw, dtype=np.float32)
            if arr.ndim == 3:
                # Mamba output may be (B, L, C) -> reshape to (C, 128, 128, 64)
                b, l, c = arr.shape
                arr = arr[0].T.reshape(c, 128, 128, 64)
            else:
                arr = arr[0]  # (C, H, W, D)
            energy = np.sqrt(np.mean(arr ** 2, axis=0))  # (H_f, W_f, D_f)
            zf = min(int(round(z_best * energy.shape[2] / 64.0)), energy.shape[2] - 1)
            sl = energy[:, :, zf]
            if sl.shape != target_hw:
                t_sl = torch.from_numpy(sl[None, None].astype(np.float32))
                sl = torch.nn.functional.interpolate(t_sl, size=target_hw, mode="bilinear", align_corners=False)[0, 0].numpy()
            return norm2d(sl)

        panels = [
            (norm2d(in_vol[z_best]), "hot"),
            (norm2d(gt_vol[z_best]), "hot"),
            (feat_slice("mdta_attn"), "magma"),
            (feat_slice("swin_spatial"), "magma"),
            (feat_slice("mamba_ssm"), "viridis"),
            (feat_slice("ham_fused"), "inferno"),
        ]
        for col_idx, (img2d, cmap) in enumerate(panels):
            ax = axes[row_idx, col_idx]
            ax.imshow(img2d, cmap=cmap)
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=9.8, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(f"{rtitle}\n(slice z={z_best})", fontsize=9.5, fontweight="bold")

    for h in hooks:
        h.remove()
    fig.suptitle("HAM Attention & Mamba Branch Spatial Response Maps on Representative 3D Brain PET Cases", fontweight="bold", fontsize=12, y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "attention_response_maps.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure B: DCF-Res Effective Residual Channel Scales 1 + gamma*(2w - 1) ---
    dcf_scales = {}
    dcf_hooks = []
    for name in ("down1_2", "down2_3", "down3_4", "up4_3", "up3_2", "up2_1"):
        mod = getattr(model, name).mod
        dcf_scales[name] = []
        def make_dh(k, m_ref):
            def dh(_m, inp, _out):
                x_in = inp[0]
                with torch.no_grad():
                    w = m_ref.fc(x_in.mean(dim=(2, 3, 4))).view(x_in.shape[0], x_in.shape[1])
                    g = m_ref.gamma.view(1, -1)
                    sc = (1.0 + g * (2.0 * w - 1.0)).float().cpu().numpy().reshape(-1)
                dcf_scales[k].append(sc)
            return dh
        dcf_hooks.append(mod.register_forward_hook(make_dh(name, mod)))

    with torch.inference_mode():
        for c in CASES:
            for half in io.split_pet(inputs_norm[c], "DHW"):
                _ = model(torch.from_numpy(np.ascontiguousarray(half[None, None], dtype=np.float32)).to(device))
    for h in dcf_hooks:
        h.remove()
    del model
    torch.cuda.empty_cache()

    fig, axes = plt.subplots(2, 3, figsize=(12.6, 6.2), dpi=200)
    for ax, k in zip(axes.ravel(), ("down1_2", "down2_3", "down3_4", "up4_3", "up3_2", "up2_1")):
        mat = np.stack(dcf_scales[k], axis=0)
        ch_mean = mat.mean(axis=0)
        ch_sd = float(ch_mean.std())
        ax.bar(np.arange(len(ch_mean)), ch_mean - 1.0, bottom=1.0, color="#2b6cb0" if "down" in k else "#c53030", alpha=0.86, width=0.82)
        ax.axhline(1.0, color="black", linestyle="--", linewidth=0.9)
        ax.set_title(f"{k} (C={len(ch_mean)}, sd={ch_sd:.3f})", fontsize=9.8, fontweight="bold")
        ax.set_ylim(0.70, 1.30)
        ax.set_xlabel("Channel Index")
        ax.set_ylabel("Scale $1 + \\gamma(2w - 1)$")
        ax.grid(True, alpha=0.25)
    fig.suptitle("DCF-Res Residual Channel Recalibration Scales Around Identity (1.0) Across 36 Test Volumes", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "dcf_res_channel_weights.png", bbox_inches="tight")
    plt.close(fig)

    print("Saved attention_response_maps.png and dcf_res_channel_weights.png", flush=True)
    return quant_rows, roi_rows


def main():
    t0 = time.time()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, inputs_raw, targets_raw, inputs_norm, targets_norm = load_official_36_pairs()
    stat_rows = compute_paired_stats_table(targets_norm)
    unseen_rows = run_p0_1_unseen15_zeroshot(device)
    eff_rows = run_p1_3_efficiency(device)
    dose_rows = run_p2_5_dose_robustness(inputs_raw, targets_raw, targets_norm, device)
    quant_rows, roi_rows = run_p2_6_and_interpretability(inputs_norm, targets_norm, device)

    summary = {
        "complete": True,
        "elapsed_seconds": round(time.time() - t0, 2),
        "p0_1_unseen15_zeroshot": unseen_rows,
        "p0_2_paired_stat_tests_count": len(stat_rows),
        "p1_3_efficiency": eff_rows,
        "p2_5_dose_robustness": dose_rows,
        "p2_6_quantitative": quant_rows,
        "p2_6_roi": roi_rows,
    }
    (RES_DIR / "PDF_SUPPLEMENT_COMPLETE.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL 5 SUPPLEMENT SECTIONS COMPLETED in {summary['elapsed_seconds']}s!", flush=True)


if __name__ == "__main__":
    main()
