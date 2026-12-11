"""P2-6 + Interpretability: MAE/RMSE/SUVmean/SUVmax/RC, Brain ROI metrics, Best/Median/Worst cases, HAM gates & DCF weights."""
import csv
import json
import math
import sys
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import structural_similarity
import torch

CAMPUS = Path("/8t/sunjingzheng/hamdcf_rebuild_20261106")
OUT = CAMPUS / "pet_paper_supplement_20261208"
ARCHIVE = CAMPUS / "pet_table5_ablation_20261124"
sys.path[:0] = [str(OUT), str(ARCHIVE)]

import improved_pipeline as io
import score_table as scorer
from train_151_arm import build_cfg, build_net
from eval_36_and_stats import MODEL_REGISTRY, ARM_LABELS, CASES

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})


def brain_roi_masks(gt: np.ndarray):
    fg = gt > 0.02 * float(gt.max())
    if fg.sum() < 100:
        fg = gt > 0
    vals = gt[fg]
    p40, p70, p85, p95 = np.percentile(vals, [40, 70, 85, 95])

    coords = np.argwhere(fg)
    center = coords.mean(axis=0)
    radii_pts = np.linalg.norm(coords - center, axis=1)
    r_max = float(np.percentile(radii_pts, 98)) + 1e-6
    zz, yy, xx = np.indices(gt.shape)
    dist = np.sqrt((zz - center[0]) ** 2 + (yy - center[1]) ** 2 + (xx - center[2]) ** 2) / r_max

    cortex_high = fg & (gt >= p70)
    deep_gm_mid = fg & (dist <= 0.65) & (gt >= p40) & (gt < p85)
    white_matter_low = fg & (gt < p40)
    hotspot_top5 = fg & (gt >= p95)
    return {
        "brain_fg": fg,
        "cortex_high": cortex_high,
        "deep_gm_mid": deep_gm_mid,
        "white_matter_low": white_matter_low,
        "hotspot_top5": hotspot_top5,
    }


def compute_quant_metrics(pred: np.ndarray, gt: np.ndarray, masks: dict):
    pred64 = np.asarray(pred, dtype=np.float64)
    gt64 = np.asarray(gt, dtype=np.float64)
    fg = masks["brain_fg"]
    top5 = masks["hotspot_top5"]

    diff_all = pred64 - gt64
    diff_fg = diff_all[fg]

    mae_all = float(np.mean(np.abs(diff_all)))
    rmse_all = float(np.sqrt(np.mean(diff_all ** 2)))
    mae_fg = float(np.mean(np.abs(diff_fg)))
    rmse_fg = float(np.sqrt(np.mean(diff_fg ** 2)))

    gt_suv_mean = float(gt64[fg].mean())
    pr_suv_mean = float(pred64[fg].mean())
    gt_suv_max = float(gt64[fg].max())
    pr_suv_max = float(pred64[fg].max())
    gt_top5_mean = float(gt64[top5].mean())
    pr_top5_mean = float(pred64[top5].mean())

    rel_bias_suvmean = 100.0 * (pr_suv_mean - gt_suv_mean) / (gt_suv_mean + 1e-12)
    abs_rel_suvmean = abs(rel_bias_suvmean)
    rel_bias_suvmax = 100.0 * (pr_suv_max - gt_suv_max) / (gt_suv_max + 1e-12)
    abs_rel_suvmax = abs(rel_bias_suvmax)
    hotspot_rc = pr_top5_mean / (gt_top5_mean + 1e-12)

    dr = float(gt64.max() - gt64.min())
    _, ssim_map = structural_similarity(gt64, pred64, data_range=dr if dr > 0 else 1.0, full=True)

    roi_metrics = {}
    for rname in ("cortex_high", "deep_gm_mid", "white_matter_low"):
        m = masks[rname]
        if m.sum() == 0:
            continue
        r_diff = pred64[m] - gt64[m]
        r_mse = float(np.mean(r_diff ** 2))
        r_mae = float(np.mean(np.abs(r_diff)))
        r_rmse = float(math.sqrt(r_mse))
        r_nmse = float(np.sum(r_diff ** 2) / (np.sum(gt64[m] ** 2) + 1e-12))
        r_psnr = float(10.0 * math.log10(((dr if dr > 0 else 1.0) ** 2) / (r_mse + 1e-12)))
        r_ssim = float(ssim_map[m].mean())
        r_rel_bias = 100.0 * (float(pred64[m].mean()) - float(gt64[m].mean())) / (float(gt64[m].mean()) + 1e-12)
        roi_metrics[rname] = {
            "psnr_db": r_psnr,
            "ssim_local": r_ssim,
            "mae": r_mae,
            "rmse": r_rmse,
            "nmse": r_nmse,
            "rel_bias_pct": r_rel_bias,
        }

    return {
        "mae_all": mae_all,
        "rmse_all": rmse_all,
        "mae_fg": mae_fg,
        "rmse_fg": rmse_fg,
        "rel_bias_suvmean_pct": rel_bias_suvmean,
        "abs_rel_suvmean_pct": abs_rel_suvmean,
        "rel_bias_suvmax_pct": rel_bias_suvmax,
        "abs_rel_suvmax_pct": abs_rel_suvmax,
        "hotspot_top5_rc": hotspot_rc,
        "rois": roi_metrics,
    }


def analyze_interpretability(inventory):
    ham_gate_records = []
    for arm in ("ham", "ham_dcf"):
        for reg_arm, seed, train_dir in MODEL_REGISTRY:
            if reg_arm != arm:
                continue
            ckpt = train_dir / "selected.pth"
            if not ckpt.exists():
                continue
            state = torch.load(ckpt, map_location="cpu", weights_only=False)
            sd = state["model"] if isinstance(state, dict) and "model" in state else state
            for k, v in sorted(sd.items()):
                if "gate" in k and not k.endswith(("gate_weight", "gate_bias")):
                    alpha = float(v.float().mean().item())
                    g = float(torch.sigmoid(v.float()).mean().item())
                    ham_gate_records.append({
                        "arm": arm,
                        "seed": seed,
                        "layer": k,
                        "alpha": alpha,
                        "gate_g": g,
                    })

    if ham_gate_records:
        layers = []
        for r in ham_gate_records:
            if r["layer"] not in layers:
                layers.append(r["layer"])
        short_labels = [
            l.replace("encoder_level", "EncL").replace("decoder_level", "DecL")
             .replace("latent", "Lat").replace("refinement", "Ref")
             .replace(".0.attn.gate", "").replace(".attn.gate", "")
            for l in layers
        ]
        fig, ax = plt.subplots(figsize=(9, 4.2), dpi=180)
        x = np.arange(len(layers))
        width = 0.36
        for idx, (arm, color, label) in enumerate([("ham", "#2b6cb0", "Base+HAM"), ("ham_dcf", "#c53030", "Base+HAM+DCF")]):
            means, sds = [], []
            for l in layers:
                vals = [r["gate_g"] for r in ham_gate_records if r["arm"] == arm and r["layer"] == l]
                means.append(np.mean(vals) if vals else np.nan)
                sds.append(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
            ax.bar(x + (idx - 0.5) * width, means, width, yerr=sds, capsize=3, label=label, color=color, alpha=0.88)
        ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="Init (0.5)")
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, rotation=25, ha="right")
        ax.set_ylabel("Learnable Gate $g_\\ell = \\sigma(\\alpha_\\ell)$ (Attention Weight)")
        ax.set_title("HAM Layer-Specific Learnable Gated Fusion Weights Across 3 Seeds")
        ax.set_ylim(0.0, 1.0)
        ax.legend(frameon=True)
        fig.tight_layout()
        fig.savefig(OUT / "figures/ham_gate_weights.png")
        plt.close(fig)

    dcf_summary = {}
    ham_dcf_dir = None
    for arm, seed, d in MODEL_REGISTRY:
        if arm == "ham_dcf" and seed == 1234 and (d / "selected.pth").exists():
            ham_dcf_dir = d
            break

    if ham_dcf_dir is not None and torch.cuda.is_available():
        cfg = build_cfg("ham_dcf", 1234)
        model = build_net("ham_dcf", cfg, initialize=False)
        state = torch.load(ham_dcf_dir / "selected.pth", map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"] if "model" in state else state, strict=True)
        model = model.cuda().eval()

        dcf_weights = {}
        hooks = []
        seen_sigmoids = set()
        for name, mod in model.named_modules():
            if name in ("down1_2", "down2_3", "down3_4", "up4_3", "up3_2", "up2_1"):
                for _, sub_mod in mod.named_modules():
                    if isinstance(sub_mod, torch.nn.Sigmoid) and id(sub_mod) not in seen_sigmoids:
                        seen_sigmoids.add(id(sub_mod))
                        key = f"{name}"
                        dcf_weights[key] = []
                        def make_h(k):
                            def h(_m, _inp, out):
                                dcf_weights[k].append(out.detach().float().cpu().numpy().reshape(-1))
                            return h
                        hooks.append(sub_mod.register_forward_hook(make_h(key)))
                        break

        for row in inventory:
            path = CAMPUS / "data/pet" / row["input"]["name"]
            with h5py.File(path, "r") as f:
                raw = np.asarray(f[row["input"]["key"]][...], dtype=np.float32)
            for half in io.split_pet(raw, "DHW"):
                h_norm = io.minmax(half)
                with torch.inference_mode():
                    _ = model(torch.from_numpy(np.ascontiguousarray(h_norm[None, None], dtype=np.float32)).cuda())

        for h in hooks:
            h.remove()
        del model
        torch.cuda.empty_cache()

        for k, arrs in dcf_weights.items():
            mat = np.stack(arrs, axis=0)
            dcf_summary[k] = {
                "num_channels": int(mat.shape[1]),
                "mean_weight": float(mat.mean()),
                "std_across_channels": float(mat.mean(axis=0).std()),
                "mean_std_across_samples": float(mat.std(axis=0).mean()),
                "min_channel_mean": float(mat.mean(axis=0).min()),
                "max_channel_mean": float(mat.mean(axis=0).max()),
                "per_channel_mean": [round(float(v), 4) for v in mat.mean(axis=0)],
            }

        if dcf_summary:
            n_plots = len(dcf_summary)
            nrows = 2 if n_plots > 3 else 1
            ncols = min(3, n_plots)
            fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.0 * nrows), dpi=180)
            axes_arr = np.atleast_1d(axes).ravel()
            for ax, (k, info) in zip(axes_arr, sorted(dcf_summary.items())):
                vals = np.array(info["per_channel_mean"])
                ax.bar(np.arange(len(vals)), vals, color="#2f855a", alpha=0.85, width=0.8)
                ax.set_title(f"{k} (C={info['num_channels']})\nmean={info['mean_weight']:.3f}, ch_sd={info['std_across_channels']:.3f}")
                ax.set_ylim(0, 1)
                ax.set_xlabel("Channel Index")
                ax.set_ylabel("Mean Weight")
            for ax in axes_arr[n_plots:]:
                ax.axis("off")
            fig.suptitle("DCF Sample-Adaptive Channel Recalibration Weights Across 36 Test PET Volumes", y=1.02)
            fig.tight_layout()
            fig.savefig(OUT / "figures/dcf_channel_weights.png", bbox_inches="tight")
            plt.close(fig)

    return ham_gate_records, dcf_summary


def plot_best_median_worst(inventory, targets, ham_dcf_case_psnr):
    ordered = sorted(ham_dcf_case_psnr.items(), key=lambda kv: kv[1])
    selected_cases = [
        ("Worst", ordered[0][0], ordered[0][1]),
        ("Median", ordered[len(ordered) // 2][0], ordered[len(ordered) // 2][1]),
        ("Best", ordered[-1][0], ordered[-1][1]),
    ]
    inv_map = {r["case"]: r for r in inventory}

    methods = [
        ("LPET", None),
        ("UNet-3D", OUT / "predictions/unet3d_s1234_selected"),
        ("EDCNN-3D", OUT / "predictions/edcnn3d_s1234_selected"),
        ("Base", OUT / "predictions/base_s1234_selected"),
        ("HAM-DCF", OUT / "predictions/ham_dcf_s1234_selected"),
        ("SPET (GT)", None),
    ]
    avail_methods = [(lbl, p) for lbl, p in methods if p is None or p.exists()]
    ncols = len(avail_methods)
    fig, axes = plt.subplots(len(selected_cases) * 2, ncols, figsize=(ncols * 2.5, len(selected_cases) * 4.4), dpi=180)

    case_report = []
    for ci, (tag, case, psnr_val) in enumerate(selected_cases):
        gt = targets[case]
        with h5py.File(CAMPUS / "data/pet" / inv_map[case]["input"]["name"], "r") as f:
            raw_lp = np.asarray(f[inv_map[case]["input"]["key"]][...], dtype=np.float32)
        lp = io.merge_pet([io.minmax(h) for h in io.split_pet(raw_lp, "DHW")], "DHW")
        z = int(np.argmax(gt.sum(axis=(1, 2))))
        gt_sl = gt[z]

        row_img = ci * 2
        row_err = ci * 2 + 1
        err_vmax = 0.25

        for mi, (lbl, pdir) in enumerate(avail_methods):
            if lbl == "LPET":
                img = lp[z]
            elif lbl == "SPET (GT)":
                img = gt_sl
            else:
                img = np.load(pdir / f"{case}.npy")[z]

            ax_i = axes[row_img, mi]
            ax_i.imshow(np.clip(img, 0, 1), cmap="gray", vmin=0, vmax=1)
            ax_i.axis("off")
            if ci == 0:
                ax_i.set_title(lbl, fontsize=11, fontweight="bold")
            if mi == 0:
                ax_i.text(-0.08, 0.5, f"{tag}\n{case}\n(z={z})", transform=ax_i.transAxes,
                          va="center", ha="right", fontsize=10, fontweight="bold")

            ax_e = axes[row_err, mi]
            if lbl == "SPET (GT)":
                ax_e.axis("off")
            else:
                err = np.abs(img - gt_sl)
                ax_e.imshow(err, cmap="jet", vmin=0, vmax=err_vmax)
                ax_e.axis("off")
                if mi == 0:
                    ax_e.text(-0.08, 0.5, "|Error|", transform=ax_e.transAxes,
                              va="center", ha="right", fontsize=9)

        case_report.append({"category": tag, "case": case, "axial_slice_z": z, "ham_dcf_archived_psnr": psnr_val})

    fig.suptitle("Representative Case Analysis: Worst, Median, and Best Test Cases (Unified Single-Model Protocol)", y=0.995, fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "figures/best_median_worst_cases.png", bbox_inches="tight")
    plt.close(fig)
    return case_report


def main():
    inventory = scorer.official_inventory()
    targets = {row["case"]: scorer.normalized_reference(row["target"]) for row in inventory}
    masks_by_case = {c: brain_roi_masks(targets[c]) for c in CASES}

    arm_runs = {}
    for arm, seed, _ in MODEL_REGISTRY:
        pdir = OUT / "predictions" / f"{arm}_s{seed}_selected"
        if pdir.exists() and all((pdir / f"{c}.npy").exists() for c in CASES):
            arm_runs.setdefault(arm, []).append((seed, pdir))

    quant_rows = []
    roi_rows = []
    full_quant = {}

    for arm, runs in arm_runs.items():
        print(f"Analyzing P2-6 quantitative & ROI metrics for {arm} ({len(runs)} seeds)...", flush=True)
        seed_metrics = {}
        for seed, pdir in runs:
            per_case = {}
            for c in CASES:
                pred = np.load(pdir / f"{c}.npy")
                per_case[c] = compute_quant_metrics(pred, targets[c], masks_by_case[c])
            seed_metrics[seed] = per_case

        scalar_keys = [
            "mae_all", "rmse_all", "mae_fg", "rmse_fg",
            "rel_bias_suvmean_pct", "abs_rel_suvmean_pct",
            "rel_bias_suvmax_pct", "abs_rel_suvmax_pct", "hotspot_top5_rc",
        ]
        agg = {"label": ARM_LABELS[arm], "seeds": [s for s, _ in runs], "global": {}, "rois": {}}
        qrow = {"arm": arm, "method": ARM_LABELS[arm], "n_seeds": len(runs)}
        for k in scalar_keys:
            s_vals = [float(np.mean([seed_metrics[s][c][k] for c in CASES])) for s, _ in runs]
            m = float(np.mean(s_vals))
            sd = float(np.std(s_vals, ddof=1)) if len(s_vals) > 1 else 0.0
            agg["global"][k] = {"mean": m, "sd": sd}
            qrow[f"{k}_mean"] = round(m, 5)
            qrow[f"{k}_sd"] = round(sd, 5)
        quant_rows.append(qrow)

        for rname in ("cortex_high", "deep_gm_mid", "white_matter_low"):
            agg["rois"][rname] = {}
            rrow = {"arm": arm, "method": ARM_LABELS[arm], "roi": rname, "n_seeds": len(runs)}
            for rk in ("psnr_db", "ssim_local", "mae", "rmse", "nmse", "rel_bias_pct"):
                s_vals = [float(np.mean([seed_metrics[s][c]["rois"][rname][rk] for c in CASES])) for s, _ in runs]
                m = float(np.mean(s_vals))
                sd = float(np.std(s_vals, ddof=1)) if len(s_vals) > 1 else 0.0
                agg["rois"][rname][rk] = {"mean": m, "sd": sd}
                rrow[f"{rk}_mean"] = round(m, 5)
                rrow[f"{rk}_sd"] = round(sd, 5)
            roi_rows.append(rrow)

        full_quant[arm] = agg

    case_report = []
    ham_cache = OUT / "results/cache/ham_dcf_s1234_selected.json"
    if ham_cache.exists():
        hd = json.loads(ham_cache.read_text())
        ham_psnr = {c: hd["rows"][c]["archived"]["psnr_db"] for c in CASES}
        case_report = plot_best_median_worst(inventory, targets, ham_psnr)

    ham_gates, dcf_summary = analyze_interpretability(inventory)

    out_json = OUT / "results/P2_6_quant_roi_interp.json"
    out_json.write_text(json.dumps({
        "normalization_note": "Volumes are preprocessed UDPET 2022 [0,1] normalized intensities per axial half; SUVmean/SUVmax metrics represent normalized intensity proxy relative bias/error.",
        "quantitative_and_roi": full_quant,
        "representative_cases": case_report,
        "ham_gate_weights": ham_gates,
        "dcf_channel_weights": dcf_summary,
    }, indent=2) + "\n", encoding="utf-8")

    def write_csv(path, rows):
        if not rows:
            return
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    write_csv(OUT / "results/P2_6_quantitative_metrics.csv", quant_rows)
    write_csv(OUT / "results/P2_6_roi_metrics.csv", roi_rows)
    write_csv(OUT / "results/P2_6_ham_gates.csv", ham_gates)
    print(f"SAVED {out_json} and P2-6 CSV/PNG outputs.", flush=True)


if __name__ == "__main__":
    main()
