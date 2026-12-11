"""Unified Whole-Volume 3D PET Evaluation Script (Paper Primary Protocol).

Runs the exact paper whole-volume 3D evaluation function (`reconstruction_metrics`,
data_range=1.0, win_size=7, channel_axis=None, independent-half min-max target)
across ALL sealed 36-case PET predictions on the campus server:
  - Track A: Shared full workflow (170/36) -> completes Table 6 & Table 7 whole-volume cells
  - Track B: Pure end-to-end single-model multi-seed (151/17/36, no refinement)
  - Baselines: Low-dose input, Gaussian-3D, EDCNN-3D, UNet-3D, DiffPET, Mamba, Mamba+DCF
"""
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
from scipy import ndimage, stats

ROOT = Path("/8t/sunjingzheng/hamdcf_rebuild_20261106")
ARCHIVE = ROOT / "pet_table5_ablation_20261124"
OTHER = ROOT / "pet_other_ablation_20261125"
SUP = ROOT / "pet_paper_supplement_20261208"
OUT = ROOT / "pet_unified_whole_volume_20261211"

sys.path[:0] = [str(ARCHIVE), str(SUP)]
import improved_pipeline as io
import score_table as scorer
import eval_36_and_stats as e36

CASES = scorer.CASES  # test1..test36
KEYS = ("psnr_db", "ssim", "nmse")

# Global targets loaded once per worker
_TARGETS = None
_METRICS_MOD = None


def _init_worker():
    global _TARGETS, _METRICS_MOD
    _METRICS_MOD, _ = scorer.metric_modules()
    inv = scorer.official_inventory()
    _TARGETS = {}
    for row in inv:
        path = ROOT / "data/pet" / row["target"]["name"]
        with h5py.File(path, "r") as f:
            raw = np.asarray(f[row["target"]["key"]][...], dtype=np.float32)
        halves = [io.minmax(h) for h in io.split_pet(raw, "DHW")]
        _TARGETS[row["case"]] = io.volume(io.merge_pet(halves, "DHW"), "target")


def _score_one_dir(item):
    key, label, track, pred_dir_str = item
    pred_dir = Path(pred_dir_str)
    per_case = {}
    sym_idx = None
    exp0 = pred_dir.parent / "EXPORT_0.json"
    if exp0.exists():
        e0 = json.loads(exp0.read_text())
        for field in ("candidates", "order", "methods", "variants"):
            if isinstance(e0.get(field), list) and "symmetric" in e0[field]:
                sym_idx = e0[field].index("symmetric")
                break
        if sym_idx is None:
            t1 = e0.get("outputs", {}).get("test1", {})
            for field in ("candidates", "order", "methods", "channels", "variants"):
                if isinstance(t1.get(field), list) and "symmetric" in t1[field]:
                    sym_idx = t1[field].index("symmetric")
                    break
    for c in CASES:
        pred = np.load(pred_dir / f"{c}.npy")
        if pred.ndim == 4:
            idx = sym_idx if sym_idx is not None else 2
            pred = pred[idx]
        gt = _TARGETS[c]
        m = _METRICS_MOD.reconstruction_metrics(pred, gt)
        per_case[c] = {k: float(m[k]) for k in KEYS}
    summary = {k: float(np.mean([per_case[c][k] for c in CASES])) for k in KEYS}
    std_case = {k: float(np.std([per_case[c][k] for c in CASES], ddof=1)) for k in KEYS}
    return {
        "key": key,
        "label": label,
        "track": track,
        "pred_dir": pred_dir_str,
        "summary": summary,
        "case_sd": std_case,
        "per_case": per_case,
    }


def _score_input_baselines():
    metrics_mod, _ = scorer.metric_modules()
    inv = scorer.official_inventory()
    raw_cases, gauss_cases = {}, {}
    for row in inv:
        c = row["case"]
        with h5py.File(ROOT / "data/pet" / row["target"]["name"], "r") as f:
            gt_raw = np.asarray(f[row["target"]["key"]][...], dtype=np.float32)
        gt = io.volume(io.merge_pet([io.minmax(h) for h in io.split_pet(gt_raw, "DHW")], "DHW"), "target")
        with h5py.File(ROOT / "data/pet" / row["input"]["name"], "r") as f:
            in_raw = np.asarray(f[row["input"]["key"]][...], dtype=np.float32)
        in_norm = io.volume(io.merge_pet([io.minmax(h) for h in io.split_pet(in_raw, "DHW")], "DHW"), "input")
        g_vol = ndimage.gaussian_filter(in_norm, sigma=1.0).astype(np.float32)
        m_in = metrics_mod.reconstruction_metrics(in_norm, gt)
        m_g = metrics_mod.reconstruction_metrics(g_vol, gt)
        raw_cases[c] = {k: float(m_in[k]) for k in KEYS}
        gauss_cases[c] = {k: float(m_g[k]) for k in KEYS}

    out = []
    for key, label, pc in [
        ("baseline_lowdose_input", "Low-Dose Input", raw_cases),
        ("baseline_gaussian3d_s1", "Gaussian-3D (sigma=1.0)", gauss_cases),
    ]:
        out.append({
            "key": key,
            "label": label,
            "track": "reference_baseline",
            "pred_dir": "computed_on_the_fly_from_official_inventory",
            "summary": {k: float(np.mean([pc[c][k] for c in CASES])) for k in KEYS},
            "case_sd": {k: float(np.std([pc[c][k] for c in CASES], ddof=1)) for k in KEYS},
            "per_case": pc,
        })
    return out


def paired_stats(cases_a, cases_b):
    out = {}
    for k in KEYS:
        a = np.array([cases_a[c][k] for c in CASES], dtype=np.float64)
        b = np.array([cases_b[c][k] for c in CASES], dtype=np.float64)
        diff = a - b
        t_stat, t_p = stats.ttest_rel(a, b)
        try:
            w_stat, w_p = stats.wilcoxon(diff)
        except Exception:
            w_stat, w_p = float("nan"), float("nan")
        better = int(np.sum(diff > 0)) if k != "nmse" else int(np.sum(diff < 0))
        out[k] = {
            "mean_diff": float(np.mean(diff)),
            "sd_diff": float(np.std(diff, ddof=1)),
            "paired_t_p": float(t_p),
            "wilcoxon_p": float(w_p),
            "improved_cases": better,
            "total_cases": len(CASES),
        }
    return out


def extract_ptt_ptb():
    target_val_psnr = 25.472644588153077
    per_run = {}
    by_arm = {}
    for arm, seed, tdir in e36.MODEL_REGISTRY:
        eps = sorted(tdir.glob("epoch*.json"), key=lambda x: int(x.stem.replace("epoch", "")))
        best_ep, best_psnr, hit_ep = None, -1.0, None
        for f in eps:
            d = json.loads(f.read_text())
            ep = int(d["epoch"])
            psnr = float(d["validation"]["summary"]["psnr_db"])
            if psnr > best_psnr:
                best_psnr, best_ep = psnr, ep
            if hit_ep is None and psnr >= target_val_psnr:
                hit_ep = ep
        per_run[f"{arm}_s{seed}"] = {
            "arm": arm,
            "seed": seed,
            "epochs": len(eps),
            "ptt_epoch": best_ep,
            "peak_val_psnr_db": best_psnr,
            "ptb_epoch": hit_ep,
        }
        by_arm.setdefault(arm, []).append(per_run[f"{arm}_s{seed}"])
    arm_summary = {}
    for arm, items in by_arm.items():
        ptts = [x["ptt_epoch"] for x in items]
        ptbs = [x["ptb_epoch"] for x in items if x["ptb_epoch"] is not None]
        arm_summary[arm] = {
            "n_seeds": len(items),
            "seeds": [x["seed"] for x in items],
            "ptt_mean": float(np.mean(ptts)),
            "ptt_sd": float(np.std(ptts, ddof=1)) if len(ptts) > 1 else 0.0,
            "ptt_list": ptts,
            "ptb_mean": float(np.mean(ptbs)) if ptbs else None,
            "ptb_list": [x["ptb_epoch"] for x in items],
        }
    return per_run, arm_summary


def main():
    t0 = time.time()
    jobs = [
        # Track A: Shared Full Workflow (170/36, reproduces User Image 3 & fills pending cells)
        ("shared_wf_base", "Base", "shared_full_workflow_170_36", str(ARCHIVE / "runs/base/improved/predictions")),
        ("shared_wf_ham", "Base+HAM", "shared_full_workflow_170_36", str(ARCHIVE / "runs/ham/improved/predictions")),
        ("shared_wf_dcf", "Base+DCF", "shared_full_workflow_170_36", str(ARCHIVE / "runs/dcf/improved/predictions")),
        ("shared_wf_ham_dcf", "Base+HAM+DCF", "shared_full_workflow_170_36", str(ROOT / "pet_rebuilt_native_ab_20261110/run/atlas_overlap_confirm/official_36/predictions")),
        ("shared_wf_mamba", "Mamba", "shared_full_workflow_170_36", str(OTHER / "runs/mamba/improved/predictions")),
        ("shared_wf_mamba_dcf", "Mamba+DCF", "shared_full_workflow_170_36", str(OTHER / "runs/mamba_dcf/improved/predictions")),
        # DiffPET external comparator (author native)
        ("comparator_diffpet", "DiffPET (author native)", "external_comparator", str(ROOT / "pet_diffpet_comparator_20261130/runs/official_36/predictions")),
    ]
    # Track B: All 18 pure end-to-end single-model runs (151/17/36, Val-selected)
    for arm, seed, _ in e36.MODEL_REGISTRY:
        pdir = SUP / "predictions" / f"{arm}_s{seed}_selected"
        if pdir.exists():
            jobs.append((f"single_151_{arm}_s{seed}_selected", f"{e36.ARM_LABELS[arm]} (s{seed})", "single_model_151_17_36_selected", str(pdir)))

    print(f"Scoring {len(jobs)} prediction directories + 2 input baselines on 36 official cases using 4 CPU workers...", flush=True)
    results = _score_input_baselines()
    with ProcessPoolExecutor(max_workers=4, initializer=_init_worker) as ex:
        for res in ex.map(_score_one_dir, jobs):
            s = res["summary"]
            print(f"  [OK] {res['key']:36s} | PSNR={s['psnr_db']:.6f} SSIM={s['ssim']:.6f} NMSE={s['nmse']:.6f}", flush=True)
            results.append(res)

    by_key = {r["key"]: r for r in results}

    # Aggregate Track B (single_model_151_17_36_selected) across seeds per arm
    ptt_runs, ptt_by_arm = extract_ptt_ptb()
    single_arm_agg = {}
    arm_order = ["edcnn3d", "mamba", "base", "mamba_dcf", "ham", "unet3d", "dcf", "ham_dcf"]
    for arm in arm_order:
        seeds = sorted([seed for a, seed, _ in e36.MODEL_REGISTRY if a == arm])
        seed_recs = [by_key[f"single_151_{arm}_s{s}_selected"] for s in seeds if f"single_151_{arm}_s{s}_selected" in by_key]
        if not seed_recs:
            continue
        case_mean = {
            c: {k: float(np.mean([r["per_case"][c][k] for r in seed_recs])) for k in KEYS}
            for c in CASES
        }
        seed_means = {k: [r["summary"][k] for r in seed_recs] for k in KEYS}
        single_arm_agg[arm] = {
            "label": e36.ARM_LABELS[arm],
            "n_seeds": len(seed_recs),
            "seeds": seeds,
            "psnr_mean": float(np.mean(seed_means["psnr_db"])),
            "psnr_sd": float(np.std(seed_means["psnr_db"], ddof=1)) if len(seed_recs) > 1 else 0.0,
            "ssim_mean": float(np.mean(seed_means["ssim"])),
            "ssim_sd": float(np.std(seed_means["ssim"], ddof=1)) if len(seed_recs) > 1 else 0.0,
            "nmse_mean": float(np.mean(seed_means["nmse"])),
            "nmse_sd": float(np.std(seed_means["nmse"], ddof=1)) if len(seed_recs) > 1 else 0.0,
            "ptt_mean": ptt_by_arm[arm]["ptt_mean"],
            "ptt_list": ptt_by_arm[arm]["ptt_list"],
            "ptb_mean": ptt_by_arm[arm]["ptb_mean"],
            "ptb_list": ptt_by_arm[arm]["ptb_list"],
            "per_case_seed_mean": case_mean,
        }

    # Also import verified E50 (`last`) primary means from P0_P1_test36_summary.json for completeness
    sup_p14 = {}
    with (SUP / "results/P1_4_baselines.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["protocol"] == "primary" and row["ckpt_kind"] == "last":
                sup_p14[row["arm"]] = {
                    "psnr_mean": float(row["psnr_mean"]),
                    "psnr_sd": float(row["psnr_sd"]),
                    "ssim_mean": float(row["ssim_mean"]),
                    "ssim_sd": float(row["ssim_sd"]),
                    "nmse_mean": float(row["nmse_mean"]),
                    "nmse_sd": float(row["nmse_sd"]),
                    "n_seeds": int(row["n_seeds"]),
                    "seeds": row["seeds"],
                }

    # Parity check against sealed PET_TABLE5.json and PET_TABLE7.json
    t5 = json.loads((ARCHIVE / "PET_TABLE5.json").read_text())
    t7 = json.loads((OTHER / "PET_TABLE7.json").read_text())
    parity_checks = {}
    for key, src, arm in [
        ("shared_wf_base", t5, "base"),
        ("shared_wf_ham", t5, "ham"),
        ("shared_wf_dcf", t5, "dcf"),
        ("shared_wf_ham_dcf", t5, "ham_dcf"),
        ("shared_wf_mamba", t7, "mamba"),
        ("shared_wf_mamba_dcf", t7, "mamba_dcf"),
    ]:
        obs = by_key[key]["summary"]
        ref = src["variants"][arm]["observed"]["primary"]
        max_err = max(abs(obs[k] - ref[k]) for k in KEYS)
        parity_checks[key] = {"max_abs_diff": float(max_err), "pass": bool(max_err < 1e-12)}

    # Paired stats
    stats_out = {
        "shared_wf_ham_dcf_vs_base": paired_stats(by_key["shared_wf_ham_dcf"]["per_case"], by_key["shared_wf_base"]["per_case"]),
        "shared_wf_ham_dcf_vs_ham": paired_stats(by_key["shared_wf_ham_dcf"]["per_case"], by_key["shared_wf_ham"]["per_case"]),
        "shared_wf_ham_dcf_vs_dcf": paired_stats(by_key["shared_wf_ham_dcf"]["per_case"], by_key["shared_wf_dcf"]["per_case"]),
        "shared_wf_mamba_dcf_vs_mamba": paired_stats(by_key["shared_wf_mamba_dcf"]["per_case"], by_key["shared_wf_mamba"]["per_case"]),
        "shared_wf_mamba_dcf_vs_base": paired_stats(by_key["shared_wf_mamba_dcf"]["per_case"], by_key["shared_wf_base"]["per_case"]),
        "single151_ham_dcf_vs_base": paired_stats(single_arm_agg["ham_dcf"]["per_case_seed_mean"], single_arm_agg["base"]["per_case_seed_mean"]),
        "single151_ham_dcf_vs_ham": paired_stats(single_arm_agg["ham_dcf"]["per_case_seed_mean"], single_arm_agg["ham"]["per_case_seed_mean"]),
        "single151_ham_dcf_vs_dcf": paired_stats(single_arm_agg["ham_dcf"]["per_case_seed_mean"], single_arm_agg["dcf"]["per_case_seed_mean"]),
        "single151_ham_dcf_vs_unet3d": paired_stats(single_arm_agg["ham_dcf"]["per_case_seed_mean"], single_arm_agg["unet3d"]["per_case_seed_mean"]),
        "single151_ham_dcf_vs_edcnn3d": paired_stats(single_arm_agg["ham_dcf"]["per_case_seed_mean"], single_arm_agg["edcnn3d"]["per_case_seed_mean"]),
        "single151_mamba_dcf_vs_mamba": paired_stats(single_arm_agg["mamba_dcf"]["per_case_seed_mean"], single_arm_agg["mamba"]["per_case_seed_mean"]),
        "single151_mamba_dcf_vs_base": paired_stats(single_arm_agg["mamba_dcf"]["per_case_seed_mean"], single_arm_agg["base"]["per_case_seed_mean"]),
    }

    payload = {
        "protocol": "whole_volume_3D_fixed_range1_independent_half_minmax_no_clipping",
        "metrics_py_sha256": scorer.SOURCES["metrics.py"],
        "inventory_sha256": scorer.INVENTORY_SHA,
        "cases": CASES,
        "elapsed_seconds": round(time.time() - t0, 2),
        "parity_checks": parity_checks,
        "track_a_shared_full_workflow_170_36": {
            k.replace("shared_wf_", ""): {
                "label": by_key[k]["label"],
                "summary": by_key[k]["summary"],
                "case_sd": by_key[k]["case_sd"],
            }
            for k in ("shared_wf_base", "shared_wf_ham", "shared_wf_dcf", "shared_wf_ham_dcf", "shared_wf_mamba", "shared_wf_mamba_dcf")
        },
        "track_b_single_model_151_17_36_selected": {
            arm: {k: v for k, v in d.items() if k != "per_case_seed_mean"}
            for arm, d in single_arm_agg.items()
        },
        "track_b_single_model_151_17_36_e50_last": sup_p14,
        "reference_and_external": {
            "lowdose_input": by_key["baseline_lowdose_input"]["summary"],
            "gaussian3d_s1": by_key["baseline_gaussian3d_s1"]["summary"],
            "diffpet_author_native": by_key["comparator_diffpet"]["summary"],
        },
        "paired_statistics": stats_out,
        "ptt_per_run": ptt_runs,
        "all_runs": [
            {k: v for k, v in r.items() if k != "per_case"}
            for r in results
        ],
        "per_case_all_runs": {r["key"]: r["per_case"] for r in results},
    }

    out_json = OUT / "UNIFIED_WHOLE_VOLUME_PET.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Write flat CSV summary
    out_csv = OUT / "UNIFIED_WHOLE_VOLUME_SUMMARY.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["track", "key", "label", "psnr_db", "ssim", "nmse", "psnr_case_sd"])
        for r in results:
            s = r["summary"]
            w.writerow([r["track"], r["key"], r["label"], f"{s['psnr_db']:.6f}", f"{s['ssim']:.6f}", f"{s['nmse']:.6f}", f"{r['case_sd']['psnr_db']:.4f}"])

    print(f"\nDONE in {payload['elapsed_seconds']}s -> {out_json}", flush=True)
    print("PARITY:", json.dumps(parity_checks, indent=2), flush=True)


if __name__ == "__main__":
    main()
