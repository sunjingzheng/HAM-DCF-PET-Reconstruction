"""P0-1, P0-2, P1-4: Unified frozen 36-case evaluation + 3-seed summary + paired statistical tests."""
import argparse
import csv
import gc
import hashlib
import json
import math
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy import stats
import torch

CAMPUS = Path("/8t/sunjingzheng/hamdcf_rebuild_20261106")
OUT = CAMPUS / "pet_paper_supplement_20261208"
ARCHIVE = CAMPUS / "pet_table5_ablation_20261124"
sys.path[:0] = [str(OUT), str(ARCHIVE)]

import improved_pipeline as io
import score_table as scorer
from train_151_arm import build_cfg, build_net

CASES = scorer.CASES
MODES = scorer.MODES  # ('primary', 'archived', 'legacy_axis_last')
KEYS = scorer.KEYS    # ('psnr_db', 'ssim', 'nmse')

# Complete registry of 151/17 trained models (NO symmetric refinement, pure single-model)
MODEL_REGISTRY = [
    # 4 ablation configs x 3 seeds (scalar gate Eq.20)
    ("base", 1234, CAMPUS / "convergence_ablation_20261125/runs/pet/base/training"),
    ("base", 4321, CAMPUS / "pet_convergence_followup_20261128/runs/base_s4321/training"),
    ("base", 2026, OUT / "runs/base_s2026/training"),

    ("ham", 1234, CAMPUS / "convergence_ablation_20261125/runs/pet/ham/training"),
    ("ham", 4321, CAMPUS / "pet_ham_repeat_20261130/runs/ham_s4321/training"),
    ("ham", 2026, OUT / "runs/ham_s2026/training"),

    ("dcf", 1234, CAMPUS / "convergence_ablation_20261125/runs/pet/dcf/training"),
    ("dcf", 4321, CAMPUS / "table4_6_matched_20261201/table6_seed4321_packet/runs/dcf_s4321/training"),
    ("dcf", 2026, OUT / "runs/dcf_s2026/training"),

    ("ham_dcf", 1234, CAMPUS / "convergence_ablation_20261125/runs/pet/ham_dcf/training"),
    ("ham_dcf", 4321, CAMPUS / "pet_ham_repeat_20261130/runs/ham_dcf_s4321/training"),
    ("ham_dcf", 2026, OUT / "runs/ham_dcf_s2026/training"),

    # Mamba-only baselines (already trained on 151/17)
    ("mamba", 1234, CAMPUS / "convergence_ablation_20261125/runs/pet/mamba/training"),
    ("mamba", 4321, CAMPUS / "pet_convergence_followup_20261128/runs/mamba_s4321/training"),
    ("mamba_dcf", 1234, CAMPUS / "convergence_ablation_20261125/runs/pet/mamba_dcf/training"),
    ("mamba_dcf", 4321, CAMPUS / "ccfa_table_completion_20261206/runs/pet/mamba_dcf_s4321/training"),

    # Unified-protocol 3D CNN baselines (151/17)
    ("unet3d", 1234, OUT / "runs/unet3d_s1234/training"),
    ("edcnn3d", 1234, OUT / "runs/edcnn3d_s1234/training"),
]

ARM_LABELS = {
    "base": "Base (SpachTransformer)",
    "ham": "Base+HAM",
    "dcf": "Base+DCF",
    "ham_dcf": "Base+HAM+DCF (HAM-DCF)",
    "mamba": "Mamba",
    "mamba_dcf": "Mamba+DCF",
    "unet3d": "UNet-3D",
    "edcnn3d": "EDCNN-3D",
}


def load_raw_input(row):
    path = CAMPUS / "data/pet" / row["input"]["name"]
    with h5py.File(path, "r") as f:
        return np.asarray(f[row["input"]["key"]][...], dtype=np.float32)


def infer_case(model, raw):
    halves = [io.minmax(h) for h in io.split_pet(raw, "DHW")]
    with torch.inference_mode():
        outs = [
            model(torch.from_numpy(np.ascontiguousarray(h[None, None], dtype=np.float32)).cuda())[0, 0]
            .cpu()
            .numpy()
            for h in halves
        ]
    return io.volume(io.merge_pet(outs, "DHW"), "frozen_single_model")


def run_and_score_model(arm: str, seed: int, train_dir: Path, ckpt_kind: str, inventory, targets, standard, archived, save_preds: bool):
    ckpt_path = train_dir / f"{ckpt_kind}.pth"
    if not ckpt_path.exists():
        return None
    run_id = f"{arm}_s{seed}_{ckpt_kind}"
    score_cache = OUT / "results/cache" / f"{run_id}.json"
    score_cache.parent.mkdir(parents=True, exist_ok=True)
    ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    pred_dir = OUT / "predictions" / run_id
    if score_cache.exists():
        cached = json.loads(score_cache.read_text())
        if cached.get("checkpoint_sha256") == ckpt_sha and (not save_preds or all((pred_dir / f"{c}.npy").exists() for c in CASES)):
            print(f"  [CACHE] {run_id}: archived_PSNR={cached['summary']['archived']['psnr_db']:.4f} primary_PSNR={cached['summary']['primary']['psnr_db']:.4f}", flush=True)
            return cached

    cfg = build_cfg(arm, seed)
    model = build_net(arm, cfg, initialize=False)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_sd = state["model"] if isinstance(state, dict) and "model" in state else state
    ckpt_epoch = int(state["epoch"]) if isinstance(state, dict) and "epoch" in state else -1
    model.load_state_dict(model_sd, strict=True)
    model = model.cuda().eval()

    if save_preds:
        pred_dir.mkdir(parents=True, exist_ok=True)

    rows = {}
    for row in inventory:
        case = row["case"]
        pred_path = pred_dir / f"{case}.npy"
        if save_preds and pred_path.exists():
            pred = np.load(pred_path)
        else:
            raw = load_raw_input(row)
            pred = infer_case(model, raw)
            if save_preds:
                np.save(pred_path, pred.astype(np.float32))
        rows[case] = scorer.score_volume(pred, targets[case], standard, archived)

    del model, state, model_sd
    gc.collect()
    torch.cuda.empty_cache()

    summary = scorer.means(rows)
    case_stats = {}
    for mode in MODES:
        case_stats[mode] = {}
        for key in KEYS:
            vals = np.array([rows[c][mode][key] for c in CASES], dtype=np.float64)
            mean = float(vals.mean())
            sd = float(vals.std(ddof=1))
            se = sd / math.sqrt(len(vals))
            t_crit = float(stats.t.ppf(0.975, df=len(vals) - 1))
            case_stats[mode][key] = {
                "mean": mean,
                "sd": sd,
                "ci95": [mean - t_crit * se, mean + t_crit * se],
                "median": float(np.median(vals)),
                "iqr": [float(np.percentile(vals, 25)), float(np.percentile(vals, 75))],
            }

    res = {
        "run_id": run_id,
        "arm": arm,
        "label": ARM_LABELS[arm],
        "seed": seed,
        "ckpt_kind": ckpt_kind,
        "ckpt_epoch": ckpt_epoch,
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
        "summary": summary,
        "case_stats": case_stats,
        "rows": rows,
    }
    score_cache.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(
        f"  [EVAL] {run_id:24s} (ep={ckpt_epoch:2d}): "
        f"archived={summary['archived']['psnr_db']:.4f}/{summary['archived']['ssim']:.6f}/{summary['archived']['nmse']:.6f} | "
        f"legacy_ssim={summary['legacy_axis_last']['ssim']:.6f} | "
        f"primary={summary['primary']['psnr_db']:.4f}/{summary['primary']['ssim']:.6f}/{summary['primary']['nmse']:.6f}",
        flush=True,
    )
    return res


def paired_stat_test(a_vals, b_vals, higher_is_better: bool, n_boot: int = 20000, rng_seed: int = 20261208):
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    diff = a - b
    n = len(diff)
    mean_d = float(diff.mean())
    sd_d = float(diff.std(ddof=1))
    se_d = sd_d / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    ci_t = [mean_d - t_crit * se_d, mean_d + t_crit * se_d]

    rng = np.random.default_rng(rng_seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    ci_boot = [float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))]

    shapiro_w, shapiro_p = stats.shapiro(diff)
    t_stat, t_p = stats.ttest_rel(a, b)
    cohens_dz = float(mean_d / sd_d) if sd_d > 0 else 0.0
    nonzero = diff[diff != 0]
    if len(nonzero) > 0:
        w_res = stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
        w_stat, w_p = float(w_res.statistic), float(w_res.pvalue)
        ranks = stats.rankdata(np.abs(nonzero))
        w_pos = float(ranks[nonzero > 0].sum())
        w_neg = float(ranks[nonzero < 0].sum())
        rank_biserial = float((w_pos - w_neg) / (w_pos + w_neg))
    else:
        w_stat, w_p, rank_biserial = 0.0, 1.0, 0.0

    improved = int(np.sum(diff > 0)) if higher_is_better else int(np.sum(diff < 0))
    recommended_test = "paired_t" if shapiro_p >= 0.05 else "wilcoxon"
    recommended_p = float(t_p) if shapiro_p >= 0.05 else w_p

    return {
        "n": n,
        "mean_delta": mean_d,
        "sd_delta": sd_d,
        "ci95_t": ci_t,
        "ci95_boot": ci_boot,
        "shapiro_w": float(shapiro_w),
        "shapiro_p": float(shapiro_p),
        "t_stat": float(t_stat),
        "t_p": float(t_p),
        "cohens_dz": cohens_dz,
        "wilcoxon_w": w_stat,
        "wilcoxon_p": w_p,
        "rank_biserial_r": rank_biserial,
        "recommended_test": recommended_test,
        "recommended_p": recommended_p,
        "cases_improved": improved,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--available-only", action="store_true")
    ap.add_argument("--ckpt-kinds", nargs="+", default=["selected", "last"])
    args = ap.parse_args()

    inventory = scorer.official_inventory()
    standard, archived = scorer.metric_modules()
    targets = {row["case"]: scorer.normalized_reference(row["target"]) for row in inventory}

    all_results = {}
    for ckpt_kind in args.ckpt_kinds:
        print(f"\n=== EVALUATING CHECKPOINT RULE: {ckpt_kind} ===", flush=True)
        kind_res = {}
        for arm, seed, train_dir in MODEL_REGISTRY:
            save_preds = (ckpt_kind == "selected")
            r = run_and_score_model(arm, seed, train_dir, ckpt_kind, inventory, targets, standard, archived, save_preds=save_preds)
            if r is not None:
                kind_res[(arm, seed)] = r
            elif not args.available_only:
                print(f"  [MISSING] {arm}_s{seed}_{ckpt_kind} ({train_dir})", flush=True)
        all_results[ckpt_kind] = kind_res

    full_summary = {}
    stat_rows = []
    ablation_rows = []
    baseline_rows = []
    per_case_rows = []

    for ckpt_kind, kind_res in all_results.items():
        arms_present = sorted({arm for arm, _ in kind_res.keys()})
        arm_agg = {}
        for arm in arms_present:
            seeds = sorted([s for a, s in kind_res.keys() if a == arm])
            per_seed = {str(s): kind_res[(arm, s)]["summary"] for s in seeds}
            agg_modes = {}
            for mode in MODES:
                agg_modes[mode] = {}
                for key in KEYS:
                    s_means = np.array([kind_res[(arm, s)]["summary"][mode][key] for s in seeds], dtype=np.float64)
                    c_means = np.array([
                        np.mean([kind_res[(arm, s)]["rows"][c][mode][key] for s in seeds])
                        for c in CASES
                    ], dtype=np.float64)
                    se_c = float(c_means.std(ddof=1) / math.sqrt(len(c_means)))
                    t_crit = float(stats.t.ppf(0.975, df=len(c_means) - 1))
                    agg_modes[mode][key] = {
                        "seed_mean": float(s_means.mean()),
                        "seed_sd": float(s_means.std(ddof=1)) if len(s_means) > 1 else 0.0,
                        "n_seeds": len(seeds),
                        "case_sd_across_36": float(c_means.std(ddof=1)),
                        "case_ci95_across_36": [float(c_means.mean() - t_crit * se_c), float(c_means.mean() + t_crit * se_c)],
                    }
            arm_agg[arm] = {
                "label": ARM_LABELS[arm],
                "seeds": seeds,
                "per_seed": per_seed,
                "aggregate": agg_modes,
            }

            for mode in ("archived", "legacy_axis_last", "primary"):
                row_dict = {
                    "ckpt_kind": ckpt_kind,
                    "protocol": mode,
                    "arm": arm,
                    "method": ARM_LABELS[arm],
                    "n_seeds": len(seeds),
                    "seeds": ",".join(map(str, seeds)),
                    "psnr_mean": round(agg_modes[mode]["psnr_db"]["seed_mean"], 4),
                    "psnr_sd": round(agg_modes[mode]["psnr_db"]["seed_sd"], 4),
                    "ssim_mean": round(agg_modes[mode]["ssim"]["seed_mean"], 6),
                    "ssim_sd": round(agg_modes[mode]["ssim"]["seed_sd"], 6),
                    "nmse_mean": round(agg_modes[mode]["nmse"]["seed_mean"], 6),
                    "nmse_sd": round(agg_modes[mode]["nmse"]["seed_sd"], 6),
                    "case_psnr_ci95_lo": round(agg_modes[mode]["psnr_db"]["case_ci95_across_36"][0], 4),
                    "case_psnr_ci95_hi": round(agg_modes[mode]["psnr_db"]["case_ci95_across_36"][1], 4),
                }
                if arm in ("base", "ham", "dcf", "ham_dcf"):
                    ablation_rows.append(row_dict)
                baseline_rows.append(row_dict)

            if ckpt_kind == "selected":
                for s in seeds:
                    for c in CASES:
                        r = kind_res[(arm, s)]["rows"][c]
                        per_case_rows.append({
                            "arm": arm,
                            "method": ARM_LABELS[arm],
                            "seed": s,
                            "ckpt_epoch": kind_res[(arm, s)]["ckpt_epoch"],
                            "case": c,
                            "archived_psnr": r["archived"]["psnr_db"],
                            "archived_ssim": r["archived"]["ssim"],
                            "legacy_ssim": r["legacy_axis_last"]["ssim"],
                            "archived_nmse": r["archived"]["nmse"],
                            "primary_psnr": r["primary"]["psnr_db"],
                            "primary_ssim": r["primary"]["ssim"],
                            "primary_nmse": r["primary"]["nmse"],
                        })

        contrasts = {}
        contrast_pairs = [
            ("ham_dcf", "base"),
            ("ham", "base"),
            ("dcf", "base"),
            ("ham_dcf", "ham"),
            ("ham_dcf", "dcf"),
            ("ham_dcf", "mamba"),
            ("ham_dcf", "mamba_dcf"),
            ("ham_dcf", "unet3d"),
            ("ham_dcf", "edcnn3d"),
        ]
        for a_arm, b_arm in contrast_pairs:
            a_seeds = sorted([s for a, s in kind_res if a == a_arm])
            b_seeds = sorted([s for a, s in kind_res if a == b_arm])
            shared = sorted(set(a_seeds) & set(b_seeds))
            if not shared:
                continue
            cname = f"{a_arm}_minus_{b_arm}"
            contrasts[cname] = {"shared_seeds": shared, "protocols": {}}
            for mode in MODES:
                contrasts[cname]["protocols"][mode] = {}
                for key in KEYS:
                    a_case = [float(np.mean([kind_res[(a_arm, s)]["rows"][c][mode][key] for s in shared])) for c in CASES]
                    b_case = [float(np.mean([kind_res[(b_arm, s)]["rows"][c][mode][key] for s in shared])) for c in CASES]
                    st = paired_stat_test(a_case, b_case, higher_is_better=(key != "nmse"))
                    contrasts[cname]["protocols"][mode][key] = st
                    if mode in ("archived", "legacy_axis_last", "primary"):
                        stat_rows.append({
                            "ckpt_kind": ckpt_kind,
                            "protocol": mode,
                            "contrast": cname,
                            "shared_seeds": ",".join(map(str, shared)),
                            "metric": key,
                            "mean_delta": round(st["mean_delta"], 6),
                            "ci95_t_lo": round(st["ci95_t"][0], 6),
                            "ci95_t_hi": round(st["ci95_t"][1], 6),
                            "ci95_boot_lo": round(st["ci95_boot"][0], 6),
                            "ci95_boot_hi": round(st["ci95_boot"][1], 6),
                            "shapiro_p": round(st["shapiro_p"], 6),
                            "t_stat": round(st["t_stat"], 4),
                            "t_p": st["t_p"],
                            "cohens_dz": round(st["cohens_dz"], 4),
                            "wilcoxon_p": st["wilcoxon_p"],
                            "rank_biserial_r": round(st["rank_biserial_r"], 4),
                            "recommended_test": st["recommended_test"],
                            "recommended_p": st["recommended_p"],
                            "cases_improved": f"{st['cases_improved']}/36",
                        })

        full_summary[ckpt_kind] = {"arms": arm_agg, "contrasts": contrasts}

    diffpet_fp = CAMPUS / "pet_diffpet_comparator_20261130/DIFFPET_OFFICIAL_36.json"
    if diffpet_fp.exists():
        dp = json.loads(diffpet_fp.read_text())
        full_summary["external_pretrained_diffpet_ref"] = dp.get("summary", {})

    (OUT / "results/P0_P1_test36_summary.json").write_text(
        json.dumps(full_summary, indent=2) + "\n", encoding="utf-8"
    )

    def write_csv(path, rows):
        if not rows:
            return
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    write_csv(OUT / "results/P0_2_ablation_3seed.csv", ablation_rows)
    write_csv(OUT / "results/P0_2_stat_tests.csv", stat_rows)
    write_csv(OUT / "results/P1_4_baselines.csv", baseline_rows)
    write_csv(OUT / "results/P0_P1_per_case.csv", per_case_rows)
    print("\nSAVED P0_P1_test36_summary.json and CSV tables.", flush=True)


if __name__ == "__main__":
    main()
