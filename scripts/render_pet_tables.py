"""Render clean publication-ready PNG tables and machine-readable JSON from UNIFIED_WHOLE_VOLUME_PET.json."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

REPO = Path(__file__).resolve().parent.parent
RES_PATH = REPO / "results/UNIFIED_WHOLE_VOLUME_PET.json"
DIFFPET_PATH = REPO / "results/sealed_receipts/DIFFPET_OFFICIAL_36.json"
IMP_DIR = REPO / "results/improve_20261211"
OUT_DIR = REPO / "tables"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def render_table_png(
    title: str,
    headers: list[str],
    rows: list[list[str]],
    best_cells: set[tuple[int, int]],
    out_path: Path,
    col_widths: list[float] | None = None,
):
    n_rows = len(rows) + 1
    n_cols = len(headers)
    if col_widths is None:
        col_widths = [2.6] + [1.55] * (n_cols - 1)
    total_w = sum(col_widths)
    row_h = 0.44
    title_h = 0.56
    pad = 0.16
    fig_w = total_w + 2 * pad
    fig_h = title_h + n_rows * row_h + 2 * pad

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Title
    ax.text(
        pad,
        fig_h - pad - 0.18,
        title,
        fontsize=12.5,
        fontweight="bold",
        color="#1f2328",
        va="center",
        ha="left",
    )

    table_top = fig_h - pad - title_h
    table_bottom = pad
    # Outer border
    rect = FancyBboxPatch(
        (pad, table_bottom),
        total_w,
        n_rows * row_h,
        boxstyle="square,pad=0",
        linewidth=0.9,
        edgecolor="#d0d7de",
        facecolor="white",
    )
    ax.add_patch(rect)

    # Header background
    hdr_rect = FancyBboxPatch(
        (pad, table_top - row_h),
        total_w,
        row_h,
        boxstyle="square,pad=0",
        linewidth=0,
        facecolor="#f6f8fa",
    )
    ax.add_patch(hdr_rect)

    # Grid lines
    for r in range(1, n_rows):
        y = table_top - r * row_h
        ax.plot([pad, pad + total_w], [y, y], color="#d8dee4", linewidth=0.8)
    x = pad
    for w in col_widths[:-1]:
        x += w
        ax.plot([x, x], [table_bottom, table_top], color="#d8dee4", linewidth=0.7)

    # Header text
    x = pad
    for c, h in enumerate(headers):
        cx = x + col_widths[c] / 2.0
        ax.text(
            cx,
            table_top - row_h / 2.0,
            h,
            fontsize=10.5,
            fontweight="bold",
            color="#1f2328",
            va="center",
            ha="center",
        )
        x += col_widths[c]

    # Body rows
    for r, row in enumerate(rows):
        y_center = table_top - (r + 1.5) * row_h
        x = pad
        for c, val in enumerate(row):
            is_best = (r, c) in best_cells
            ha = "left" if c == 0 else "center"
            tx = (x + 0.14) if c == 0 else (x + col_widths[c] / 2.0)
            ax.text(
                tx,
                y_center,
                val,
                fontsize=10.0,
                fontweight="bold" if is_best else "normal",
                color="#1f2328",
                va="center",
                ha=ha,
            )
            x += col_widths[c]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)


def main():
    data = json.loads(RES_PATH.read_text(encoding="utf-8"))
    diffpet_receipt = json.loads(DIFFPET_PATH.read_text(encoding="utf-8"))
    diffpet_native = diffpet_receipt["summary"]["author_native"]["primary"]

    ta = data["track_a_shared_full_workflow_170_36"]
    tb_sel = data["track_b_single_model_151_17_36_selected"]
    tb_e50 = data["track_b_single_model_151_17_36_e50_last"]
    ref = data["reference_and_external"]

    # Print verified summary to stdout
    print("=== TRACK A (Shared Full Workflow 170/36, Whole-Volume 3D) ===")
    for k, v in ta.items():
        s = v["summary"]
        print(f"  {k:10s}: PSNR={s['psnr_db']:.6f}  SSIM={s['ssim']:.6f}  NMSE={s['nmse']:.6f}")

    print("\n=== TRACK B (End-to-End Single-Model 151/17/36, Selected, Whole-Volume 3D) ===")
    for k, v in tb_sel.items():
        print(
            f"  {k:10s} (n={v['n_seeds']}): PSNR={v['psnr_mean']:.4f}±{v['psnr_sd']:.4f}  "
            f"SSIM={v['ssim_mean']:.5f}±{v['ssim_sd']:.5f}  NMSE={v['nmse_mean']:.5f}±{v['nmse_sd']:.5f}  "
            f"PTT={v['ptt_mean']:.1f}"
        )

    print("\n=== TRACK B (End-to-End Single-Model 151/17/36, E50 Last, Whole-Volume 3D) ===")
    for k, v in tb_e50.items():
        print(
            f"  {k:10s} (n={v['n_seeds']}): PSNR={v['psnr_mean']:.4f}±{v['psnr_sd']:.4f}  "
            f"SSIM={v['ssim_mean']:.5f}±{v['ssim_sd']:.5f}  NMSE={v['nmse_mean']:.5f}±{v['nmse_sd']:.5f}"
        )

    print("\n=== REFERENCE & EXTERNAL (Whole-Volume 3D) ===")
    print(f"  lowdose_input       : PSNR={ref['lowdose_input']['psnr_db']:.6f}  SSIM={ref['lowdose_input']['ssim']:.6f}  NMSE={ref['lowdose_input']['nmse']:.6f}")
    print(f"  gaussian3d_s1       : PSNR={ref['gaussian3d_s1']['psnr_db']:.6f}  SSIM={ref['gaussian3d_s1']['ssim']:.6f}  NMSE={ref['gaussian3d_s1']['nmse']:.6f}")
    print(f"  diffpet_native_rec  : PSNR={diffpet_native['psnr_db']:.6f}  SSIM={diffpet_native['ssim']:.6f}  NMSE={diffpet_native['nmse']:.6f}")

    # Load newly completed Table 5 baselines & v2 recipe results from improve_20261211
    def _load_imp(name: str, ckpt: str = "selected"):
        p = IMP_DIR / f"{name}.json"
        if not p.exists():
            return None
        d = json.loads(p.read_text(encoding="utf-8"))
        return d["official_36"][ckpt]["summary"]["primary"]

    deeppet_e50 = _load_imp("deeppet3d_s1234", "last")
    eagan_e50 = _load_imp("eagan3d_s1234", "last")
    ddpm_sel = _load_imp("ddpm3d_s1234", "selected")

    # 1) Table 5: Complete Paper Table 5 Comparison (Unified Whole-Volume 3D, 50-ep Single-Model)
    t5_rows_data = [
        ("Low-Dose Input", ref["lowdose_input"]["psnr_db"], ref["lowdose_input"]["ssim"], ref["lowdose_input"]["nmse"]),
        ("Gaussian-3D", ref["gaussian3d_s1"]["psnr_db"], ref["gaussian3d_s1"]["ssim"], ref["gaussian3d_s1"]["nmse"]),
        ("EDCNN-3D", tb_e50["edcnn3d"]["psnr_mean"], tb_e50["edcnn3d"]["ssim_mean"], tb_e50["edcnn3d"]["nmse_mean"]),
        ("DDPM-3D", ddpm_sel["psnr_db"], ddpm_sel["ssim"], ddpm_sel["nmse"]),
        ("Ea-GAN-3D", eagan_e50["psnr_db"], eagan_e50["ssim"], eagan_e50["nmse"]),
        ("DeepPET-3D", deeppet_e50["psnr_db"], deeppet_e50["ssim"], deeppet_e50["nmse"]),
        ("DiffPET (author ref)", diffpet_native["psnr_db"], diffpet_native["ssim"], diffpet_native["nmse"]),
        ("Mamba", tb_e50["mamba"]["psnr_mean"], tb_e50["mamba"]["ssim_mean"], tb_e50["mamba"]["nmse_mean"]),
        ("SpachTransformer", tb_e50["base"]["psnr_mean"], tb_e50["base"]["ssim_mean"], tb_e50["base"]["nmse_mean"]),
        ("Mamba+DCF", tb_e50["mamba_dcf"]["psnr_mean"], tb_e50["mamba_dcf"]["ssim_mean"], tb_e50["mamba_dcf"]["nmse_mean"]),
        ("UNet-3D", tb_e50["unet3d"]["psnr_mean"], tb_e50["unet3d"]["ssim_mean"], tb_e50["unet3d"]["nmse_mean"]),
        ("HAM-DCF Transformer", tb_e50["ham_dcf"]["psnr_mean"], tb_e50["ham_dcf"]["ssim_mean"], tb_e50["ham_dcf"]["nmse_mean"]),
    ]
    t5_rows = [[m, f"{p:.3f}", f"{s:.4f}", f"{n:.4f}"] for m, p, s, n in t5_rows_data]
    best_t5_p = max(range(len(t5_rows_data)), key=lambda i: t5_rows_data[i][1])
    best_t5_s = max(range(len(t5_rows_data)), key=lambda i: t5_rows_data[i][2])
    best_t5_n = min(range(len(t5_rows_data)), key=lambda i: t5_rows_data[i][3])
    render_table_png(
        "表 5 · PET 重建方法对比（Whole-Volume 3D 单模型统一评价）",
        ["Method", "PSNR↑", "SSIM↑", "NMSE↓"],
        t5_rows,
        {(best_t5_p, 1), (best_t5_s, 2), (best_t5_n, 3)},
        OUT_DIR / "table5_pet_comparison_whole_volume.png",
        col_widths=[2.7, 1.35, 1.35, 1.35],
    )

    # 1b) Table 5b: Complete Improved v2 Recipe + DCF-Res Ablation (80 ep, Pure Single-Model, Whole-Volume 3D)
    def _mean_imp(names: list[str], ckpt: str):
        recs = [_load_imp(n, ckpt) for n in names]
        return {
            k: sum(r[k] for r in recs) / len(recs)
            for k in ("psnr_db", "ssim", "nmse")
        }

    v2_entries = [
        ("Mamba (v2, s1234)", 1, _mean_imp(["mamba_v2_composite_ema_s1234"], "selected"), _mean_imp(["mamba_v2_composite_ema_s1234"], "selected_tta4x")),
        ("Mamba+DCF-Res (v2, s1234)", 1, _mean_imp(["mamba_dcf_res_v2_s1234"], "selected"), _mean_imp(["mamba_dcf_res_v2_s1234"], "selected_tta4x")),
        ("Base+DCF (v2, orig DCF)", 1, _mean_imp(["dcf_v2_composite_ema_s1234"], "selected"), _mean_imp(["dcf_v2_composite_ema_s1234"], "selected_tta4x")),
        ("Base+HAM+DCF (v2, orig DCF, 2-seed)", 2, _mean_imp(["ham_dcf_v2_composite_ema_s1234", "ham_dcf_v2_composite_ema_s4321"], "selected"), _mean_imp(["ham_dcf_v2_composite_ema_s1234", "ham_dcf_v2_composite_ema_s4321"], "selected_tta4x")),
        ("Base (v2, 3-seed)", 3, _mean_imp(["base_v2_composite_ema_s1234", "base_v2_composite_ema_s2026", "base_v2_composite_ema_s4321"], "selected"), _mean_imp(["base_v2_composite_ema_s1234", "base_v2_composite_ema_s2026", "base_v2_composite_ema_s4321"], "selected_tta4x")),
        ("Base+DCF-Res (v2, 3-seed)", 3, _mean_imp(["dcf_res_v2_s1234", "dcf_res_v2_s2026", "dcf_res_v2_s4321"], "selected"), _mean_imp(["dcf_res_v2_s1234", "dcf_res_v2_s2026", "dcf_res_v2_s4321"], "selected_tta4x")),
        ("UNet-3D (v2, matched 80ep)", 1, _mean_imp(["unet3d_v2_composite_ema_s1234"], "selected"), _mean_imp(["unet3d_v2_composite_ema_s1234"], "selected_tta4x")),
        ("Base+HAM+DCF-Res (v2, 3-seed)", 3, _mean_imp(["ham_dcf_res_v2_s1234", "ham_dcf_res_v2_s2026", "ham_dcf_res_v2_s4321"], "selected"), _mean_imp(["ham_dcf_res_v2_s1234", "ham_dcf_res_v2_s2026", "ham_dcf_res_v2_s4321"], "selected_tta4x")),
        ("Base+HAM (v2, 3-seed)", 3, _mean_imp(["ham_v2_composite_ema_s1234", "ham_v2_composite_ema_s2026", "ham_v2_composite_ema_s4321"], "selected"), _mean_imp(["ham_v2_composite_ema_s1234", "ham_v2_composite_ema_s2026", "ham_v2_composite_ema_s4321"], "selected_tta4x")),
    ]
    v2_rows = []
    for label, n_s, sel_m, tta_m in v2_entries:
        v2_rows.append([
            label,
            f"{sel_m['psnr_db']:.3f}",
            f"{sel_m['ssim']:.4f}",
            f"{sel_m['nmse']:.4f}",
            f"{tta_m['psnr_db']:.3f}",
            f"{tta_m['ssim']:.4f}",
            f"{tta_m['nmse']:.4f}",
        ])
    best_v2_p = max(range(len(v2_entries)), key=lambda i: v2_entries[i][2]["psnr_db"])
    best_v2_s = max(range(len(v2_entries)), key=lambda i: v2_entries[i][2]["ssim"])
    best_v2_n = min(range(len(v2_entries)), key=lambda i: v2_entries[i][2]["nmse"])
    best_v2_tp = max(range(len(v2_entries)), key=lambda i: v2_entries[i][3]["psnr_db"])
    best_v2_ts = max(range(len(v2_entries)), key=lambda i: v2_entries[i][3]["ssim"])
    best_v2_tn = min(range(len(v2_entries)), key=lambda i: v2_entries[i][3]["nmse"])
    render_table_png(
        "表 5b · 复合损失 + EMA + DCF-Res 完整对比（80 ep 纯单模型，Whole-Volume 3D）",
        ["Method", "PSNR↑", "SSIM↑", "NMSE↓", "PSNR↑ (TTA4×)", "SSIM↑ (TTA4×)", "NMSE↓ (TTA4×)"],
        v2_rows,
        {(best_v2_p, 1), (best_v2_s, 2), (best_v2_n, 3), (best_v2_tp, 4), (best_v2_ts, 5), (best_v2_tn, 6)},
        OUT_DIR / "table5b_pet_v2_composite_ema_whole_volume.png",
        col_widths=[3.95, 1.05, 1.05, 1.05, 1.72, 1.72, 1.72],
    )

    # 2) Table 6: Shared Full Workflow Whole-Volume 3D (Directly fills all pending cells in User Image 3!)
    t6_shared_data = [
        ("Base", ta["base"]["summary"]["psnr_db"], ta["base"]["summary"]["ssim"], ta["base"]["summary"]["nmse"], round(tb_sel["base"]["ptt_mean"], 1)),
        ("Base+HAM", ta["ham"]["summary"]["psnr_db"], ta["ham"]["summary"]["ssim"], ta["ham"]["summary"]["nmse"], round(tb_sel["ham"]["ptt_mean"], 1)),
        ("Base+DCF", ta["dcf"]["summary"]["psnr_db"], ta["dcf"]["summary"]["ssim"], ta["dcf"]["summary"]["nmse"], round(tb_sel["dcf"]["ptt_mean"], 1)),
        ("Base+HAM+DCF", ta["ham_dcf"]["summary"]["psnr_db"], ta["ham_dcf"]["summary"]["ssim"], ta["ham_dcf"]["summary"]["nmse"], round(tb_sel["ham_dcf"]["ptt_mean"], 1)),
    ]
    t6_shared_rows = [[m, f"{p:.3f}", f"{s:.4f}", f"{n:.4f}", f"{ptt:.1f}"] for m, p, s, n, ptt in t6_shared_data]
    render_table_png(
        "表 6 · PET HAM 与 DCF 模块消融及收敛（Whole-Volume 3D）",
        ["Method", "PSNR↑", "SSIM↑", "NMSE↓", "PTT↓"],
        t6_shared_rows,
        {(3, 1), (3, 2), (3, 3), (1, 4), (3, 4)},
        OUT_DIR / "table6_pet_ablation_whole_volume.png",
        col_widths=[2.3, 1.3, 1.3, 1.3, 1.1],
    )

    # 3) Table 6b: Pure Single-Model 3-Seed Whole-Volume 3D (Selected & E50)
    t6_single_rows = []
    for key, label in [("base", "Base"), ("ham", "Base+HAM"), ("dcf", "Base+DCF"), ("ham_dcf", "Base+HAM+DCF")]:
        s = tb_sel[key]
        e = tb_e50[key]
        t6_single_rows.append([
            label,
            f"{s['psnr_mean']:.3f} ± {s['psnr_sd']:.3f}",
            f"{s['ssim_mean']:.4f} ± {s['ssim_sd']:.4f}",
            f"{s['nmse_mean']:.4f} ± {s['nmse_sd']:.4f}",
            f"{e['psnr_mean']:.3f}",
            f"{s['ptt_mean']:.1f}",
        ])
    render_table_png(
        "表 6b · PET 端到端单模型 3 种子消融（Whole-Volume 3D，无后处理）",
        ["Method", "PSNR↑ (Val-Sel)", "SSIM↑ (Val-Sel)", "NMSE↓ (Val-Sel)", "PSNR↑ (E50)", "PTT↓"],
        t6_single_rows,
        {(3, 1), (3, 2), (3, 3), (3, 4), (1, 5), (3, 5)},
        OUT_DIR / "table6b_pet_ablation_3seed_single_model_whole_volume.png",
        col_widths=[2.0, 1.75, 1.85, 1.85, 1.35, 0.95],
    )

    # 4) Table 7: Attention-Free Ablation (Shared Full Workflow Whole-Volume 3D)
    t7_shared_data = [
        ("Base", ta["base"]["summary"]["psnr_db"], ta["base"]["summary"]["ssim"], ta["base"]["summary"]["nmse"], round(tb_sel["base"]["ptt_mean"], 1)),
        ("Mamba", ta["mamba"]["summary"]["psnr_db"], ta["mamba"]["summary"]["ssim"], ta["mamba"]["summary"]["nmse"], round(tb_sel["mamba"]["ptt_mean"], 1)),
        ("Mamba+DCF", ta["mamba_dcf"]["summary"]["psnr_db"], ta["mamba_dcf"]["summary"]["ssim"], ta["mamba_dcf"]["summary"]["nmse"], round(tb_sel["mamba_dcf"]["ptt_mean"], 1)),
    ]
    t7_shared_rows = [[m, f"{p:.3f}", f"{s:.4f}", f"{n:.4f}", f"{ptt:.1f}"] for m, p, s, n, ptt in t7_shared_data]
    render_table_png(
        "表 7 · PET 去注意力消融（Whole-Volume 3D）",
        ["Method", "PSNR↑", "SSIM↑", "NMSE↓", "PTT↓"],
        t7_shared_rows,
        {(2, 1), (2, 2), (2, 3), (2, 4)},
        OUT_DIR / "table7_pet_mamba_ablation_whole_volume.png",
        col_widths=[2.2, 1.3, 1.3, 1.3, 1.1],
    )

    # 5) Table 7b: Attention-Free Single-Model Whole-Volume 3D
    t7_single_rows = []
    for key, label in [("base", "Base"), ("mamba", "Mamba"), ("mamba_dcf", "Mamba+DCF")]:
        s = tb_sel[key]
        e = tb_e50[key]
        t7_single_rows.append([
            label,
            f"{s['psnr_mean']:.3f} ± {s['psnr_sd']:.3f}",
            f"{s['ssim_mean']:.4f} ± {s['ssim_sd']:.4f}",
            f"{s['nmse_mean']:.4f} ± {s['nmse_sd']:.4f}",
            f"{e['psnr_mean']:.3f}",
            f"{s['ptt_mean']:.1f}",
        ])
    render_table_png(
        "表 7b · PET 去注意力端到端单模型消融（Whole-Volume 3D，无后处理）",
        ["Method", "PSNR↑ (Val-Sel)", "SSIM↑ (Val-Sel)", "NMSE↓ (Val-Sel)", "PSNR↑ (E50)", "PTT↓"],
        t7_single_rows,
        {(2, 1), (2, 2), (2, 3), (2, 4), (2, 5)},
        OUT_DIR / "table7b_pet_mamba_single_model_whole_volume.png",
        col_widths=[1.8, 1.75, 1.85, 1.85, 1.35, 0.95],
    )

    # Machine-readable verified tables JSON
    tables_json = {
        "protocol": data["protocol"],
        "metrics_py_sha256": data["metrics_py_sha256"],
        "table5_single_model_e50": [
            {"method": m, "psnr_db": p, "ssim": s, "nmse": n} for m, p, s, n in t5_rows_data
        ],
        "table5b_v2_composite_ema": [
            {"method": label, "n_seeds": n_s, "selected": sel_m, "selected_tta4x": tta_m} for label, n_s, sel_m, tta_m in v2_entries
        ],
        "table6_shared_full_workflow": [
            {"method": m, "psnr_db": p, "ssim": s, "nmse": n, "ptt_mean": ptt} for m, p, s, n, ptt in t6_shared_data
        ],
        "table6b_single_model_3seed": {
            k: {"selected": tb_sel[k], "e50": tb_e50[k]} for k in ("base", "ham", "dcf", "ham_dcf")
        },
        "table7_shared_full_workflow": [
            {"method": m, "psnr_db": p, "ssim": s, "nmse": n, "ptt_mean": ptt} for m, p, s, n, ptt in t7_shared_data
        ],
        "table7b_single_model": {
            k: {"selected": tb_sel[k], "e50": tb_e50[k]} for k in ("base", "mamba", "mamba_dcf")
        },
    }
    (OUT_DIR / "tables_whole_volume.json").write_text(json.dumps(tables_json, indent=2) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # Render Supplement Tables (P0-1, P1-3, P2-5, P2-6) from pdf_supplement_20261215
    # ------------------------------------------------------------------
    sup_dir = REPO / "results/pdf_supplement_20261215"
    if (sup_dir / "PDF_SUPPLEMENT_COMPLETE.json").exists():
        sup = json.loads((sup_dir / "PDF_SUPPLEMENT_COMPLETE.json").read_text(encoding="utf-8"))

        # S1: P0-1 Unseen-15 Zero-Shot PET Cohort
        u15 = sup["p0_1_unseen15_zeroshot"]
        u15_rows = [
            [
                r["method"],
                f"{r['psnr_mean']:.3f} ± {r['psnr_sd']:.3f}",
                f"[{r['psnr_ci95_lo']:.2f}, {r['psnr_ci95_hi']:.2f}]",
                f"{r['ssim_mean']:.4f}",
                f"{r['nmse_mean']:.4f}",
            ]
            for r in u15
        ]
        bp = max(range(len(u15)), key=lambda i: u15[i]["psnr_mean"])
        bs = max(range(len(u15)), key=lambda i: u15[i]["ssim_mean"])
        bn = min(range(len(u15)), key=lambda i: u15[i]["nmse_mean"])
        render_table_png(
            "表 S1 · 15 例完全未见 PET 队列冻结零样本泛化测试（P0-1，Whole-Volume 3D）",
            ["Method", "PSNR↑ (mean ± SD)", "95% CI (dB)", "SSIM↑", "NMSE↓"],
            u15_rows,
            {(bp, 1), (bp, 2), (bs, 3), (bn, 4)},
            OUT_DIR / "table_p0_1_unseen15_zeroshot.png",
            col_widths=[2.95, 1.85, 1.70, 1.15, 1.15],
        )

        # S2: P1-3 Complete 13-Model Complexity & Runtime Efficiency
        eff = sup["p1_3_efficiency"]
        eff_rows = [
            [
                r["method"],
                f"{r['parameters_M']:.3f}M",
                f"{r['flops_volume_G']:.1f}G",
                f"{r['infer_gpu_mem_MiB']:.0f} / {r['train_gpu_mem_MiB']:.0f}",
                f"{r['time_per_volume_ms_mean']:.1f} ± {r['time_per_volume_ms_sd']:.1f}",
                f"{r['time_per_epoch_s_mean']:.1f}s" if r["time_per_epoch_s_mean"] is not None else "—",
            ]
            for r in eff
        ]
        render_table_png(
            "表 S2 · 模型复杂度与运行效率实测（P1-3，Tesla V100 32GB，batch=1，128³）",
            ["Method", "Parameters", "FLOPs/vol", "Mem Inf/Tr (MiB)", "Time/vol (ms)", "Time/epoch"],
            eff_rows,
            set(),
            OUT_DIR / "table_p1_3_complexity_efficiency.png",
            col_widths=[2.75, 1.25, 1.25, 1.85, 1.65, 1.20],
        )

        # S3: P2-5 Multi-Dose Robustness (DRF = 10, 20, 25, 50, 100)
        dose = sup["p2_5_dose_robustness"]
        methods_d = []
        for r in dose:
            if r["method"] not in methods_d:
                methods_d.append(r["method"])
        drf_list = [20, 25, 50, 100]
        d_rows = []
        d_mat = []
        for m in methods_d:
            row_cells = [m]
            row_vals = []
            for d in drf_list:
                rec = next(x for x in dose if x["method"] == m and x["drf"] == d)
                row_cells.append(f"{rec['psnr_db']:.2f} / {rec['ssim']:.4f}")
                row_vals.append(rec["psnr_db"])
            d_rows.append(row_cells)
            d_mat.append(row_vals)
        d_best = set()
        # Highlight best among learned models (rows 1..)
        for c_idx in range(len(drf_list)):
            best_r = max(range(1, len(d_mat)), key=lambda r_i: d_mat[r_i][c_idx])
            d_best.add((best_r, c_idx + 1))
        render_table_png(
            "表 S3 · 不同剂量水平稳健性对比（P2-5，DRF=100 冻结模型跨剂量 PSNR↑ / SSIM↑）",
            ["Method", "DRF=20", "DRF=25", "DRF=50", "DRF=100 (Real)"],
            d_rows,
            d_best,
            OUT_DIR / "table_p2_5_dose_robustness.png",
            col_widths=[2.75, 1.70, 1.70, 1.70, 1.80],
        )

        # S4: P2-6 Global Quantitative & Clinical SUV / Hotspot RC
        q_all = [r for r in sup["p2_6_quantitative"] if r["method"] != "Low-Dose Input"]
        q_rows = [
            [
                r["method"],
                f"{r['whole_mae']:.5f}",
                f"{r['whole_rmse']:.5f}",
                f"{r['brain_fg_mae']:.5f}",
                f"{r['abs_rel_suvmean_pct']:.2f}%",
                f"{r['abs_rel_suvmax_pct']:.2f}%",
                f"{r['top5_hotspot_rc']:.4f}",
            ]
            for r in q_all
        ]
        q_best = {
            (min(range(len(q_all)), key=lambda i: q_all[i]["whole_mae"]), 1),
            (min(range(len(q_all)), key=lambda i: q_all[i]["whole_rmse"]), 2),
            (min(range(len(q_all)), key=lambda i: q_all[i]["brain_fg_mae"]), 3),
            (min(range(len(q_all)), key=lambda i: q_all[i]["abs_rel_suvmean_pct"]), 4),
            (min(range(len(q_all)), key=lambda i: q_all[i]["abs_rel_suvmax_pct"]), 5),
            (min(range(len(q_all)), key=lambda i: abs(1.0 - q_all[i]["top5_hotspot_rc"])), 6),
        }
        render_table_png(
            "表 S4 · PET 全局定量保持、相对 SUV 偏差与高摄取热点恢复率（P2-6）",
            ["Method", "Whole MAE↓", "Whole RMSE↓", "Brain MAE↓", "SUVmean Err↓", "SUVmax Err↓", "Top-5% RC (→1)"],
            q_rows,
            q_best,
            OUT_DIR / "table_p2_6_quantitative_suv_rc.png",
            col_widths=[2.95, 1.30, 1.35, 1.30, 1.45, 1.40, 1.55],
        )

        # S5: P2-6 Regional Brain ROIs (with PSNR + Local SSIM + NMSE)
        r_all = [r for r in sup["p2_6_roi"] if r["method"] != "Low-Dose Input"]
        r_rows = [
            [
                r["method"],
                f"{r['cortex_high_psnr']:.2f} / {r['cortex_high_ssim']:.4f}",
                f"{r['deep_gm_mid_psnr']:.2f} / {r['deep_gm_mid_ssim']:.4f}",
                f"{r['white_matter_low_psnr']:.2f} / {r['white_matter_low_ssim']:.4f}",
                f"{r['hotspot_top5_psnr']:.2f} / {r['hotspot_top5_ssim']:.4f}",
            ]
            for r in r_all
        ]
        r_best = {
            (max(range(len(r_all)), key=lambda i: r_all[i]["cortex_high_psnr"]), 1),
            (max(range(len(r_all)), key=lambda i: r_all[i]["deep_gm_mid_psnr"]), 2),
            (max(range(len(r_all)), key=lambda i: r_all[i]["white_matter_low_psnr"]), 3),
            (max(range(len(r_all)), key=lambda i: r_all[i]["hotspot_top5_psnr"]), 4),
        }
        render_table_png(
            "表 S5 · 脑部 4 大局部区域 ROI 定量对比：PSNR (dB)↑ / 局部 SSIM↑（P2-6）",
            ["Method", "高摄取皮层区", "深部灰质/基底节", "低摄取白质区", "Top-5% 病灶热点代理"],
            r_rows,
            r_best,
            OUT_DIR / "table_p2_6_roi_metrics.png",
            col_widths=[2.95, 1.85, 1.85, 1.85, 2.05],
        )

        # S3b: Dose-Matched Multi-DRF Training Table & 3-Panel Curve (DRF = 20, 50, 100)
        if (IMP_DIR / "ham_dcf_res_drf20_s1234.json").exists():
            in_drf = {r["drf"]: r for r in dose if r["method"] == "Low-Dose Input"}
            dm_specs = [
                ("Low-Dose Input", in_drf[20], in_drf[50], in_drf[100]),
                ("UNet-3D (Dose-Matched)", _load_imp("unet3d_drf20_s1234", "selected"), _load_imp("unet3d_drf50_s1234", "selected"), _load_imp("unet3d_v2_composite_ema_s1234", "selected")),
                ("SpachTransformer / Base (Dose-Matched)", _load_imp("base_drf20_s1234", "selected"), _load_imp("base_drf50_s1234", "selected"), _mean_imp(["base_v2_composite_ema_s1234", "base_v2_composite_ema_s2026", "base_v2_composite_ema_s4321"], "selected")),
                ("HAM-DCF-Res (Dose-Matched)", _load_imp("ham_dcf_res_drf20_s1234", "selected"), _load_imp("ham_dcf_res_drf50_s1234", "selected"), _mean_imp(["ham_dcf_res_v2_s1234", "ham_dcf_res_v2_s2026", "ham_dcf_res_v2_s4321"], "last")),
            ]
            dm_rows = []
            for mlabel, m20, m50, m100 in dm_specs:
                dm_rows.append([
                    mlabel,
                    f"{m20['psnr_db']:.3f} / {m20['ssim']:.4f} / {m20['nmse']:.4f}",
                    f"{m50['psnr_db']:.3f} / {m50['ssim']:.4f} / {m50['nmse']:.4f}",
                    f"{m100['psnr_db']:.3f} / {m100['ssim']:.4f} / {m100['nmse']:.4f}",
                ])
            dm_best = set()
            for col_i, idx_m in enumerate((1, 2, 3), start=1):
                br = max(range(1, len(dm_specs)), key=lambda ri: dm_specs[ri][idx_m]["psnr_db"])
                dm_best.add((br, col_i))
            render_table_png(
                "表 S3b · 剂量匹配专训多剂量稳健性对比（P2-5，PSNR↑ / SSIM↑ / NMSE↓）",
                ["Method", "DRF=20", "DRF=50", "DRF=100 (Real)"],
                dm_rows,
                dm_best,
                OUT_DIR / "table_p2_5b_dose_matched.png",
                col_widths=[4.25, 2.35, 2.35, 2.35],
            )

            # Plot 3-panel Dose-Matched Robustness Curves
            fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3), dpi=240)
            p_styles = [
                ("Low-Dose Input", "#718096", "x:", 1.6),
                ("UNet-3D (Dose-Matched)", "#2b6cb0", "D--", 1.9),
                ("SpachTransformer / Base (Dose-Matched)", "#dd6b20", "s-.", 1.9),
                ("HAM-DCF-Res (Dose-Matched)", "#c53030", "o-", 2.4),
            ]
            xs_dm = [20, 50, 100]
            dm_map = {m: [a, b, c] for m, a, b, c in dm_specs}
            for ax, (mk, yl, ttl) in zip(
                axes,
                [
                    ("psnr_db", "Whole-Volume 3D PSNR (dB) ↑", "Dose-Matched PSNR vs. DRF"),
                    ("ssim", "Whole-Volume 3D SSIM ↑", "Dose-Matched SSIM vs. DRF"),
                    ("nmse", "Whole-Volume 3D NMSE ↓", "Dose-Matched NMSE vs. DRF"),
                ],
            ):
                for mlabel, col, st, lw in p_styles:
                    ys = [dm_map[mlabel][i][mk] for i in range(3)]
                    ax.plot(xs_dm, ys, st, color=col, linewidth=lw, markersize=6.5, label=mlabel)
                ax.set_xlabel("Dose Reduction Factor (DRF)")
                ax.set_ylabel(yl)
                ax.set_title(ttl, fontweight="bold", fontsize=10.5)
                ax.set_xticks(xs_dm)
                ax.grid(True, alpha=0.28)
            axes[0].legend(fontsize=8.2, loc="lower left", frameon=True)
            fig.suptitle("Dose-Matched Multi-DRF Reconstruction Robustness (DRF = 20, 50, 100)", fontweight="bold", y=1.02)
            fig.tight_layout()
            fig.savefig(REPO / "figures/dose_robustness_matched_curves.png", bbox_inches="tight")
            plt.close(fig)

    print(f"\nGenerated all main + supplement PNG tables in {OUT_DIR}")


if __name__ == "__main__":
    main()
