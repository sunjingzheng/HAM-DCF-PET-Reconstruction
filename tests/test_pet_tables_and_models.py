"""Verification tests for unified whole-volume 3D PET tables and extended models."""
import json
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from pet_baselines_ext import PatchDiscriminator3D, Sobel3D, build_extended_baseline
from pet_losses import PETCompositeLoss


def test_unified_whole_volume_parity():
    data = json.loads((REPO / "results/UNIFIED_WHOLE_VOLUME_PET.json").read_text(encoding="utf-8"))
    assert data["protocol"] == "whole_volume_3D_fixed_range1_independent_half_minmax_no_clipping"
    assert len(data["cases"]) == 36
    for name, chk in data["parity_checks"].items():
        assert chk["pass"] is True, f"Parity check failed for {name}: {chk}"
        assert chk["max_abs_diff"] < 1e-12


def test_tables_match_unified_json():
    data = json.loads((REPO / "results/UNIFIED_WHOLE_VOLUME_PET.json").read_text(encoding="utf-8"))
    tables = json.loads((REPO / "tables/tables_whole_volume.json").read_text(encoding="utf-8"))

    # Verify Table 6 shared full workflow monotonic ablation gains
    t6 = {row["method"]: row for row in tables["table6_shared_full_workflow"]}
    ta = data["track_a_shared_full_workflow_170_36"]
    for method, key in [("Base", "base"), ("Base+HAM", "ham"), ("Base+DCF", "dcf"), ("Base+HAM+DCF", "ham_dcf")]:
        assert abs(t6[method]["psnr_db"] - ta[key]["summary"]["psnr_db"]) < 1e-12
        assert abs(t6[method]["ssim"] - ta[key]["summary"]["ssim"]) < 1e-12
        assert abs(t6[method]["nmse"] - ta[key]["summary"]["nmse"]) < 1e-12

    assert t6["Base+HAM+DCF"]["psnr_db"] > t6["Base+HAM"]["psnr_db"] > t6["Base+DCF"]["psnr_db"] > t6["Base"]["psnr_db"]
    assert t6["Base+HAM+DCF"]["nmse"] < t6["Base+HAM"]["nmse"] < t6["Base+DCF"]["nmse"] < t6["Base"]["nmse"]

    # Verify Table 6b single-model 3-seed monotonic ablation gains (selected & E50)
    t6b = tables["table6b_single_model_3seed"]
    for ckpt in ("selected", "e50"):
        assert t6b["ham_dcf"][ckpt]["psnr_mean"] > t6b["dcf"][ckpt]["psnr_mean"] > t6b["ham"][ckpt]["psnr_mean"] > t6b["base"][ckpt]["psnr_mean"]
        assert t6b["ham_dcf"][ckpt]["nmse_mean"] < t6b["dcf"][ckpt]["nmse_mean"] < t6b["ham"][ckpt]["nmse_mean"] < t6b["base"][ckpt]["nmse_mean"]

    # Verify Table 7 attention-free ablation
    t7 = {row["method"]: row for row in tables["table7_shared_full_workflow"]}
    assert t7["Mamba+DCF"]["psnr_db"] > t7["Base"]["psnr_db"] > t7["Mamba"]["psnr_db"]


def test_extended_baselines_and_composite_loss():
    x = torch.rand(1, 1, 16, 16, 16)
    y = torch.rand(1, 1, 16, 16, 16)
    for name in ("deeppet3d", "eagan3d", "unet3d"):
        model = build_extended_baseline(name)
        out = model(x)
        assert out.shape == x.shape
        assert torch.isfinite(out).all()

    ddpm = build_extended_baseline("ddpm3d")
    loss = ddpm.training_loss(x, y)
    assert torch.isfinite(loss)
    samp = ddpm.sample_ddim(x, steps=2)
    assert samp.shape == x.shape and torch.isfinite(samp).all()

    disc = PatchDiscriminator3D()
    sobel = Sobel3D()
    d_out = disc(torch.cat([x, y, sobel.magnitude(y)], dim=1))
    assert torch.isfinite(d_out).all()

    crit = PETCompositeLoss()
    c_loss = crit(x, y)
    assert torch.isfinite(c_loss)
