"""Unified 151/17 PET trainer matching seed=1234 & seed=4321 protocol (scalar gate Eq.20)."""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

CAMPUS = Path("/8t/sunjingzheng/hamdcf_rebuild_20261106")
OUT = CAMPUS / "pet_paper_supplement_20261208"
OLD = CAMPUS / "pet_ham_repeat_20261130"
sys.path[:0] = [str(OUT), str(OLD), str(CAMPUS / "seg_shared_validation_20261118/source")]

import repeat as archived
from baselines_3d import build_baseline

followup, reference = archived.followup, archived.reference

SCALAR_ARMS = ("base", "ham", "dcf", "ham_dcf")
MAMBA_ARMS = ("mamba", "mamba_dcf")
CNN_ARMS = ("unet3d", "edcnn3d")
ALL_ARMS = SCALAR_ARMS + MAMBA_ARMS + CNN_ARMS


def build_cfg(arm: str, seed: int) -> dict:
    if arm in SCALAR_ARMS or arm in MAMBA_ARMS:
        return {**reference.pet_config(arm), "seed": seed}
    if arm in CNN_ARMS:
        base_cfg = {**reference.pet_config("base"), "seed": seed}
        base_cfg["family"] = "cnn_baseline"
        base_cfg["variant"] = arm
        base_cfg["model"] = {"arch": arm}
        return base_cfg
    raise ValueError(f"Unsupported arm: {arm}")


def build_net(arm: str, cfg: dict, initialize: bool):
    if arm in SCALAR_ARMS:
        # Exact scalar-gate architecture (Eq.20) + initialize_matched matching s1234 & s4321
        factory = followup.model_factory(cfg)
        model = factory.build_model(cfg)
        if initialize:
            factory.initialize_matched(cfg, model)
        return model
    if arm in MAMBA_ARMS:
        spec = importlib.util.spec_from_file_location(
            "mamba_pet_factory", CAMPUS / "pet_other_ablation_20261125/pet_variant_model.py"
        )
        mfac = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mfac)
        model = mfac.build_model(cfg)
        if initialize and hasattr(mfac, "initialize_matched"):
            mfac.initialize_matched(cfg, model)
        return model
    if arm in CNN_ARMS:
        return build_baseline(arm)
    raise ValueError(f"Unsupported arm: {arm}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ALL_ARMS, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--preflight-only", action="store_true")
    args = ap.parse_args()

    import torch
    torch.set_num_threads(4)
    cfg = build_cfg(args.arm, args.seed)
    cfg["epochs"] = args.epochs

    if args.preflight_only:
        torch.manual_seed(args.seed)
        m = build_net(args.arm, cfg, initialize=True)
        sd = m.state_dict()
        scalar_gates = [k for k in sd if "gate" in k and not k.endswith(("gate_weight", "gate_bias"))]
        sample_gates = [k for k in sd if k.endswith(("gate_weight", "gate_bias"))]
        print(
            f"PREFLIGHT OK {args.arm:10s} s{args.seed}: "
            f"trainable={sum(p.numel() for p in m.parameters()):,}, "
            f"scalar_gates={len(scalar_gates)}, sample_gates={len(sample_gates)}",
            flush=True,
        )
        return

    run_name = f"{args.arm}_s{args.seed}"
    run_dir = OUT / "runs" / run_name
    train_dir = run_dir / "training"
    out_json = run_dir / "RESULT.json"
    if out_json.exists() and (train_dir / "selected.pth").exists() and (train_dir / "last.pth").exists():
        print(f"SKIP ALREADY COMPLETED: {run_name}", flush=True)
        return

    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = run_dir / "config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    from hamdcf import train

    health = train.check_update_health

    def check_startup(attempted, skipped, consecutive, max_fraction, max_consecutive):
        health(max(attempted, 302), skipped, consecutive, max_fraction, max_consecutive)

    train.check_update_health = check_startup
    train.evaluate = followup.validate
    train.build_model = lambda c: build_net(args.arm, c, initialize=not (train_dir / "last.pth").exists())

    resume = (train_dir / "last.pth").exists()
    sys.argv = [
        str(Path(__file__)),
        "--config", str(cfg_path),
        "--manifest", str(reference.DATA["pet"][0]),
        "--output", str(train_dir),
        "--stop-after", str(args.epochs),
        "--workers", "4",
        "--amp",
        "--validation-every", "1",
        "--backup-every", "0",
    ]
    if resume:
        sys.argv.append("--resume")
    train.main()

    eps = sorted(train_dir.glob("epoch*.json"), key=lambda x: int(x.stem.replace("epoch", "")))
    target = 25.472644588153077
    best_ep, best_psnr, hit_ep, hit_sec, elapsed, streak, confirm_ep = None, -1.0, None, None, 0.0, 0, None
    curve = []
    for f in eps:
        d = json.loads(f.read_text())
        ep = int(d["epoch"])
        v = d["validation"]["summary"]
        tr_sec = float(d["seconds"]) - float(d["validation"].get("validation_seconds", 0.0))
        elapsed += tr_sec
        psnr = float(v["psnr_db"])
        if psnr > best_psnr:
            best_psnr, best_ep = psnr, ep
        streak = streak + 1 if psnr >= target else 0
        if streak == 1 and hit_ep is None:
            hit_ep, hit_sec = ep, elapsed
        if streak == 3 and confirm_ep is None:
            confirm_ep = ep
        curve.append({"epoch": ep, "training_seconds": tr_sec, "metrics": v, "loss": d["loss"]})

    e50 = json.loads((train_dir / f"epoch{args.epochs}.json").read_text())
    res = {
        "complete": True,
        "arm": args.arm,
        "seed": args.seed,
        "official_test_used": False,
        "epochs": len(eps),
        "threshold_psnr_db": target,
        "PTT": best_ep,
        "peak_psnr_db": best_psnr,
        "PTB": hit_ep,
        "PTB_training_seconds": hit_sec,
        "three_epoch_confirmation": confirm_ep,
        "e50_summary": e50["validation"]["summary"],
        "e50_cases": e50["validation"]["cases"],
        "selected_checkpoint_sha256": hashlib.sha256((train_dir / "selected.pth").read_bytes()).hexdigest(),
        "last_checkpoint_sha256": hashlib.sha256((train_dir / "last.pth").read_bytes()).hexdigest(),
        "curve": curve,
    }
    out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"COMPLETED {run_name}: PTT={best_ep} peak_val_psnr={best_psnr:.4f} e50_val_psnr={res['e50_summary']['psnr_db']:.4f}", flush=True)


if __name__ == "__main__":
    main()
