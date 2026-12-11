"""P1-3: Measure Parameters, FLOPs, Peak GPU Memory, Time/volume, and Time/epoch on identical GPU."""
import csv
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

CAMPUS = Path("/8t/sunjingzheng/hamdcf_rebuild_20261106")
OUT = CAMPUS / "pet_paper_supplement_20261208"
sys.path[:0] = [str(OUT)]
from train_151_arm import build_cfg, build_net

MODELS = [
    ("base", "Base (SpachTransformer)"),
    ("ham", "Base+HAM"),
    ("dcf", "Base+DCF"),
    ("ham_dcf", "Base+HAM+DCF"),
    ("mamba", "Mamba"),
    ("mamba_dcf", "Mamba+DCF"),
    ("unet3d", "UNet-3D"),
    ("edcnn3d", "EDCNN-3D"),
]

# Existing 151/17 training logs for real Time/epoch statistics (extended automatically if new runs exist)
TRAINING_DIRS = {
    "base": [
        CAMPUS / "convergence_ablation_20261125/runs/pet/base/training",
        CAMPUS / "pet_convergence_followup_20261128/runs/base_s4321/training",
        OUT / "runs/base_s2026/training",
    ],
    "ham": [
        CAMPUS / "convergence_ablation_20261125/runs/pet/ham/training",
        CAMPUS / "pet_ham_repeat_20261130/runs/ham_s4321/training",
        OUT / "runs/ham_s2026/training",
    ],
    "dcf": [
        CAMPUS / "convergence_ablation_20261125/runs/pet/dcf/training",
        CAMPUS / "table4_6_matched_20261201/table6_seed4321_packet/runs/dcf_s4321/training",
        OUT / "runs/dcf_s2026/training",
    ],
    "ham_dcf": [
        CAMPUS / "convergence_ablation_20261125/runs/pet/ham_dcf/training",
        CAMPUS / "pet_ham_repeat_20261130/runs/ham_dcf_s4321/training",
        OUT / "runs/ham_dcf_s2026/training",
    ],
    "mamba": [
        CAMPUS / "convergence_ablation_20261125/runs/pet/mamba/training",
        CAMPUS / "pet_convergence_followup_20261128/runs/mamba_s4321/training",
    ],
    "mamba_dcf": [
        CAMPUS / "convergence_ablation_20261125/runs/pet/mamba_dcf/training",
        CAMPUS / "ccfa_table_completion_20261206/runs/pet/mamba_dcf_s4321/training",
    ],
    "unet3d": [OUT / "runs/unet3d_s1234/training"],
    "edcnn3d": [OUT / "runs/edcnn3d_s1234/training"],
}


def analytical_mamba_ssm_flops(model, x_half):
    """Estimate selective-scan SSM FLOPs not captured by PyTorch ATen FlopCounterMode.
    In mamba_ssm Mamba(d_model, d_state, d_conv, expand):
    - in_proj / out_proj / conv1d / x_proj / dt_proj are standard ATen ops (already counted by FlopCounterMode).
    - selective_scan_fn is a custom CUDA kernel: for (B, D_inner, L) with state dim N=d_state:
      per step: ~9 * B * D_inner * L * N FLOPs (discretization + state update h = A*h + B*x + output y = C*h).
    """
    ssm_flops = [0]
    hooks = []

    def make_hook(m):
        def hook(_mod, inp, _out):
            t = inp[0]  # (B, L, d_model)
            B, L, _ = t.shape
            d_inner = getattr(m, "d_inner", m.d_model * getattr(m, "expand", 2))
            d_state = getattr(m, "d_state", 16)
            ssm_flops[0] += 9 * B * d_inner * L * d_state
        return hook

    for m in model.modules():
        if m.__class__.__name__ == "Mamba":
            hooks.append(m.register_forward_hook(make_hook(m)))

    with torch.inference_mode():
        _ = model(x_half)
    for h in hooks:
        h.remove()
    return int(ssm_flops[0])


def collect_epoch_times(arm: str):
    secs = []
    for d in TRAINING_DIRS.get(arm, []):
        if not d.exists():
            continue
        for f in sorted(d.glob("epoch*.json")):
            try:
                row = json.loads(f.read_text())
                val_s = float(row.get("validation", {}).get("validation_seconds", 0.0))
                tr_s = float(row["seconds"]) - val_s
                if tr_s > 0:
                    secs.append(tr_s)
            except Exception:
                pass
    if not secs:
        return None, None, 0
    arr = np.asarray(secs, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, len(secs)


def measure_model(arm: str, label: str, warmup: int = 10, repeats: int = 30):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    cfg = build_cfg(arm, 1234)
    model = build_net(arm, cfg, initialize=False).cuda().eval()

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    x_half1 = torch.randn(1, 1, 64, 128, 128, device="cuda", dtype=torch.float32)
    x_half2 = torch.randn(1, 1, 64, 128, 128, device="cuda", dtype=torch.float32)

    # 1. FLOPs (half-volume & full 128^3 volume = 2 halves)
    # Note: must use torch.no_grad() (not inference_mode) so TorchDispatchMode FlopCounterMode intercepts ATen ops.
    with torch.no_grad():
        with FlopCounterMode(display=False) as fc:
            _ = model(x_half1)
        aten_flops_half = int(fc.get_total_flops())
    ssm_flops_half = analytical_mamba_ssm_flops(model, x_half1)
    total_flops_half = aten_flops_half + ssm_flops_half
    total_flops_vol = total_flops_half * 2

    # 2. Inference peak memory & latency (full 128^3 volume = 2 half forwards + concat)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for _ in range(warmup):
            o1 = model(x_half1)
            o2 = model(x_half2)
            _ = torch.cat([o1, o2], dim=2)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times_ms = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            o1 = model(x_half1)
            o2 = model(x_half2)
            _ = torch.cat([o1, o2], dim=2)
            torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        infer_peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)

    # 3. Training step peak memory (AMP FP16, AdamW, L1 loss, matching actual training)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-5)
    scaler = torch.cuda.amp.GradScaler(enabled=True)
    y_half = torch.randn_like(x_half1)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=True):
            pred = model(x_half1)
            loss = torch.nn.functional.l1_loss(pred.float(), y_half.float())
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    torch.cuda.synchronize()
    train_peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)

    # 4. Real Time/epoch from 50-epoch training logs (or benchmark estimate if not yet trained)
    ep_mean, ep_sd, n_ep = collect_epoch_times(arm)

    del opt, scaler, model, x_half1, x_half2, y_half
    gc.collect()
    torch.cuda.empty_cache()

    t_arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "arm": arm,
        "method": label,
        "trainable_parameters": trainable_params,
        "parameters_M": round(trainable_params / 1e6, 3),
        "aten_flops_volume_G": round(aten_flops_half * 2 / 1e9, 2),
        "mamba_ssm_flops_volume_G": round(ssm_flops_half * 2 / 1e9, 2),
        "total_flops_volume_G": round(total_flops_vol / 1e9, 2),
        "total_flops_half_G": round(total_flops_half / 1e9, 2),
        "infer_peak_gpu_mem_MiB": round(infer_peak_mib, 1),
        "train_peak_gpu_mem_MiB": round(train_peak_mib, 1),
        "time_per_volume_ms_mean": round(float(t_arr.mean()), 2),
        "time_per_volume_ms_sd": round(float(t_arr.std(ddof=1)), 2),
        "time_per_epoch_s_mean": round(ep_mean, 2) if ep_mean is not None else None,
        "time_per_epoch_s_sd": round(ep_sd, 2) if ep_sd is not None else None,
        "logged_epochs": n_ep,
    }


def main():
    assert torch.cuda.is_available(), "CUDA required"
    env_info = {
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "input_half_shape": [1, 1, 64, 128, 128],
        "input_volume_shape": [1, 1, 128, 128, 128],
        "batch_size": 1,
        "warmup_runs": 10,
        "timed_runs": 30,
        "note_flops": "Total FLOPs = PyTorch FlopCounterMode (ATen ops) + analytical Mamba selective_scan kernel FLOPs (9*B*D_inner*L*N per Mamba block), summed over 2 half-volumes per 128^3 scan.",
    }
    rows = []
    for arm, label in MODELS:
        print(f"Benchmarking {label} ({arm})...", flush=True)
        r = measure_model(arm, label)
        rows.append(r)
        print(
            f"  Params={r['parameters_M']:.3f}M | FLOPs/vol={r['total_flops_volume_G']:.2f}G "
            f"(ATen {r['aten_flops_volume_G']:.2f}G + SSM {r['mamba_ssm_flops_volume_G']:.2f}G) | "
            f"Mem(inf/tr)={r['infer_peak_gpu_mem_MiB']:.0f}/{r['train_peak_gpu_mem_MiB']:.0f} MiB | "
            f"Time/vol={r['time_per_volume_ms_mean']:.1f}±{r['time_per_volume_ms_sd']:.1f} ms | "
            f"Time/ep={r['time_per_epoch_s_mean']}±{r['time_per_epoch_s_sd']} s (n={r['logged_epochs']})",
            flush=True,
        )

    out_json = OUT / "results/P1_3_efficiency.json"
    out_json.write_text(json.dumps({"environment": env_info, "rows": rows}, indent=2) + "\n", encoding="utf-8")

    out_csv = OUT / "results/P1_3_efficiency.csv"
    fieldnames = list(rows[0].keys())
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"SAVED {out_json} and {out_csv}", flush=True)


if __name__ == "__main__":
    main()
