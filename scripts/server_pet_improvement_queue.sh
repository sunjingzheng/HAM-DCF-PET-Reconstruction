#!/usr/bin/env bash
# GPU-polite auto-waiting PET reconstruction improvement & missing Table 5 baseline queue.
# Polls nvidia-smi until a GPU has <2000 MiB used and <10% util (never interferes with other users).
set -euo pipefail

PY=/8t/sunjingzheng/hamdcf_rebuild_20261106/env/bin/python
WORK=/8t/sunjingzheng/hamdcf_rebuild_20261106/pet_improve_20261211
export PYTHONUNBUFFERED=1

mkdir -p "$WORK/logs"

wait_for_free_gpu() {
  while true; do
    for gpu in 0 1; do
      read -r util mem < <(nvidia-smi --id="$gpu" --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ',')
      if [ -n "${mem:-}" ] && [ -n "${util:-}" ] && [ "$mem" -lt 2000 ] && [ "$util" -lt 10 ]; then
        echo "$gpu"
        return 0
      fi
    done
    sleep 20
  done
}

echo "============================================================"
echo "[$(date)] PET Improvement & Table 5 Baseline Queue Started"
echo "Waiting for a free GPU (<2000 MiB used, <10% util)..."
echo "============================================================"

FREE_GPU=$(wait_for_free_gpu)
export CUDA_VISIBLE_DEVICES="$FREE_GPU"
echo "[$(date)] Acquired free GPU $FREE_GPU"

# Stage 1: Improved end-to-end HAM-DCF (Composite L1 + 3D-SSIM + 3D-Sobel + EMA + Cosine 80 ep)
echo "[$(date)] [1/10] ham_dcf_v2_composite_ema_s1234"
"$PY" -u "$WORK/src/train_pet_unified.py" \
  --arch ham_dcf --run-name ham_dcf_v2_composite_ema_s1234 --out-root "$WORK" \
  --seed 1234 --epochs 80 --lr 2e-4 --loss composite --lambda-ssim 0.15 --lambda-grad 0.05 --hotspot-alpha 0.5 \
  --ema 0.995 --eval-tta

# Stage 2: Missing Paper Table 5 Baselines (151/17/36 unified whole-volume 3D protocol)
echo "[$(date)] [2/10] deeppet3d_s1234"
"$PY" -u "$WORK/src/train_pet_unified.py" \
  --arch deeppet3d --run-name deeppet3d_s1234 --out-root "$WORK" \
  --seed 1234 --epochs 50 --lr 2e-4 --loss l1

echo "[$(date)] [3/10] eagan3d_s1234"
"$PY" -u "$WORK/src/train_pet_unified.py" \
  --arch eagan3d --run-name eagan3d_s1234 --out-root "$WORK" \
  --seed 1234 --epochs 50 --lr 2e-4 --loss l1

echo "[$(date)] [4/10] ddpm3d_s1234"
"$PY" -u "$WORK/src/train_pet_unified.py" \
  --arch ddpm3d --run-name ddpm3d_s1234 --out-root "$WORK" \
  --seed 1234 --epochs 50 --lr 2e-4 --loss l1 --ema 0.995 --val-every 2

# Stage 3: Complete Table 7 to full 3 seeds (seed=2026) under standard L1 protocol
echo "[$(date)] [5/10] mamba_s2026 (standard 50 ep L1)"
"$PY" -u "$WORK/src/train_pet_unified.py" \
  --arch mamba --run-name mamba_s2026 --out-root "$WORK" \
  --seed 2026 --epochs 50 --lr 2e-4 --loss l1

echo "[$(date)] [6/10] mamba_dcf_s2026 (standard 50 ep L1)"
"$PY" -u "$WORK/src/train_pet_unified.py" \
  --arch mamba_dcf --run-name mamba_dcf_s2026 --out-root "$WORK" \
  --seed 2026 --epochs 50 --lr 2e-4 --loss l1

# Stage 4: Matched improved ablation arms + multi-seed confirmation for HAM-DCF v2
echo "[$(date)] [7/10] base_v2_composite_ema_s1234"
"$PY" -u "$WORK/src/train_pet_unified.py" \
  --arch base --run-name base_v2_composite_ema_s1234 --out-root "$WORK" \
  --seed 1234 --epochs 80 --lr 2e-4 --loss composite --lambda-ssim 0.15 --lambda-grad 0.05 --hotspot-alpha 0.5 \
  --ema 0.995 --eval-tta

echo "[$(date)] [8/10] ham_v2_composite_ema_s1234"
"$PY" -u "$WORK/src/train_pet_unified.py" \
  --arch ham --run-name ham_v2_composite_ema_s1234 --out-root "$WORK" \
  --seed 1234 --epochs 80 --lr 2e-4 --loss composite --lambda-ssim 0.15 --lambda-grad 0.05 --hotspot-alpha 0.5 \
  --ema 0.995 --eval-tta

echo "[$(date)] [9/10] dcf_v2_composite_ema_s1234"
"$PY" -u "$WORK/src/train_pet_unified.py" \
  --arch dcf --run-name dcf_v2_composite_ema_s1234 --out-root "$WORK" \
  --seed 1234 --epochs 80 --lr 2e-4 --loss composite --lambda-ssim 0.15 --lambda-grad 0.05 --hotspot-alpha 0.5 \
  --ema 0.995 --eval-tta

echo "[$(date)] [10/10] ham_dcf_v2_composite_ema_s4321"
"$PY" -u "$WORK/src/train_pet_unified.py" \
  --arch ham_dcf --run-name ham_dcf_v2_composite_ema_s4321 --out-root "$WORK" \
  --seed 4321 --epochs 80 --lr 2e-4 --loss composite --lambda-ssim 0.15 --lambda-grad 0.05 --hotspot-alpha 0.5 \
  --ema 0.995 --eval-tta

echo "============================================================"
echo "[$(date)] PET Improvement & Table 5 Baseline Queue ALL DONE"
echo "============================================================"
