#!/usr/bin/env bash
# Dual-GPU parallel launcher for DCF-Res validation & multi-seed v2 PET ablation.
# Usage: bash server_pet_dcf_res_2gpu.sh <gpu_id: 0 or 1>
set -euo pipefail

GPU_ID="${1:?Specify GPU id (0 or 1)}"
PY=/8t/sunjingzheng/hamdcf_rebuild_20261106/env/bin/python
WORK=/8t/sunjingzheng/hamdcf_rebuild_20261106/pet_improve_20261211
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="$GPU_ID"

mkdir -p "$WORK/logs"

echo "============================================================"
echo "[$(date)] DCF-Res 2-GPU Queue Started on GPU $GPU_ID"
echo "============================================================"

if [ "$GPU_ID" = "0" ]; then
  # GPU 0: Core HAM+DCF-Res v2 (3 seeds) + matched Base/HAM v2 seed 4321
  echo "[$(date)] [GPU0 1/4] ham_dcf_res_v2_s1234"
  "$PY" -u "$WORK/src/train_pet_unified.py" \
    --arch ham_dcf_res --run-name ham_dcf_res_v2_s1234 --out-root "$WORK" \
    --seed 1234 --epochs 80 --lr 2e-4 --loss composite --lambda-ssim 0.15 --lambda-grad 0.05 --hotspot-alpha 0.5 \
    --ema 0.995 --eval-tta

  echo "[$(date)] [GPU0 2/4] ham_dcf_res_v2_s4321"
  "$PY" -u "$WORK/src/train_pet_unified.py" \
    --arch ham_dcf_res --run-name ham_dcf_res_v2_s4321 --out-root "$WORK" \
    --seed 4321 --epochs 80 --lr 2e-4 --loss composite --lambda-ssim 0.15 --lambda-grad 0.05 --hotspot-alpha 0.5 \
    --ema 0.995 --eval-tta

  echo "[$(date)] [GPU0 3/4] ham_v2_composite_ema_s4321"
  "$PY" -u "$WORK/src/train_pet_unified.py" \
    --arch ham --run-name ham_v2_composite_ema_s4321 --out-root "$WORK" \
    --seed 4321 --epochs 80 --lr 2e-4 --loss composite --lambda-ssim 0.15 --lambda-grad 0.05 --hotspot-alpha 0.5 \
    --ema 0.995 --eval-tta

  echo "[$(date)] [GPU0 4/4] ham_dcf_res_v2_s2026"
  "$PY" -u "$WORK/src/train_pet_unified.py" \
    --arch ham_dcf_res --run-name ham_dcf_res_v2_s2026 --out-root "$WORK" \
    --seed 2026 --epochs 80 --lr 2e-4 --loss composite --lambda-ssim 0.15 --lambda-grad 0.05 --hotspot-alpha 0.5 \
    --ema 0.995 --eval-tta
else
  # GPU 1: DCF-Res v2 + Mamba-v2 + Mamba+DCF-Res v2 + Base v2 seed 4321
  echo "[$(date)] [GPU1 1/4] dcf_res_v2_s1234"
  "$PY" -u "$WORK/src/train_pet_unified.py" \
    --arch dcf_res --run-name dcf_res_v2_s1234 --out-root "$WORK" \
    --seed 1234 --epochs 80 --lr 2e-4 --loss composite --lambda-ssim 0.15 --lambda-grad 0.05 --hotspot-alpha 0.5 \
    --ema 0.995 --eval-tta

  echo "[$(date)] [GPU1 2/4] mamba_dcf_res_v2_s1234"
  "$PY" -u "$WORK/src/train_pet_unified.py" \
    --arch mamba_dcf_res --run-name mamba_dcf_res_v2_s1234 --out-root "$WORK" \
    --seed 1234 --epochs 80 --lr 2e-4 --loss composite --lambda-ssim 0.15 --lambda-grad 0.05 --hotspot-alpha 0.5 \
    --ema 0.995 --eval-tta

  echo "[$(date)] [GPU1 3/4] mamba_v2_composite_ema_s1234"
  "$PY" -u "$WORK/src/train_pet_unified.py" \
    --arch mamba --run-name mamba_v2_composite_ema_s1234 --out-root "$WORK" \
    --seed 1234 --epochs 80 --lr 2e-4 --loss composite --lambda-ssim 0.15 --lambda-grad 0.05 --hotspot-alpha 0.5 \
    --ema 0.995 --eval-tta

  echo "[$(date)] [GPU1 4/4] base_v2_composite_ema_s4321"
  "$PY" -u "$WORK/src/train_pet_unified.py" \
    --arch base --run-name base_v2_composite_ema_s4321 --out-root "$WORK" \
    --seed 4321 --epochs 80 --lr 2e-4 --loss composite --lambda-ssim 0.15 --lambda-grad 0.05 --hotspot-alpha 0.5 \
    --ema 0.995 --eval-tta
fi

echo "============================================================"
echo "[$(date)] DCF-Res Queue on GPU $GPU_ID ALL DONE"
echo "============================================================"
