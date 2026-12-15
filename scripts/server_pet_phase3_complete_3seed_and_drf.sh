#!/usr/bin/env bash
# Phase 3 GPU 0 Queue (fast high-impact runs first):
#   1. Fair matched-recipe UNet-3D (v2 Composite+EMA, 80 ep)
#   2. Dedicated Multi-DRF retrained models (DRF=50 & DRF=20, 40 ep) for HAM-DCF-Res vs Base
#   3. Complete full 3-seed (1234, 2026, 4321) across ALL 4 v2 ablation configs
set -euo pipefail

PY=/8t/sunjingzheng/hamdcf_rebuild_20261106/env/bin/python
WORK=/8t/sunjingzheng/hamdcf_rebuild_20261106/pet_improve_20261211
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${1:-0}"

mkdir -p "$WORK/logs"

echo "============================================================"
echo "[$(date)] Phase 3 PET Queue Started on GPU $CUDA_VISIBLE_DEVICES"
echo "============================================================"

# 1. Matched 80-ep Composite+EMA UNet-3D comparator (~1.6h)
echo "[$(date)] [1/9] unet3d_v2_composite_ema_s1234"
"$PY" -u "$WORK/src/train_pet_unified.py" \
  --arch unet3d --run-name unet3d_v2_composite_ema_s1234 --out-root "$WORK" \
  --seed 1234 --epochs 80 --lr 2e-4 --loss composite --lambda-ssim 0.15 --lambda-grad 0.05 --hotspot-alpha 0.5 \
  --ema 0.995 --eval-tta

# 2. Dedicated Multi-DRF trained models (DRF=50 and DRF=20, 40 ep each)
echo "[$(date)] [2/9] ham_dcf_res_drf50_s1234"
"$PY" -u "$WORK/src/train_pet_unified.py" \
  --arch ham_dcf_res --run-name ham_dcf_res_drf50_s1234 --out-root "$WORK" \
  --drf 50 --seed 1234 --epochs 40 --lr 2e-4 --loss composite --ema 0.995

echo "[$(date)] [3/9] base_drf50_s1234"
"$PY" -u "$WORK/src/train_pet_unified.py" \
  --arch base --run-name base_drf50_s1234 --out-root "$WORK" \
  --drf 50 --seed 1234 --epochs 40 --lr 2e-4 --loss composite --ema 0.995

echo "[$(date)] [4/9] ham_dcf_res_drf20_s1234"
"$PY" -u "$WORK/src/train_pet_unified.py" \
  --arch ham_dcf_res --run-name ham_dcf_res_drf20_s1234 --out-root "$WORK" \
  --drf 20 --seed 1234 --epochs 40 --lr 2e-4 --loss composite --ema 0.995

echo "[$(date)] [5/9] base_drf20_s1234"
"$PY" -u "$WORK/src/train_pet_unified.py" \
  --arch base --run-name base_drf20_s1234 --out-root "$WORK" \
  --drf 20 --seed 1234 --epochs 40 --lr 2e-4 --loss composite --ema 0.995

# 3. Complete 3 seeds (1234, 2026, 4321) for all 4 v2 ablation configs
echo "[$(date)] [6/9] dcf_res_v2_s4321"
"$PY" -u "$WORK/src/train_pet_unified.py" \
  --arch dcf_res --run-name dcf_res_v2_s4321 --out-root "$WORK" \
  --seed 4321 --epochs 80 --lr 2e-4 --loss composite --lambda-ssim 0.15 --lambda-grad 0.05 --hotspot-alpha 0.5 \
  --ema 0.995 --eval-tta

echo "[$(date)] [7/9] dcf_res_v2_s2026"
"$PY" -u "$WORK/src/train_pet_unified.py" \
  --arch dcf_res --run-name dcf_res_v2_s2026 --out-root "$WORK" \
  --seed 2026 --epochs 80 --lr 2e-4 --loss composite --lambda-ssim 0.15 --lambda-grad 0.05 --hotspot-alpha 0.5 \
  --ema 0.995 --eval-tta

echo "[$(date)] [8/9] base_v2_composite_ema_s2026"
"$PY" -u "$WORK/src/train_pet_unified.py" \
  --arch base --run-name base_v2_composite_ema_s2026 --out-root "$WORK" \
  --seed 2026 --epochs 80 --lr 2e-4 --loss composite --lambda-ssim 0.15 --lambda-grad 0.05 --hotspot-alpha 0.5 \
  --ema 0.995 --eval-tta

echo "[$(date)] [9/9] ham_v2_composite_ema_s2026"
"$PY" -u "$WORK/src/train_pet_unified.py" \
  --arch ham --run-name ham_v2_composite_ema_s2026 --out-root "$WORK" \
  --seed 2026 --epochs 80 --lr 2e-4 --loss composite --lambda-ssim 0.15 --lambda-grad 0.05 --hotspot-alpha 0.5 \
  --ema 0.995 --eval-tta

echo "============================================================"
echo "[$(date)] Phase 3 PET Queue ALL DONE"
echo "============================================================"
