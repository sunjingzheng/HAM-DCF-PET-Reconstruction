#!/usr/bin/env bash
# GPU 1 Parallel Worker:
#   Stage A (runs IMMEDIATELY alongside existing 19.5 GiB job using only ~3.5 GiB VRAM out of 13.2 GiB free):
#     - unet3d_drf50_s1234 (40 ep, matched DRF=50 UNet-3D baseline)
#     - unet3d_drf20_s1234 (40 ep, matched DRF=20 UNet-3D baseline)
#   Stage B (auto-waits until GPU 1 has >20 GiB free, then steals remaining heavy s2026 jobs
#            in reverse order from GPU 0 using atomic RUN.lock so zero work is duplicated):
#     - ham_v2_composite_ema_s2026
#     - base_v2_composite_ema_s2026
#     - dcf_res_v2_s2026
set -euo pipefail

PY=/8t/sunjingzheng/hamdcf_rebuild_20261106/env/bin/python
WORK=/8t/sunjingzheng/hamdcf_rebuild_20261106/pet_improve_20261211
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=1

mkdir -p "$WORK/logs"

echo "============================================================"
echo "[$(date)] GPU 1 Parallel Worker Started"
echo "============================================================"

# Stage A: Low-VRAM (<4 GiB) matched Multi-DRF UNet-3D baselines (check >=7000 MiB free on GPU 1)
free1=$(nvidia-smi --id=1 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
echo "[$(date)] GPU 1 current free VRAM: ${free1} MiB"
if [ "${free1:-0}" -ge 7000 ]; then
  echo "[$(date)] [GPU1 Stage-A 1/2] unet3d_drf50_s1234 (low-VRAM ~3.5 GiB)"
  "$PY" -u "$WORK/src/train_pet_unified.py" \
    --arch unet3d --run-name unet3d_drf50_s1234 --out-root "$WORK" \
    --drf 50 --seed 1234 --epochs 40 --lr 2e-4 --loss composite --ema 0.995

  free1=$(nvidia-smi --id=1 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  if [ "${free1:-0}" -ge 7000 ]; then
    echo "[$(date)] [GPU1 Stage-A 2/2] unet3d_drf20_s1234 (low-VRAM ~3.5 GiB)"
    "$PY" -u "$WORK/src/train_pet_unified.py" \
      --arch unet3d --run-name unet3d_drf20_s1234 --out-root "$WORK" \
      --drf 20 --seed 1234 --epochs 40 --lr 2e-4 --loss composite --ema 0.995
  fi
fi

# Stage B: Wait until GPU 1 has >=21000 MiB free (when other user's 19.5 GiB job finishes),
# then steal heavy 17-20 GiB Transformer/HAM s2026 jobs from the back of the queue!
echo "[$(date)] Waiting for >=21000 MiB free VRAM on GPU 1 to run heavy s2026 jobs in parallel with GPU 0..."
while true; do
  # Exit early if all 3 s2026 jobs were already completed by GPU 0
  if [ -f "$WORK/runs/ham_v2_composite_ema_s2026/RESULT_WHOLE_VOLUME.json" ] && \
     [ -f "$WORK/runs/base_v2_composite_ema_s2026/RESULT_WHOLE_VOLUME.json" ] && \
     [ -f "$WORK/runs/dcf_res_v2_s2026/RESULT_WHOLE_VOLUME.json" ]; then
    echo "[$(date)] All s2026 jobs already completed! GPU 1 worker exiting cleanly."
    exit 0
  fi
  free1=$(nvidia-smi --id=1 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  if [ -n "${free1:-}" ] && [ "$free1" -ge 21000 ]; then
    echo "[$(date)] GPU 1 free VRAM=${free1} MiB! Stealing remaining s2026 jobs in reverse order..."
    break
  fi
  sleep 20
done

echo "[$(date)] [GPU1 Stage-B 1/3] ham_v2_composite_ema_s2026"
"$PY" -u "$WORK/src/train_pet_unified.py" \
  --arch ham --run-name ham_v2_composite_ema_s2026 --out-root "$WORK" \
  --seed 2026 --epochs 80 --lr 2e-4 --loss composite --lambda-ssim 0.15 --lambda-grad 0.05 --hotspot-alpha 0.5 \
  --ema 0.995 --eval-tta

echo "[$(date)] [GPU1 Stage-B 2/3] base_v2_composite_ema_s2026"
"$PY" -u "$WORK/src/train_pet_unified.py" \
  --arch base --run-name base_v2_composite_ema_s2026 --out-root "$WORK" \
  --seed 2026 --epochs 80 --lr 2e-4 --loss composite --lambda-ssim 0.15 --lambda-grad 0.05 --hotspot-alpha 0.5 \
  --ema 0.995 --eval-tta

echo "[$(date)] [GPU1 Stage-B 3/3] dcf_res_v2_s2026"
"$PY" -u "$WORK/src/train_pet_unified.py" \
  --arch dcf_res --run-name dcf_res_v2_s2026 --out-root "$WORK" \
  --seed 2026 --epochs 80 --lr 2e-4 --loss composite --lambda-ssim 0.15 --lambda-grad 0.05 --hotspot-alpha 0.5 \
  --ema 0.995 --eval-tta

echo "============================================================"
echo "[$(date)] GPU 1 Parallel Worker ALL DONE"
echo "============================================================"
