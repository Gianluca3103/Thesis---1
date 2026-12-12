#!/usr/bin/env bash
(
  set -euo pipefail

  BASE="${BASE:-$HOME}"
  CACHE="${CACHE:-$BASE/Cache}"
  VOD="${VOD:-$BASE/../View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC}"
  OUT="${OUT:-$BASE/sensor_fusion_outputs/stage2_fine_grid_256}"
  CODE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
  WORKERS="${WORKERS:-4}"
  STEPS="${STEPS:-8}"
  GRADIENT_STEPS="${GRADIENT_STEPS:-$STEPS}"
  AE_EPOCHS="${AE_EPOCHS:-100}"
  STAGE2_EPOCHS="${STAGE2_EPOCHS:-100}"
  BATCH_SIZE="${BATCH_SIZE:-1}"
  TRAIN_LIMIT=
  VAL_LIMIT=
  limits=()
  case "${1:-train}" in
    train) ;;
    smoke)
      OUT="$OUT/smoke"
      AE_EPOCHS=1
      STAGE2_EPOCHS=1
      TRAIN_LIMIT=16
      VAL_LIMIT=8
      limits=(--train-limit "$TRAIN_LIMIT" --val-limit "$VAL_LIMIT" --skip-final-evaluation)
      ;;
    *) printf 'Usage: %s [train|smoke]\n' "$0" >&2; exit 2 ;;
  esac

  BASE="$BASE" CACHE="$CACHE" VOD="$VOD" STAGE2_CODE="$CODE" OUT="$OUT/autoencoders" \
    EPOCHS="$AE_EPOCHS" WORKERS="$WORKERS" FINE_GRID=1 \
    TRAIN_LIMIT="$TRAIN_LIMIT" VAL_LIMIT="$VAL_LIMIT" \
    bash "$CODE/scripts/train_stage2_voxel_autoencoders_ubuntu.sh"

  source "$BASE/stage2-clean/env.sh"
  cd "$CODE"
  export PYTHONPATH="$CODE${PYTHONPATH:+:$PYTHONPATH}"
  RADAR="$CACHE/radar_filtered_cache6vox_1p6m"
  DENOISER="$OUT/spconv"
  mkdir -p "$DENOISER"
  resume=()
  if [[ -s "$DENOISER/last.ckpt" ]]; then resume=(--resume "$DENOISER/last.ckpt"); fi

  printf '\n[4/4] Fine-grid SpConv denoiser\n'
  "$STAGE2_PY" -u -m scripts.train_stage2_minkowski_completion \
    --vod-root "$VOD" --data-cache-root "$CACHE/fixed_frames" \
    --support-cache-root "$CACHE/radar_support6vox_1p6m" --min-distinct-radar-voxels 6 \
    --faulty-root "$CACHE/partial_loss_faults" --fault-region-root "$CACHE/fault_regions" \
    --radar-cache-root "$RADAR" --radar-feature-root "$RADAR" \
    --lidar-checkpoint "$OUT/autoencoders/clean_lidar/best.ckpt" \
    --faulty-lidar-checkpoint "$OUT/autoencoders/faulty_lidar_voxel/best.ckpt" \
    --radar-checkpoint "$OUT/autoencoders/radar_voxel/best.ckpt" \
    --architecture spconv_unet_fine_grid --radar-encoder voxel --faulty-lidar-encoder voxel \
    --prediction-type x0 --mse-weight 0.2 --bce-weight 2 \
    --rollout-steps "$STEPS" --gradient-steps "$GRADIENT_STEPS" --validation-steps "$STEPS" \
    --activation-checkpoint --select-tuned-iou-checkpoints \
    --epochs "$STAGE2_EPOCHS" --batch-size "$BATCH_SIZE" --train-microbatch-size 1 \
    --workers "$WORKERS" --output-root "$DENOISER" "${limits[@]}" "${resume[@]}" \
    2>&1 | tee -a "$DENOISER/train.log"
)
