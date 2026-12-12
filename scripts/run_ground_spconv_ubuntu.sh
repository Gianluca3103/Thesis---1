#!/usr/bin/env bash
(
  set -euo pipefail

  BASE="${BASE:-$HOME}"
  CACHE="${CACHE:-$BASE/Cache}"
  SPCONV_LEVELS="${SPCONV_LEVELS:-4}"
  case "$SPCONV_LEVELS" in
    3)
      RUN_NAME=stage2_ground_ransac_spconv_3level_mse0.5_bce1.5
      MSE_WEIGHT=0.5
      BCE_WEIGHT=1.5
      ;;
    4)
      RUN_NAME=stage2_ground_ransac_spconv
      MSE_WEIGHT=1
      BCE_WEIGHT=1
      ;;
    *) printf 'SPCONV_LEVELS must be 3 or 4\n' >&2; exit 2 ;;
  esac
  OUT="${OUT:-$BASE/sensor_fusion_outputs/$RUN_NAME}"
  CODE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
  EPOCHS="${EPOCHS:-75}"
  BATCH_SIZE="${BATCH_SIZE:-2}"
  WORKERS="${WORKERS:-4}"
  STEPS="${STEPS:-16}"
  limits=()
  case "${1:-train}" in
    train) ;;
    smoke)
      OUT="$OUT/smoke"
      EPOCHS=1
      STEPS=4
      limits=(--train-limit 16 --val-limit 8)
      ;;
    *) printf 'Usage: %s [train|smoke]\n' "$0" >&2; exit 2 ;;
  esac

  source "$BASE/stage2-clean/env.sh"
  cd "$CODE"
  export PYTHONPATH="$CODE${PYTHONPATH:+:$PYTHONPATH}"
  mkdir -p "$OUT"
  resume=()
  if [[ -s "$OUT/last.ckpt" ]]; then resume=(--resume); fi

  "$STAGE2_PY" -u -m scripts.train_ground_lidar_completion \
    --backbone spconv --spconv-levels "$SPCONV_LEVELS" --data-cache-root "$CACHE/fixed_frames" \
    --faulty-root "$CACHE/partial_loss_faults" --fault-region-root "$CACHE/fault_regions" \
    --epochs "$EPOCHS" --batch-size "$BATCH_SIZE" --workers "$WORKERS" \
    --steps "$STEPS" --mse-weight "$MSE_WEIGHT" --bce-weight "$BCE_WEIGHT" \
    --reconstruction-every 1 --output-root "$OUT" \
    "${limits[@]}" "${resume[@]}" 2>&1 | tee -a "$OUT/train.log"
)
