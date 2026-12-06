#!/usr/bin/env bash
# Train the LiDAR branch and evaluate its union with a trained radar Stage II model.
set -euo pipefail

phase=${1:-all}
case "$phase" in
  smoke|train|evaluate|all) ;;
  *) echo "Usage: $0 [smoke|train|evaluate|all]" >&2; exit 2 ;;
esac

BASE=${BASE:-/mnt/3D10B36523559581/Gianluca}
DATA=${DATA:-$BASE/sensor_fusion_outputs/sensor_fusion_outputs}
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
PY=${PY:-$BASE/Sensor-Fusion/.venv_model_v2/bin/python}
VOD=${VOD:-/mnt/3D10B36523559581/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC}
CACHE=${CACHE:-$DATA/e2e_pointnetpp1024_lpcr_stage2_partial_only_20261124}
SUPPORT=${SUPPORT:-$CACHE/radar_support12vox_1p6m}
FILTERED_RADAR=${FILTERED_RADAR:-$CACHE/radar_filtered_cache}
OUT=${OUT:-$DATA/stage2_parallel_ground_radar}
GROUND_OUT=${GROUND_OUT:-$OUT/ground_model}
RADAR_RUN=${RADAR_RUN:-$DATA/stage2_five_backbones_minkowski_pointnet768_bce1_lrhalf5_20261203/spconv_unet}
RADAR_SOURCE=${RADAR_SOURCE:-$DATA/stage2_minkowski_pointnet768_partial_only_20261125}
RADAR_ENCODER=${RADAR_ENCODER:-$RADAR_SOURCE/pointnetpp768/best_iou.ckpt}
RADAR_FEATURES=${RADAR_FEATURES:-$RADAR_SOURCE/radar_features}
LIDAR_DECODER=${LIDAR_DECODER:-$BASE/sensor_fusion_outputs/minkowski_lidar_ae_stage2grid_20261125/model/best.ckpt}
if [[ ! -s "$LIDAR_DECODER" && -s "$DATA/minkowski_lidar_ae_stage2grid_20261125/model/best.ckpt" ]]; then
  LIDAR_DECODER="$DATA/minkowski_lidar_ae_stage2grid_20261125/model/best.ckpt"
fi
DEPS=${DEPS:-$BASE/stage2-architecture-deps}
EPOCHS=${EPOCHS:-75}
GROUND_BATCH=${GROUND_BATCH:-4}
FUSION_BATCH=${FUSION_BATCH:-4}
WORKERS=${WORKERS:-2}

if [[ "$phase" == smoke ]]; then
  OUT="$OUT/smoke"
  GROUND_OUT="$OUT/ground_model"
fi
GROUND_CKPT=${GROUND_CKPT:-$GROUND_OUT/best_iou.ckpt}

require_file() {
  [[ -s "$1" ]] || { echo "Missing required file: $1" >&2; exit 1; }
}

[[ -x "$PY" ]] || { echo "Missing professor Python: $PY" >&2; exit 1; }
mkdir -p "$OUT" "$BASE/rtmp"
TORCH_LIB=$("$PY" -c 'from pathlib import Path; import torch; print(Path(torch.__file__).parent / "lib")')
export LD_LIBRARY_PATH="$TORCH_LIB:$BASE/stage2-openblas-runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$REPO:$DEPS/python:$DEPS/D-PCC/models:$DEPS/D-PCC/models/pointops${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="$BASE/rtmp" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export CROSSMODAL_GPU_NEIGHBORS=0
cd "$REPO"

shared=(--data-cache-root "$CACHE/fixed_frames"
  --faulty-root "$CACHE/partial_loss_faults"
  --fault-region-root "$CACHE/fault_regions" --workers "$WORKERS")

radar_extra=()
if [[ -n "${FAULTY_LIDAR_CKPT:-}" ]]; then
  radar_extra+=(--faulty-lidar-checkpoint "$FAULTY_LIDAR_CKPT")
fi
if [[ -n "${RADAR_THRESHOLD:-}" ]]; then
  radar_extra+=(--radar-threshold "$RADAR_THRESHOLD")
fi
if [[ -n "${GROUND_THRESHOLD:-}" ]]; then
  radar_extra+=(--ground-threshold "$GROUND_THRESHOLD")
fi
if [[ "${UNFILTERED_RADAR_OUTPUT:-0}" == 1 ]]; then
  radar_extra+=(--unfiltered-radar-output)
fi

if [[ "$phase" != train ]]; then
  require_file "$RADAR_RUN/best_iou.ckpt"
  require_file "$RADAR_ENCODER"
  require_file "$LIDAR_DECODER"
  if [[ -z "${RADAR_THRESHOLD:-}" ]]; then
    require_file "$RADAR_RUN/selected_val_test.json"
  fi
fi

train() {
  local resume=()
  if [[ -s "$GROUND_OUT/last.ckpt" ]]; then
    resume=(--resume)
  fi
  "$PY" -u -m scripts.train_ground_lidar_completion "${shared[@]}" \
    --output-root "$GROUND_OUT" --epochs "$EPOCHS" --batch-size "$GROUND_BATCH" \
    "${resume[@]}" "$@" 2>&1 | tee -a "$OUT/train_ground.log"
}

evaluate() {
  require_file "$GROUND_CKPT"
  "$PY" -u -m scripts.evaluate_parallel_stage2_completion "${shared[@]}" \
    --vod-root "$VOD" --support-cache-root "$SUPPORT" \
    --radar-feature-root "$RADAR_FEATURES" --radar-cache-root "$FILTERED_RADAR" \
    --radar-checkpoint "$RADAR_ENCODER" --lidar-checkpoint "$LIDAR_DECODER" \
    --stage2-checkpoint "$RADAR_RUN/best_iou.ckpt" --ground-checkpoint "$GROUND_CKPT" \
    --output-root "$OUT" --batch-size "$FUSION_BATCH" \
    "${radar_extra[@]}" "$@" 2>&1 | tee -a "$OUT/fusion.log"
}

case "$phase" in
  smoke)
    train --epochs 1 --steps 4 --train-limit 16 --val-limit 8
    evaluate --split val --limit 8 --ground-steps 4 --radar-steps 4
    ;;
  train) train ;;
  evaluate) evaluate ;;
  all) train; evaluate ;;
esac
