#!/usr/bin/env bash
# Compare five denoisers with the original Minkowski/PointNet++ Stage-II pipeline.
set -euo pipefail

PHASE=${1:-all}
case "$PHASE" in
  smoke|train|all|report) ;;
  *) echo "Usage: $0 [smoke|train|all|report]" >&2; exit 2 ;;
esac

BASE=${BASE:-/mnt/3D10B36523559581/Gianluca}
DATA=${DATA:-$BASE/sensor_fusion_outputs/sensor_fusion_outputs}
REPO=${REPO:-$BASE/sensor_fusion_outputs/Thesis-1-stage2-architecture-matrix}
PY=${PY:-$BASE/Sensor-Fusion/.venv_model_v2/bin/python}
VOD=${VOD:-/mnt/3D10B36523559581/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC}
SOURCE_OUT=${SOURCE_OUT:-$DATA/stage2_minkowski_pointnet768_partial_only_20261125}
OUT=${OUT:-$DATA/stage2_five_backbones_minkowski_pointnet768_bce1_lrhalf5_20261203}
CACHE_OUT=${CACHE_OUT:-$DATA/e2e_pointnetpp1024_lpcr_stage2_partial_only_20261124}
RAW=${RAW:-$CACHE_OUT/fixed_frames}
SUPPORT=${SUPPORT:-$CACHE_OUT/radar_support12vox_1p6m}
MILD=${MILD:-$CACHE_OUT/partial_loss_faults}
REGIONS=${REGIONS:-$CACHE_OUT/fault_regions}
RADAR_CKPT=${RADAR_CKPT:-$SOURCE_OUT/pointnetpp768/best_iou.ckpt}
RADAR_FEATURES=${RADAR_FEATURES:-$SOURCE_OUT/radar_features}
LIDAR_CKPT=${LIDAR_CKPT:-$BASE/sensor_fusion_outputs/minkowski_lidar_ae_stage2grid_20261125/model/best.ckpt}
if [[ ! -s "$LIDAR_CKPT" && -s "$DATA/minkowski_lidar_ae_stage2grid_20261125/model/best.ckpt" ]]; then
  LIDAR_CKPT="$DATA/minkowski_lidar_ae_stage2grid_20261125/model/best.ckpt"
fi
DEPS=${DEPS:-$BASE/stage2-architecture-deps}
UPSTREAM=${UPSTREAM:-$DEPS/D-PCC}
EPOCHS=${EPOCHS:-100}
EARLY_STOP_PATIENCE=${EARLY_STOP_PATIENCE:-15}
LR_HALVING_PATIENCE=${LR_HALVING_PATIENCE:-5}
BATCH_SIZE=${BATCH_SIZE:-4}
WORKERS=${WORKERS:-4}
SEED=${SEED:-3103}

[[ -x "$PY" && -d "$VOD" && -s "$REPO/scripts/train_stage2_minkowski_completion.py" ]] || {
  echo "Missing professor Python, VoD, or Stage-II source: $REPO" >&2; exit 1;
}
mkdir -p "$OUT" "$BASE/rtmp"
TORCH_LIB=$("$PY" -c 'import torch; from pathlib import Path; print(Path(torch.__file__).parent / "lib")')
export LD_LIBRARY_PATH="$TORCH_LIB:$BASE/stage2-openblas-runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$REPO:$DEPS/python:$UPSTREAM/models:$UPSTREAM/models/pointops${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="$BASE/rtmp" OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 CROSSMODAL_GPU_NEIGHBORS=0
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
cd "$REPO"

if [[ "$PHASE" == report ]]; then
  "$PY" -m scripts.report_stage2_five_backbones_legacy --output-root "$OUT"
  exit
fi

for path in "$LIDAR_CKPT" "$RADAR_CKPT"; do
  [[ -s "$path" ]] || { echo "Missing original frozen checkpoint: $path" >&2; exit 1; }
done
for split in train val test; do
  for path in \
    "$RAW/$split/manifest.json" "$SUPPORT/$split/manifest.json" \
    "$MILD/$split/manifest.json" "$REGIONS/$split/manifest.json" \
    "$RADAR_FEATURES/$split/manifest.json"; do
    [[ -s "$path" ]] || { echo "Missing original Stage-II input: $path" >&2; exit 1; }
  done
done

"$PY" -m scripts.stage2_architecture_capacity --output "$OUT/capacity.json"
"$PY" -m scripts.smoke_stage2_architecture_backbones --capacity "$OUT/capacity.json"

architectures=(minkowski_unet spconv_unet trellis_transformer voxel_mamba tfdm_mamba)
common=(--vod-root "$VOD" --data-cache-root "$RAW"
  --support-cache-root "$SUPPORT" --faulty-root "$MILD"
  --fault-region-root "$REGIONS" --radar-feature-root "$RADAR_FEATURES"
  --radar-checkpoint "$RADAR_CKPT" --lidar-checkpoint "$LIDAR_CKPT"
  --radar-encoder pointnet2 --faulty-lidar-encoder minkowski
  --batch-size "$BATCH_SIZE" --workers "$WORKERS" --seed "$SEED"
  --lr 0.0002 --latent-scale 4 --bce-weight 1.0
  --lr-halving-patience "$LR_HALVING_PATIENCE"
  --rollout-steps 64 --gradient-steps 4 --validation-steps 64
  --reconstruction-val-every 5)

width_args() {
  local architecture=$1
  local width
  width=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]]["width"] or "")' \
    "$OUT/capacity.json" "$architecture")
  WIDTH_ARGS=()
  [[ -z "$width" ]] || WIDTH_ARGS=(--backbone-width "$width")
}

memory_args() {
  MEMORY_ARGS=()
  if [[ "$1" == trellis_transformer ]]; then
    MEMORY_ARGS=(--activation-checkpoint)
  fi
}

smoke() {
  local architecture
  for architecture in "${architectures[@]}"; do
    width_args "$architecture"
    memory_args "$architecture"
    if [[ -s "$OUT/smoke/$architecture/last.ckpt" &&
          -s "$OUT/smoke/$architecture/best_iou.ckpt" ]]; then
      echo "Smoke already passed: $architecture"
      continue
    fi
    "$PY" -u -m scripts.train_stage2_minkowski_completion \
      "${common[@]}" "${WIDTH_ARGS[@]}" "${MEMORY_ARGS[@]}" --architecture "$architecture" \
      --output-root "$OUT/smoke/$architecture" --epochs 1 \
      --train-limit 16 --val-limit 8 --rollout-steps 4 \
      --gradient-steps 2 --validation-steps 4 --calibration-frames 2 \
      --skip-final-evaluation 2>&1 | tee "$OUT/smoke_${architecture}.log"
  done
}

train() {
  local architecture
  for architecture in "${architectures[@]}"; do
    if [[ -s "$OUT/$architecture/last.ckpt" &&
          -s "$OUT/$architecture/selected_val_test.json" ]]; then
      echo "Already completed: $architecture"
      continue
    fi
    width_args "$architecture"
    memory_args "$architecture"
    resume=()
    [[ ! -s "$OUT/$architecture/last.ckpt" ]] || resume=(--resume "$OUT/$architecture/last.ckpt")
    echo "Training $architecture with frozen original conditioning and MSE + BCE(1.0)"
    "$PY" -u -m scripts.train_stage2_minkowski_completion \
      "${common[@]}" "${WIDTH_ARGS[@]}" "${MEMORY_ARGS[@]}" --architecture "$architecture" \
      --output-root "$OUT/$architecture" --epochs "$EPOCHS" \
      --early-stop-patience "$EARLY_STOP_PATIENCE" \
      "${resume[@]}" 2>&1 | tee -a "$OUT/${architecture}.log"
    "$PY" -m scripts.report_stage2_five_backbones_legacy --output-root "$OUT"
  done
}

if [[ "$PHASE" == smoke || "$PHASE" == all ]]; then smoke; fi
if [[ "$PHASE" == train || "$PHASE" == all ]]; then train; fi
