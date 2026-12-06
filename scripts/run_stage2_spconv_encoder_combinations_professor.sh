#!/usr/bin/env bash
# Four frozen radar/faulty-LiDAR encoder combinations with the selected SpConv U-Net.
set -euo pipefail

PHASE=${1:-all}
case "$PHASE" in
  prepare|smoke|train|all|report) ;;
  *) echo "Usage: $0 [prepare|smoke|train|all|report]" >&2; exit 2 ;;
esac

BASE=${BASE:-/mnt/3D10B36523559581/Gianluca}
DATA=${DATA:-$BASE/sensor_fusion_outputs/sensor_fusion_outputs}
REPO=${REPO:-$BASE/sensor_fusion_outputs/Thesis-1-stage2-architecture-matrix}
PY=${PY:-$BASE/Sensor-Fusion/.venv_model_v2/bin/python}
VOD=${VOD:-/mnt/3D10B36523559581/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC}
CACHE_OUT=${CACHE_OUT:-$DATA/e2e_pointnetpp1024_lpcr_stage2_partial_only_20261124}
SOURCE_OUT=${SOURCE_OUT:-$DATA/stage2_minkowski_pointnet768_partial_only_20261125}
MATRIX_OUT=${MATRIX_OUT:-$DATA/stage2_architecture_matrix_20261201}
REFERENCE=${REFERENCE:-$DATA/stage2_five_backbones_minkowski_pointnet768_bce1_lrhalf5_20261203/spconv_unet/selected_val_test.json}
OUT=${OUT:-$DATA/stage2_spconv_encoder_combinations_bce1_20261206}
RAW=${RAW:-$CACHE_OUT/fixed_frames}
RADAR_MIN_VOXELS=${RADAR_MIN_VOXELS:-12}
SUPPORT=${SUPPORT:-$CACHE_OUT/radar_support${RADAR_MIN_VOXELS}vox_1p6m}
MILD=${MILD:-$CACHE_OUT/partial_loss_faults}
REGIONS=${REGIONS:-$CACHE_OUT/fault_regions}
if [[ "$RADAR_MIN_VOXELS" == 6 ]]; then
  FILTERED_RADAR=${FILTERED_RADAR:-$CACHE_OUT/radar_filtered_cache6vox_1p6m}
fi
FILTERED_RADAR=${FILTERED_RADAR:-$CACHE_OUT/radar_filtered_cache}
POINT_RADAR_CKPT=${POINT_RADAR_CKPT:-$SOURCE_OUT/pointnetpp768/best_iou.ckpt}
POINT_RADAR_FEATURES=${POINT_RADAR_FEATURES:-$SOURCE_OUT/radar_features}
RADAR_VOXEL_WIDTH=${RADAR_VOXEL_WIDTH:-64}
[[ "$RADAR_VOXEL_WIDTH" == 64 || "$RADAR_VOXEL_WIDTH" == 128 ]] || {
  echo "RADAR_VOXEL_WIDTH must be 64 or 128" >&2; exit 2;
}
if [[ "$RADAR_VOXEL_WIDTH" == 128 ]]; then
  VOXEL_RADAR_CKPT=${VOXEL_RADAR_CKPT:-$OUT/radar_voxel/best.ckpt}
else
  VOXEL_RADAR_CKPT=${VOXEL_RADAR_CKPT:-$MATRIX_OUT/radar_voxel/best.ckpt}
fi
if [[ ! -s "$VOXEL_RADAR_CKPT" ]]; then
  VOXEL_RADAR_CKPT="$OUT/radar_voxel/best.ckpt"
fi
if [[ -z "${FAULT_ENCODER_ROOT+x}" && "$RADAR_VOXEL_WIDTH" == 128 ]]; then
  prior="$DATA/stage2_spconv_encoder_combinations_bce1_20261206"
  if [[ -s "$prior/faulty_lidar_voxel/best.ckpt" &&
        -s "$prior/faulty_lidar_pointnet2/best.ckpt" ]]; then
    COPY_FAULT_ENCODERS_FROM="$prior"
  fi
fi
FAULT_ENCODER_ROOT=${FAULT_ENCODER_ROOT:-$OUT}
LIDAR_CKPT=${LIDAR_CKPT:-$BASE/sensor_fusion_outputs/minkowski_lidar_ae_stage2grid_20261125/model/best.ckpt}
if [[ ! -s "$LIDAR_CKPT" && -s "$DATA/minkowski_lidar_ae_stage2grid_20261125/model/best.ckpt" ]]; then
  LIDAR_CKPT="$DATA/minkowski_lidar_ae_stage2grid_20261125/model/best.ckpt"
fi
DEPS=${DEPS:-$BASE/stage2-architecture-deps}
UPSTREAM=${UPSTREAM:-$DEPS/D-PCC}
EPOCHS=${EPOCHS:-100}
FAULT_ENCODER_EPOCHS=${FAULT_ENCODER_EPOCHS:-100}
RADAR_VOXEL_EPOCHS=${RADAR_VOXEL_EPOCHS:-100}
if [[ "$RADAR_VOXEL_WIDTH" == 128 ]]; then
  RADAR_VOXEL_BATCH=${RADAR_VOXEL_BATCH:-4}
else
  RADAR_VOXEL_BATCH=${RADAR_VOXEL_BATCH:-8}
fi
EARLY_STOP_PATIENCE=${EARLY_STOP_PATIENCE:-15}
LR_HALVING_PATIENCE=${LR_HALVING_PATIENCE:-5}
BATCH_SIZE=${BATCH_SIZE:-4}
WORKERS=${WORKERS:-4}
SEED=${SEED:-3103}
CONFIGURATION=${CONFIGURATION:-all}
case "$CONFIGURATION" in
  all)
    configurations=(voxel_voxel pointnet2_voxel voxel_pointnet2 pointnet2_pointnet2)
    fault_encoders=(voxel pointnet2)
    ;;
  voxel_voxel)
    configurations=(voxel_voxel)
    fault_encoders=(voxel)
    ;;
  *) echo "CONFIGURATION must be all or voxel_voxel" >&2; exit 2 ;;
esac
if [[ "$RADAR_MIN_VOXELS" != 12 && ( "$RADAR_MIN_VOXELS" != 6 || "$CONFIGURATION" != voxel_voxel ) ]]; then
  echo 'The 6-voxel radar gate requires CONFIGURATION=voxel_voxel' >&2
  exit 2
fi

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

report() {
  "$PY" -m scripts.report_stage2_spconv_encoder_combinations \
    --output-root "$OUT" --reference "$REFERENCE"
}
if [[ "$PHASE" == report ]]; then report; exit; fi

checkpoints=("$LIDAR_CKPT")
if [[ "$CONFIGURATION" == all ]]; then checkpoints+=("$POINT_RADAR_CKPT"); fi
for path in "${checkpoints[@]}"; do
  [[ -s "$path" ]] || { echo "Missing frozen encoder checkpoint: $path" >&2; exit 1; }
done
for split in train val test; do
  manifests=("$RAW/$split/manifest.json" "$SUPPORT/$split/manifest.json"
    "$MILD/$split/manifest.json" "$REGIONS/$split/manifest.json"
    "$FILTERED_RADAR/$split/manifest.json")
  if [[ "$CONFIGURATION" == all ]]; then
    manifests+=("$POINT_RADAR_FEATURES/$split/manifest.json")
  fi
  for path in "${manifests[@]}"; do
    [[ -s "$path" ]] || { echo "Missing immutable trial input: $path" >&2; exit 1; }
  done
done

verify_radar_width() {
  "$PY" -c 'import sys, torch; checkpoint=torch.load(sys.argv[1], map_location="cpu", weights_only=False); actual=checkpoint["identity"].get("encoder_width", 64); expected=int(sys.argv[2]); sys.exit(0) if actual == expected else sys.exit(f"Radar voxel checkpoint width {actual} differs from requested {expected}")' \
    "$VOXEL_RADAR_CKPT" "$RADAR_VOXEL_WIDTH"
}

prepare() {
  local variant name
  if [[ -n "${COPY_FAULT_ENCODERS_FROM:-}" ]]; then
    for name in "${fault_encoders[@]}"; do
      mkdir -p "$FAULT_ENCODER_ROOT/faulty_lidar_$name"
      if [[ ! -s "$FAULT_ENCODER_ROOT/faulty_lidar_$name/best.ckpt" ]]; then
        cp "$COPY_FAULT_ENCODERS_FROM/faulty_lidar_$name/best.ckpt" \
          "$FAULT_ENCODER_ROOT/faulty_lidar_$name/best.ckpt"
      fi
    done
    echo "Snapshotted the original frozen faulty-LiDAR encoders into $FAULT_ENCODER_ROOT"
  fi
  if [[ ! -s "$VOXEL_RADAR_CKPT" ]]; then
    local resume=()
    local radar_smoke="$OUT/radar_voxel_smoke_b${RADAR_VOXEL_BATCH}"
    [[ ! -s "$OUT/radar_voxel/last.ckpt" ]] ||
      resume=(--resume "$OUT/radar_voxel/last.ckpt")
    if [[ "$RADAR_VOXEL_WIDTH" == 128 && ! -s "$radar_smoke/last.ckpt" ]]; then
      echo "Smoke checking width-128 radar voxel encoder at the full training batch"
      "$PY" -u -m models.radar_lidar_crossmodal_v1.train_radar_self_autoencoder \
        --raw-root "$RAW" --cache-root "$OUT/radar_voxel_unused" \
        --stage2-radar-root "$FILTERED_RADAR" --min-distinct-radar-voxels "$RADAR_MIN_VOXELS" \
        --output-root "$radar_smoke" \
        --epochs 1 --train-limit 16 --val-limit 8 \
        --encoder-width 128 --batch-size "$RADAR_VOXEL_BATCH" \
        --num-workers "$WORKERS" --seed "$SEED" \
        2>&1 | tee -a "$OUT/radar_voxel_smoke_b${RADAR_VOXEL_BATCH}.log"
      [[ -s "$radar_smoke/last.ckpt" ]] || exit 1
    fi
    echo "Training missing cropped radar voxel encoder from filtered radar frames"
    "$PY" -u -m models.radar_lidar_crossmodal_v1.train_radar_self_autoencoder \
      --raw-root "$RAW" --cache-root "$OUT/radar_voxel_unused" \
      --stage2-radar-root "$FILTERED_RADAR" --min-distinct-radar-voxels "$RADAR_MIN_VOXELS" \
      --output-root "$OUT/radar_voxel" \
      --epochs "$RADAR_VOXEL_EPOCHS" --batch-size "$RADAR_VOXEL_BATCH" \
      --encoder-width "$RADAR_VOXEL_WIDTH" \
      --num-workers "$WORKERS" --seed "$SEED" \
      --early-stop-patience "$EARLY_STOP_PATIENCE" \
      "${resume[@]}" 2>&1 | tee -a "$OUT/radar_voxel.log"
    [[ -s "$VOXEL_RADAR_CKPT" ]] || {
      echo "Radar voxel encoder did not produce $VOXEL_RADAR_CKPT" >&2
      exit 1
    }
  else
    echo "Using trained radar voxel encoder: $VOXEL_RADAR_CKPT"
  fi
  verify_radar_width
  for name in "${fault_encoders[@]}"; do
    variant=voxelnet
    [[ "$name" != pointnet2 ]] || variant=pointnetpp
    if [[ -s "$FAULT_ENCODER_ROOT/faulty_lidar_$name/best.ckpt" ]]; then
      echo "Using trained faulty-LiDAR $variant encoder: $FAULT_ENCODER_ROOT/faulty_lidar_$name/best.ckpt"
      continue
    fi
    echo "Training faulty-LiDAR $variant against the selected frozen decoder"
    "$PY" -u -m scripts.train_lidar_encoder_ablation \
      --phase train --variant "$variant" --vod-root "$VOD" \
      --cache-root "$RAW" --source-fault-root "$MILD" \
      --decoder-checkpoint "$LIDAR_CKPT" \
      --output-root "$FAULT_ENCODER_ROOT/faulty_lidar_$name" \
      --epochs "$FAULT_ENCODER_EPOCHS" --early-stop-patience "$EARLY_STOP_PATIENCE" \
      --width 128 --workers "$WORKERS" --distill-weight 0.05 --seed "$SEED" \
      2>&1 | tee -a "$OUT/faulty_lidar_$name.log"
    [[ -s "$FAULT_ENCODER_ROOT/faulty_lidar_$name/best.ckpt" ]] || exit 1
  done
}

require_prepared() {
  [[ -s "$VOXEL_RADAR_CKPT" ]] || {
    echo "Radar voxel checkpoint missing: $VOXEL_RADAR_CKPT; run prepare" >&2
    exit 1
  }
  verify_radar_width
  for name in "${fault_encoders[@]}"; do
    [[ -s "$FAULT_ENCODER_ROOT/faulty_lidar_$name/best.ckpt" ]] || {
      echo "Compatible faulty-LiDAR encoder missing: $FAULT_ENCODER_ROOT/faulty_lidar_$name/best.ckpt; run prepare" >&2
      exit 1
    }
  done
}

config_args() {
  local config=$1 radar=${1%%_*} lidar=${1#*_} radar_ckpt
  radar_ckpt="$VOXEL_RADAR_CKPT"
  [[ "$radar" != pointnet2 ]] || radar_ckpt="$POINT_RADAR_CKPT"
  CONFIG_ARGS=(--vod-root "$VOD" --data-cache-root "$RAW"
    --support-cache-root "$SUPPORT" --min-distinct-radar-voxels "$RADAR_MIN_VOXELS" --faulty-root "$MILD"
    --fault-region-root "$REGIONS" --radar-cache-root "$FILTERED_RADAR"
    --radar-feature-root "$POINT_RADAR_FEATURES"
    --radar-checkpoint "$radar_ckpt" --lidar-checkpoint "$LIDAR_CKPT"
    --faulty-lidar-checkpoint "$FAULT_ENCODER_ROOT/faulty_lidar_$lidar/best.ckpt"
    --architecture spconv_unet --radar-encoder "$radar"
    --faulty-lidar-encoder "$lidar"
    --batch-size "$BATCH_SIZE" --workers "$WORKERS" --seed "$SEED"
    --lr 0.0002 --latent-scale 4 --bce-weight 1.0
    --lr-halving-patience "$LR_HALVING_PATIENCE"
    --rollout-steps 64 --gradient-steps 4 --validation-steps 64
    --reconstruction-val-every 5)
}

smoke() {
  local config
  require_prepared
  for config in "${configurations[@]}"; do
    config_args "$config"
    if [[ -s "$OUT/smoke/$config/last.ckpt" &&
          -s "$OUT/smoke/$config/best_iou.ckpt" ]]; then
      echo "Smoke already passed: $config"
      continue
    fi
    echo "Smoke checking SpConv with radar/lidar $config"
    "$PY" -u -m scripts.train_stage2_minkowski_completion \
      "${CONFIG_ARGS[@]}" --output-root "$OUT/smoke/$config" \
      --epochs 1 --train-limit 16 --val-limit 8 \
      --rollout-steps 4 --gradient-steps 2 --validation-steps 4 \
      --calibration-frames 2 --skip-final-evaluation \
      2>&1 | tee "$OUT/smoke_$config.log"
  done
}

train() {
  local config
  require_prepared
  for config in "${configurations[@]}"; do
    if [[ -s "$OUT/$config/last.ckpt" &&
          -s "$OUT/$config/selected_val_test.json" ]]; then
      echo "Already completed: $config"
      continue
    fi
    config_args "$config"
    resume=()
    [[ ! -s "$OUT/$config/last.ckpt" ]] || resume=(--resume "$OUT/$config/last.ckpt")
    echo "Training SpConv with radar/lidar $config; MSE + BCE(1.0)"
    "$PY" -u -m scripts.train_stage2_minkowski_completion \
      "${CONFIG_ARGS[@]}" --output-root "$OUT/$config" \
      --epochs "$EPOCHS" --early-stop-patience "$EARLY_STOP_PATIENCE" \
      "${resume[@]}" 2>&1 | tee -a "$OUT/$config.log"
    if [[ "$CONFIGURATION" == all ]]; then report; fi
  done
}

case "$PHASE" in
  prepare) prepare ;;
  smoke) smoke ;;
  train) train ;;
  all) prepare; smoke; train ;;
esac
