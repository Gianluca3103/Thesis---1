#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BASE="${BASE:-/mnt/3D10B36523559581/Gianluca}"
RAW="${RAW:-/mnt/3D10B36523559581/HeRCULES}"
CODE="${STAGE2_CODE:-$HERE/..}"
WORK="${WORK:-$BASE/HeRCULES_Stage2}"
MODE="${1:-run}"
WORKERS="${WORKERS:-4}"
DATA_WORKERS="${DATA_WORKERS:-8}"
AE_EPOCHS="${AE_EPOCHS:-100}"
STAGE2_EPOCHS="${STAGE2_EPOCHS:-100}"
BATCH_SIZE="${BATCH_SIZE:-2}"
FAULT_CACHE_GIB="${FAULT_CACHE_GIB:-100}"

options=()
case "$MODE" in
  plan) options=(--plan-only) ;;
  smoke)
    WORK="$WORK/smoke"
    options=(--limit-per-recording 4)
    AE_EPOCHS=1
    STAGE2_EPOCHS=1
    ;;
  cache|run) ;;
  *) printf 'Usage: %s [plan|smoke|cache|run]\n' "$0" >&2; exit 2 ;;
esac
if [[ -n "${HERCULES_EXCLUDE_TRAINING:-}" ]]; then
  options+=(--exclude-training-recording "$HERCULES_EXCLUDE_TRAINING")
fi

source "$BASE/stage2-clean/env.sh"
cd "$CODE"
export PYTHONNOUSERSITE=1
export PYTHONPATH="$CODE${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CROSSMODAL_GPU_NEIGHBORS=0

VOD="$WORK/pairs"
CACHE="$WORK/Cache"
OUT="$WORK/models"
adapt=("$STAGE2_PY" -u "$HERE/prepare_hercules_stage2.py" --raw "$RAW" --output "$VOD"
       --workers "$DATA_WORKERS" --doppler-sign "${DOPPLER_SIGN:-auto}" "${options[@]}")
if [[ "$MODE" == plan ]]; then
  exec "${adapt[@]}"
fi

mkdir -p "$WORK" "$CACHE"
exec 9>"$WORK/run.lock"
flock -n 9 || { printf 'A run is already using %s\n' "$WORK" >&2; exit 1; }
exec > >(tee -a "$WORK/pipeline.log") 2>&1
VARIANT=radar_20frames_verified_doppler_radial
FIXED="$CACHE/fixed_frames"
SUPPORT="$CACHE/radar_support6vox_1p6m"
FAULTS="$CACHE/partial_loss_faults"
REGIONS="$CACHE/fault_regions"
RADAR="$CACHE/radar_filtered_cache6vox_1p6m"
df -hP "$RAW" "$WORK"

printf '\n[1/5] Align Continental sweeps and export single-scan Aeva pairs\n'
"${adapt[@]}"

printf '\n[2/5] Build the VoD-format fixed frames, radar support, faults and gates\n'
for split in train val test; do
  "$STAGE2_PY" -u -m scripts.cache_crossmodal_fixed_frames \
    --vod-root "$VOD" --cache-root "$FIXED" --radar-variant "$VARIANT" \
    --split "$split" --num-workers "$DATA_WORKERS" --reference-pairs
  "$STAGE2_PY" -u -m scripts.cache_radar_pruner_stage1 \
    --vod-root "$VOD" --data-cache-root "$FIXED" --output-root "$SUPPORT" --split "$split" \
    --radar-variant "$VARIANT" --radius-m 1.6 --min-distinct-radar-voxels 6 --num-workers "$DATA_WORKERS"
  "$STAGE2_PY" -u -m scripts.pointnetpp_stage2_radar_data \
    --vod-root "$VOD" --cache-root "$RADAR" --split "$split" --min-distinct-radar-voxels 6
done
"$STAGE2_PY" -u -m scripts.cache_stage2_partial_loss \
  --vod-root "$VOD" --data-cache-root "$FIXED" --output-root "$FAULTS" \
  --split all --seed 3103 --num-workers "$DATA_WORKERS" --max-cache-gib "$FAULT_CACHE_GIB"
"$STAGE2_PY" -u -m scripts.cache_stage2_fault_regions \
  --vod-root "$VOD" --data-cache-root "$FIXED" --faulty-root "$FAULTS" \
  --output-root "$REGIONS" --split all
"$STAGE2_PY" -u "$HERE/cache_stage2_active_reconstruction.py" \
  --vod-root "$VOD" --cache-root "$CACHE" --workers "$DATA_WORKERS" --split all --parent-stride 1
if [[ "$MODE" == cache ]]; then
  printf '\nHeRCULES caches ready: %s\n' "$CACHE"
  exit 0
fi

printf '\n[3/5] Train the clean LiDAR autoencoder and both VoxelNet conditioners\n'
export BASE CACHE VOD WORKERS
export STAGE2_CODE="$CODE"
OUT="$OUT/autoencoders" FINE_GRID=1 EPOCHS="$AE_EPOCHS" LIDAR_AE_RADAR_VARIANT="$VARIANT" \
  bash "$CODE/scripts/train_stage2_voxel_autoencoders_ubuntu.sh"

export OUT BATCH_SIZE STAGE2_EPOCHS
export SPCONV_LEVELS=3 SPCONV_WIDE=1 SPCONV_INITIAL_WIDTH=64 SPCONV_ONE_DOWNSAMPLE=0
export LIDAR_FEATURE_ADAPTER=1 RADAR_ONLY_FEATURES=0
export DIFFUSION_CHANNELS=128 STEPS=1 GRADIENT_STEPS=1 POINT_OFFSETS=0 RADAR_ABLATION=B
export RADAR_FIXED_IN_GATE_THRESHOLD=0.5
unset RADAR_GROUND_CONFIG RADAR_BENCHMARK_DIR

printf '\n[4/5] Prepare ground-free radar targets for each split\n'
PREPARE_RADAR_TARGETS=1 bash "$CODE/scripts/run_stage2_fine_grid_ubuntu.sh" spconv-divisor1-offset

printf '\n[5/5] Train the one-step radar model and evaluate the selected checkpoint\n'
PREPARE_RADAR_TARGETS=0 bash "$CODE/scripts/run_stage2_fine_grid_ubuntu.sh" spconv-divisor1-offset
printf '\nHeRCULES results: %s\n' "$OUT"
