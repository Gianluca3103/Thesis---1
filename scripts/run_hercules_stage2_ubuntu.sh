#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BASE="${BASE:-/mnt/3D10B36523559581/Gianluca}"
RAW="${RAW:-/mnt/3D10B36523559581/HeRCULES}"
CODE="${STAGE2_CODE:-$HERE/..}"
HERCULES_RADAR_SWEEPS="${HERCULES_RADAR_SWEEPS:-20}"
case "$HERCULES_RADAR_SWEEPS" in
  20) default_work="$BASE/HeRCULES_Stage2" ;;
  40) default_work="$BASE/HeRCULES_Stage2_40sweeps" ;;
  *) printf 'HERCULES_RADAR_SWEEPS must be 20 or 40\n' >&2; exit 2 ;;
esac
WORK="${WORK:-$default_work}"
MODE="${1:-run}"
WORKERS="${WORKERS:-4}"
DATA_WORKERS="${DATA_WORKERS:-8}"
RADAR_SUPPORT_WORKERS="${RADAR_SUPPORT_WORKERS:-$DATA_WORKERS}"
AE_EPOCHS="${AE_EPOCHS:-100}"
STAGE2_EPOCHS="${STAGE2_EPOCHS:-100}"
BATCH_SIZE="${BATCH_SIZE:-2}"
FAULT_CACHE_GIB="${FAULT_CACHE_GIB:-100}"
BENCHMARK="${BENCHMARK:-0}"

options=()
case "$MODE" in
  plan) options=(--plan-only) ;;
  smoke)
    WORK="$WORK/smoke"
    options=(--limit-per-recording 4)
    AE_EPOCHS=1
    STAGE2_EPOCHS=1
    ;;
  cache|run|train) ;;
  *) printf 'Usage: %s [plan|smoke|cache|run|train]\n' "$0" >&2; exit 2 ;;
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
       --workers "$DATA_WORKERS" --doppler-sign "${DOPPLER_SIGN:-auto}"
       --radar-sweeps "$HERCULES_RADAR_SWEEPS" "${options[@]}")
if [[ "$MODE" == plan ]]; then
  exec "${adapt[@]}"
fi

mkdir -p "$WORK" "$CACHE"
exec 9>"$WORK/run.lock"
flock -n 9 || { printf 'A run is already using %s\n' "$WORK" >&2; exit 1; }
exec > >(tee -a "$WORK/pipeline.log") 2>&1
VARIANT="radar_${HERCULES_RADAR_SWEEPS}frames_verified_doppler_radial"
FIXED="$CACHE/fixed_frames"
SUPPORT="$CACHE/radar_support6vox_1p6m"
FAULTS="$CACHE/partial_loss_faults"
REGIONS="$CACHE/fault_regions"
RADAR="$CACHE/radar_filtered_cache6vox_1p6m"
df -hP "$RAW" "$WORK"

if [[ "$MODE" != train ]]; then
  printf '\n[1/5] Align %s Continental sweeps per single-scan Aeva frame\n' "$HERCULES_RADAR_SWEEPS"
  "${adapt[@]}"

  printf '\n[2/5] Build the VoD-format fixed frames, radar support, faults and gates\n'
  for split in train val test; do
    "$STAGE2_PY" -u -m scripts.cache_crossmodal_fixed_frames \
      --vod-root "$VOD" --cache-root "$FIXED" --radar-variant "$VARIANT" \
      --split "$split" --num-workers "$DATA_WORKERS" --reference-pairs
    "$STAGE2_PY" -u -m scripts.cache_radar_pruner_stage1 \
      --vod-root "$VOD" --data-cache-root "$FIXED" --output-root "$SUPPORT" --split "$split" \
      --radar-variant "$VARIANT" --radius-m 1.6 --min-distinct-radar-voxels 6 \
      --num-workers "$RADAR_SUPPORT_WORKERS"
    "$STAGE2_PY" -u -m scripts.pointnetpp_stage2_radar_data \
      --vod-root "$VOD" --cache-root "$RADAR" --split "$split" --radar-variant "$VARIANT" \
      --min-distinct-radar-voxels 6
  done
  "$STAGE2_PY" -u -m scripts.cache_stage2_partial_loss \
    --vod-root "$VOD" --data-cache-root "$FIXED" --output-root "$FAULTS" \
    --split all --radar-variant "$VARIANT" --seed 3103 --num-workers "$DATA_WORKERS" \
    --max-cache-gib "$FAULT_CACHE_GIB"
  "$STAGE2_PY" -u -m scripts.cache_stage2_fault_regions \
    --vod-root "$VOD" --data-cache-root "$FIXED" --faulty-root "$FAULTS" \
    --output-root "$REGIONS" --split all --radar-variant "$VARIANT"
  "$STAGE2_PY" -u "$HERE/cache_stage2_active_reconstruction.py" \
    --vod-root "$VOD" --cache-root "$CACHE" --workers "$DATA_WORKERS" --split all --parent-stride 1
  if [[ "$MODE" == cache ]]; then
    printf '\nHeRCULES caches ready: %s\n' "$CACHE"
    exit 0
  fi
else
  "$STAGE2_PY" -c '
import json, sys
from pathlib import Path
plan = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if plan["sweeps"] != int(sys.argv[2]):
    raise SystemExit("Existing pairs use {} radar sweeps".format(plan["sweeps"]))
' "$VOD/dataset_plan.json" "$HERCULES_RADAR_SWEEPS"
  for split in train val test; do
    for root in "$FIXED" "$SUPPORT" "$FAULTS" "$REGIONS" "$RADAR"; do
      if [[ ! -s "$root/$split/manifest.json" ]]; then
        printf 'Missing cache manifest at %s\n' "$root/$split/manifest.json" >&2
        exit 1
      fi
    done
    if [[ ! -s "$REGIONS/$split/regions.json" ]]; then
      printf 'Missing cached injector footprints for %s\n' "$split" >&2
      exit 1
    fi
  done
fi

export BASE CACHE VOD WORKERS
export STAGE2_CODE="$CODE"
ae_mode=all
ae_root="$OUT/autoencoders"
unset REUSE_PRETRAINED_LIDAR
if [[ -n "${HERCULES_REUSE_LIDAR_FROM:-}" || -f "$ae_root/lidar_transfer.json" ]]; then
  source_pair=()
  if [[ -n "${HERCULES_REUSE_LIDAR_FROM:-}" ]]; then
    source_pair=(--source "$HERCULES_REUSE_LIDAR_FROM")
  fi
  "$STAGE2_PY" -m scripts.reuse_stage2_lidar_checkpoints --target "$ae_root" "${source_pair[@]}"
  ae_mode=radar
  export REUSE_PRETRAINED_LIDAR=1
  printf '\n[3/5] Reuse frozen LiDAR checkpoints and train the radar VoxelNet\n'
else
  printf '\n[3/5] Train the clean LiDAR autoencoder and both VoxelNet conditioners\n'
fi
if [[ ! -f "$ae_root/.complete" ]]; then
  OUT="$ae_root" FINE_GRID=1 EPOCHS="$AE_EPOCHS" LIDAR_AE_RADAR_VARIANT="$VARIANT" \
    bash "$CODE/scripts/train_stage2_voxel_autoencoders_ubuntu.sh" "$ae_mode"
  touch "$ae_root/.complete"
fi

export OUT BATCH_SIZE STAGE2_EPOCHS
export SPCONV_LEVELS=3 SPCONV_WIDE=0 SPCONV_ONE_DOWNSAMPLE=0
export LIDAR_FEATURE_ADAPTER=1 RADAR_ONLY_FEATURES=0
export DIFFUSION_CHANNELS=128 STEPS=1 GRADIENT_STEPS=1 POINT_OFFSETS=0 RADAR_ABLATION=B
export RADAR_FIXED_IN_GATE_THRESHOLD=0.5 RADAR_GROUND_CACHE="$CACHE/radar_ground_targets"
export RADAR_EXACT_IN_GATE_ONLY="${RADAR_EXACT_IN_GATE_ONLY:-1}"
unset SPCONV_INITIAL_WIDTH RADAR_GROUND_CONFIG RADAR_BENCHMARK_DIR RADAR_SWEEP_EPOCH

printf '\n[4/5] Prepare ground-free radar targets for each split\n'
RADAR_GROUND_MASK_ONLY=1 PREPARE_RADAR_TARGETS=1 \
  bash "$CODE/scripts/run_stage2_fine_grid_ubuntu.sh" spconv-divisor1-offset

printf '\n[5/5] Train the one-step radar model and evaluate the selected checkpoint\n'
if [[ ( "$MODE" == run || "$MODE" == train ) && "$BENCHMARK" == 1 ]]; then
  report="$OUT/benchmark-latest.json"
  if [[ ! -s "$report" ]]; then
    PREPARE_RADAR_TARGETS=0 "$STAGE2_PY" -u -m scripts.benchmark_stage2_fine_grid \
      --base "$BASE" --spconv-levels 3 --launcher-mode spconv-divisor1-offset \
      --batch-sizes 1 2 4 8 12 16 24 --frames 384 --report "$report"
  fi
  settings=$("$STAGE2_PY" -c '
import json, sys
with open(sys.argv[1]) as file:
    best = json.load(file)["selected"]
print(best["batch_size"], best["workers"], "on" if best["activation_checkpoint"] else "off")
' "$report")
  read -r BATCH_SIZE WORKERS RADAR_ACTIVATION_CHECKPOINT <<< "$settings"
  export BATCH_SIZE WORKERS RADAR_ACTIVATION_CHECKPOINT
fi
PREPARE_RADAR_TARGETS=0 bash "$CODE/scripts/run_stage2_fine_grid_ubuntu.sh" spconv-divisor1-offset
printf '\nHeRCULES results: %s\n' "$OUT"
