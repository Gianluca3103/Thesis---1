#!/usr/bin/env bash
(
  set -euo pipefail

  SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
  HELPER="$SCRIPT_DIR/cache_stage2_active_reconstruction.py"
  if [[ ! -s "$HELPER" ]]; then
    printf 'Missing gate exporter beside the launcher at %s\n' "$HELPER" >&2
    exit 1
  fi
  BASE="${BASE:-$HOME}"
  source "$BASE/stage2-clean/env.sh"
  VOD="${VOD:-$BASE/../View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC}"
  CACHE="${CACHE:-$BASE/Cache}"
  WORKERS="${WORKERS:-8}"
  VARIANT=radar_20frames_verified_doppler_radial
  PY="$STAGE2_PY"

  if [[ -d "$VOD/view_of_delft_PUBLIC/lidar" ]]; then VOD="$VOD/view_of_delft_PUBLIC"; fi
  if [[ ! -d "$VOD/lidar/ImageSets" || ! -d "$VOD/radar" || ! -d "$VOD/radar_5frames" ]]; then
    printf 'Expected the raw VoD LiDAR, radar and radar_5frames under %s\n' "$VOD" >&2
    exit 1
  fi
  VOD="$(realpath -e "$VOD")"
  mkdir -p "$CACHE"
  export TMPDIR=/tmp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CROSSMODAL_GPU_NEIGHBORS=0
  cd "$STAGE2_REPO"
  df -hP "$VOD" "$CACHE"

  for SPLIT in train val test; do
    "$PY" -u -m scripts.generate_vod_accumulated_radar \
      --vod-root "$VOD" --stack-sizes 20 --split "$SPLIT" \
      --alignment-source official-5 --output-suffix verified \
      --isolate-split-history --no-basic-validity-filter --num-workers "$WORKERS"
    "$PY" -u -m scripts.generate_vod_doppler_radar \
      --vod-root "$VOD" --split "$SPLIT" --output-variant "$VARIANT" \
      --frame-period-s 0.10022 --doppler-sign 1 --num-workers "$WORKERS"
    "$PY" -u -m scripts.cache_crossmodal_fixed_frames \
      --vod-root "$VOD" --cache-root "$CACHE/fixed_frames" --split "$SPLIT" \
      --radar-variant "$VARIANT" --num-workers "$WORKERS"
    "$PY" -u -m scripts.cache_radar_pruner_stage1 \
      --vod-root "$VOD" --data-cache-root "$CACHE/fixed_frames" \
      --output-root "$CACHE/radar_support6vox_1p6m" --split "$SPLIT" \
      --radar-variant "$VARIANT" --radius-m 1.6 --min-distinct-radar-voxels 6 \
      --num-workers "$WORKERS"
    "$PY" -u -m scripts.pointnetpp_stage2_radar_data \
      --vod-root "$VOD" --cache-root "$CACHE/radar_filtered_cache6vox_1p6m" \
      --split "$SPLIT" --min-distinct-radar-voxels 6
  done

  "$PY" -u -m scripts.cache_stage2_partial_loss \
    --vod-root "$VOD" --data-cache-root "$CACHE/fixed_frames" \
    --output-root "$CACHE/partial_loss_faults" --split all --seed 3103 \
    --num-workers "$WORKERS" --max-cache-gib "${FAULT_CACHE_GIB:-5}"
  "$PY" -u -m scripts.cache_stage2_fault_regions \
    --vod-root "$VOD" --data-cache-root "$CACHE/fixed_frames" \
    --faulty-root "$CACHE/partial_loss_faults" --output-root "$CACHE/fault_regions" --split all

  "$PY" -u "$HELPER" --vod-root "$VOD" --cache-root "$CACHE" --workers "$WORKERS" --split all
  du -sh "$CACHE"
  printf 'Stage II caches: %s\n' "$CACHE"
)
