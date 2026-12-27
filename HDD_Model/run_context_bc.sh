#!/usr/bin/env bash
# Execute from a pinned AURA source tree on SSD2. Existing K/B/C runs are read-only.
set -euo pipefail

ACTION=${1:-encoder}
case "$ACTION" in
  encoder|B|C|E|both|all|finish-b|tolerance|no-diffusion|compare-controls|compare-e) ;;
  *) echo "Usage: bash run_context_bc.sh [encoder|B|C|E|both|all|finish-b|tolerance|no-diffusion|compare-controls|compare-e]"; exit 2 ;;
esac
SSD2=${AURA_DRIVE:-/media/arrubuntu20/SSD_2}
mountpoint -q "$SSD2" || { echo "SSD2 is not mounted at $SSD2"; exit 1; }
WORK="$SSD2/FZI_AURA_AEVA_Stage2"
SRC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
AE="$WORK/aeva20_5_5_100_x0_t999/models/autoencoders"
CODEC="$WORK/aeva20_5_5_100_x0_scene_encoder"
CACHE="$WORK/cache"
test -s "$CACHE/manifest.json" || { echo "Missing AURA manifest at $CACHE"; exit 1; }
INDEX="$WORK/ssd_index/$(sha256sum "$CACHE/manifest.json" | cut -d' ' -f1)"
for split in train val test; do
  test -d "$INDEX/$split" || { echo "Missing index at $INDEX/$split"; exit 1; }
done
for encoder in clean_lidar faulty_lidar_voxel; do
  test -s "$AE/$encoder/best.ckpt" || { echo "Missing $AE/$encoder/best.ckpt"; exit 1; }
done
mkdir -p "$WORK/tmp" "$WORK/runtime/cuda" "$WORK/context_logs" "$SSD2/Gianluca"
export TMPDIR="$WORK/tmp" TEMP="$WORK/tmp" TMP="$WORK/tmp"
export BASE=/mnt/3D10B36523559581/Gianluca
if [[ -r "$SSD2/stage2-clean/env.sh" ]]; then export BASE="$SSD2"; fi
source "$BASE/stage2-clean/env.sh"
set -euo pipefail
cd "$SRC"
export STAGE2_CODE="$SRC" PYTHONPATH="$SRC${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$WORK/tmp" TEMP="$WORK/tmp" TMP="$WORK/tmp"
export CUDA_CACHE_PATH="$WORK/runtime/cuda" TORCH_HOME="$WORK/runtime/torch" XDG_CACHE_HOME="$WORK/runtime"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="${AURA_GPU:-0}"
ulimit -Sn 8192 2>/dev/null || true
df -hP "$WORK"
if [[ "$ACTION" == finish-b ]]; then
  exec 8>>"$WORK/.context_handoff.lock"
  flock -n 8 || { echo "A context handoff is already running"; exit 1; }
  test -s "$CODEC/best.ckpt" && test -s "$AE/radar_voxel/best.ckpt" || {
    echo "Missing context or radar encoder"; exit 1;
  }
  test -s "$WORK/aeva20_5_5_100_x0_Context_B/models/spconv/last.ckpt" || {
    echo "No Context B checkpoint found"; exit 1;
  }
fi
exec 9>>"$WORK/.pipeline.lock"
if ! flock -n 9; then
  [[ "$ACTION" == finish-b ]] || { echo "Another AURA job holds the pipeline lock"; exit 1; }
  "$STAGE2_PY" -u -m HDD_Model.context_handoff "$WORK" || {
    echo "Handoff failed. No replacement trainer started."; exit 1;
  }
  flock -w 120 9 || { echo "Pipeline still locked. No new trainer started."; exit 1; }
fi
if [[ "$ACTION" == tolerance ]]; then
  shift
  exec "$STAGE2_PY" -u -m HDD_Model.context_tolerance --work "$WORK" "$@"
fi
if [[ "$ACTION" == encoder || "$ACTION" == all ]]; then
  echo "Training the full-view context encoder and decoder on measured LiDAR"
  "$STAGE2_PY" -u -m HDD_Model.train_scene_context --work "$WORK" \
    --epochs "${SCENE_EPOCHS:-5}" --batch-size "${SCENE_BATCH:-4}" --workers "${AURA_WORKERS:-2}" \
    2>&1 | tee -a "$WORK/context_logs/encoder.log"
  if [[ "$ACTION" == encoder ]]; then exit 0; fi
fi
test -s "$CODEC/best.ckpt" || { echo "Run the encoder phase first"; exit 1; }
test -s "$AE/radar_voxel/best.ckpt" || { echo "Missing radar VoxelNet"; exit 1; }
case "$ACTION" in
  no-diffusion) variants=(C_direct C_refine4) ;;
  compare-controls|compare-e) variants=() ;;
  B|C|E) variants=("$ACTION") ;;
  *) variants=(B C) ;;
esac
for variant in "${variants[@]}"; do
  controls=()
  if [[ "$ACTION" == finish-b && "$variant" == B ]]; then
    controls+=(--evaluate-only)
  elif [[ "$variant" != B ]]; then
    controls+=(--iou-patience "${CONTEXT_C_PATIENCE:-5}")
  fi
  RUN="$WORK/aeva20_5_5_100_x0_Context_$variant"
  echo "Context $variant | frozen full-view encoder | $(date -Is)"
  "$STAGE2_PY" -u -m HDD_Model.train spconv --cache "$CACHE" --ssd-index "$INDEX" \
    --encoders "$AE" --output "$RUN/models" --scene-context "$variant" \
    --epochs "${CONTEXT_EPOCHS:-60}" --batch-size "${CONTEXT_BATCH:-4}" --workers "${AURA_WORKERS:-2}" \
    --activation-checkpoint --k-reuse --spconv-speed batched --seed 3103 --lr 0.0001 \
    --ema-decay 0.999 --occupied-weight 3.5 --report-thresholds \
    --best-copy "$SSD2/Gianluca/Context_$variant.ckpt" "${controls[@]}" \
    2>&1 | tee -a "$WORK/context_logs/Context_$variant.log"
done
if [[ "$ACTION" == no-diffusion || "$ACTION" == compare-controls ]]; then
  "$STAGE2_PY" -u -m HDD_Model.context_tolerance --work "$WORK" --compare-controls \
    --workers "${AURA_WORKERS:-2}" 2>&1 | tee -a "$WORK/context_logs/compare_controls.log"
elif [[ "$ACTION" == E || "$ACTION" == compare-e ]]; then
  "$STAGE2_PY" -u -m HDD_Model.context_tolerance --work "$WORK" --compare-e \
    --workers "${AURA_WORKERS:-2}" 2>&1 | tee -a "$WORK/context_logs/compare_e.log"
fi
