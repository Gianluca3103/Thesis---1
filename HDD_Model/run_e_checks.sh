#!/usr/bin/env bash
# Keep all diagnostic and grouped-split runs separate from the original AURA training.
set -euo pipefail
SSD2=${AURA_DRIVE:-/media/arrubuntu20/SSD_2}
mountpoint -q "$SSD2" || { echo "SSD2 is not mounted at $SSD2"; exit 1; }
WORK="$SSD2/FZI_AURA_AEVA_Stage2"
SRC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
test -s "$WORK/cache/manifest.json" || { echo "Missing cache manifest in $WORK"; exit 1; }
mkdir -p "$WORK/tmp" "$WORK/runtime/cuda" "$WORK/diagnostics"
export TMPDIR="$WORK/tmp" TMP="$WORK/tmp" TEMP="$WORK/tmp"
export BASE=/mnt/3D10B36523559581/Gianluca
if [[ -r "$SSD2/stage2-clean/env.sh" ]]; then export BASE="$SSD2"; fi
exec 9>>"$WORK/.pipeline.lock"
if ! flock -n 9; then
  echo "Waiting for the current AURA job to finish"
  flock 9
fi
source "$BASE/stage2-clean/env.sh"
cd "$SRC"
export TMPDIR="$WORK/tmp" TMP="$WORK/tmp" TEMP="$WORK/tmp"
export PYTHONPATH="$SRC${PYTHONPATH:+:$PYTHONPATH}" STAGE2_CODE="$SRC" PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$WORK/runtime" CUDA_CACHE_PATH="$WORK/runtime/cuda" TORCH_HOME="$WORK/runtime/torch"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="${AURA_GPU:-0}"
ulimit -Sn 8192 2>/dev/null || true
df -hP "$WORK"
action=${1:-check}
if (( $# )); then shift; fi
case "$action" in
  check|split|train-grouped)
    "$STAGE2_PY" -u -m HDD_Model.recording_split --work "$WORK"
    ;;
  fit) ;;
  *) echo "Use check, split, fit or train-grouped"; exit 2 ;;
esac
if [[ "$action" == split ]]; then exit 0; fi
if [[ "$action" == check || "$action" == fit ]]; then
  exec "$STAGE2_PY" -u -m HDD_Model.context_e_fit --work "$WORK" "$@"
fi
if (( $# )); then echo "train-grouped takes no extra arguments"; exit 2; fi

# Grouped split starts with its own encoders and optimizer. Never load the original E.
GROUP="$WORK/unseen_recordings_v1"
CACHE="$GROUP/cache"
DIGEST=$(sha256sum "$CACHE/manifest.json" | cut -d' ' -f1)
INDEX="$GROUP/ssd_index/$DIGEST"
test -s "$INDEX/source.json" || { echo "Missing grouped SSD index at $INDEX"; exit 1; }
MODELS="$GROUP/aeva20_5_5_100_x0_t999/models"
for phase in clean faulty radar; do
  epochs=5
  if [[ "$phase" == radar ]]; then epochs=100; fi
  "$STAGE2_PY" -u -m HDD_Model.train "$phase" --cache "$CACHE" --ssd-index "$INDEX" \
    --output "$MODELS" --encoder-epochs "$epochs" --batch-size 4 --workers 2
done
"$STAGE2_PY" -u -m HDD_Model.train_scene_context --work "$GROUP" \
  --epochs 5 --batch-size 4 --workers 2 --skip-test
"$STAGE2_PY" -u -m HDD_Model.train spconv --cache "$CACHE" --ssd-index "$INDEX" \
  --encoders "$MODELS/autoencoders" --output "$GROUP/aeva20_5_5_100_x0_Context_E/models" \
  --scene-context E --epochs 60 --batch-size 4 --workers 2 --iou-patience 5 \
  --activation-checkpoint --k-reuse --spconv-speed batched --seed 3103 --lr 0.0001 \
  --ema-decay 0.999 --occupied-weight 3.5 --report-thresholds
