#!/usr/bin/env bash
# Evaluate already exported A/B/C repairs. No detector or reconstruction training.
set -euo pipefail
SSD1=${SSD1:-/mnt/3D10B36523559581}
mountpoint -q "$SSD1" || { echo "SSD1 is not mounted"; exit 1; }
BASE=${BASE:-"$SSD1/Gianluca"}
export ROOT=${ROOT:-"$BASE/VoD_Fog_Official_L4DR"}
export SUITE="$ROOT/unified_L4_radar5_losses_v1"
export DETECTOR=${DETECTOR:-"$BASE/Object_Detection/SVEFusion"}
export VOD=${VOD:-"$SSD1/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC"}
SRC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
ORIGINAL="$ROOT/tools/model-e07530fd24d7d844a7da7d1377b7fbe2bdd7be22/Object_Detection/SVEFusion"
D="$DETECTOR/upstream"
PY="$DETECTOR/env/bin/python"
DEST="$SUITE/detection"
RUNTIME="$DEST/runtime"
for f in "$PY" "$VOD/lidar/ImageSets/val.txt" "$ORIGINAL/experiment.py" \
         "$SUITE"/{wbce,bce,wbce_offset}/repairs/policy.json; do
    test -s "$f" || { echo "Missing file $f"; exit 1; }
done
mkdir -p "$RUNTIME"/{cuda,numba,torch}
exec 8>>"$DEST/run.lock"
flock -n 8 || { echo "Waiting for the active A/B/C evaluation to finish"; flock 8; }
export TMPDIR=/dev/shm TEMP=/dev/shm TMP=/dev/shm
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export DETECTOR_WORKERS=${DETECTOR_WORKERS:-2}
export XDG_CACHE_HOME="$RUNTIME" CUDA_CACHE_PATH="$RUNTIME/cuda" TORCH_HOME="$RUNTIME/torch"
export NUMBA_CACHE_DIR="$RUNTIME/numba"
export PYTHONPATH="$D:$D/tools:$ORIGINAL:$SRC"
cd "$D/tools"
echo "Frozen A/B/C detector evaluation | $(date -Is) | $DEST"
exec "$PY" -u -m vod_wide.loss_detection "$@"
