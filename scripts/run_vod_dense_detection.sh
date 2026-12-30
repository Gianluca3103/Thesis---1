#!/usr/bin/env bash
# Can start at any point during or after scripts/run_vod_l4_future.sh.
set -euo pipefail
mode=${1:-watch}
case "$mode" in
    watch|serial) ;;
    *) echo "Use watch for concurrent evaluation or serial to wait for R2"; exit 2 ;;
esac
SSD1=${SSD1:-/mnt/3D10B36523559581}
mountpoint -q "$SSD1" || { echo "SSD1 is not mounted at $SSD1"; exit 1; }
BASE=${BASE:-"$SSD1/Gianluca"}
ROOT=${ROOT:-"$BASE/VoD_Fog_Official_L4DR"}
export OLD="$ROOT/experiment_A_r2_5f"
export MILD_RUN="$ROOT/experiment_A_l4dr_range_v1"
export DENSE="$ROOT/experiment_A_l4dr_L4_future16_v1"
export VOD=${VOD:-"$SSD1/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC"}
export DETECTOR=${DETECTOR:-"$BASE/Object_Detection/SVEFusion"}
SRC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
ORIGINAL="$ROOT/tools/model-e07530fd24d7d844a7da7d1377b7fbe2bdd7be22"
D="$DETECTOR/upstream"
PY="$DETECTOR/env/bin/python"
for file in "$OLD"/{ids,release}.json "$ORIGINAL/Object_Detection/SVEFusion/experiment.py" \
            "$PY" "$VOD/lidar/ImageSets/val.txt" "$D"/tools/cfgs/VoD_models/{SVEFusion,PP_lidar,L4DR}.yaml; do
    test -s "$file" || { echo "Missing local detector input $file"; exit 1; }
done
test -f "$DENSE/run.lock" || { echo "No dense R2 launch found in $DENSE"; exit 1; }
RUNTIME="$DENSE/detection/runtime"
mkdir -p "$RUNTIME"/{cuda,numba,torch}
exec 8>>"$DENSE/detection/run.lock"
flock -n 8 || { echo "The detector watcher is already running"; exit 1; }
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export TMPDIR=/dev/shm TEMP=/dev/shm TMP=/dev/shm
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export DETECTOR_WORKERS=${DETECTOR_WORKERS:-2}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export XDG_CACHE_HOME="$RUNTIME" CUDA_CACHE_PATH="$RUNTIME/cuda" TORCH_HOME="$RUNTIME/torch"
export NUMBA_CACHE_DIR="$RUNTIME/numba"
export PYTHONPATH="$D:$D/tools:$ORIGINAL/Object_Detection/SVEFusion:$SRC"
cd "$D/tools"
echo "VoD L4 detection | $mode | frozen models | batch 1 | $(date -Is)"
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=name,memory.free --format=csv
exec "$PY" -u -m vod_wide.dense_detection "$mode"
