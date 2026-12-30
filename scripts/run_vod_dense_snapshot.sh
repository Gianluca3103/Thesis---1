#!/usr/bin/env bash
# Evaluate one retained EMA. Does not take the R2 training lock or change trainer files.
set -euo pipefail
n=${1:-5}
h=${2:-5}
epoch=${3:-14}
[[ "$n" =~ ^(5|20)$ && "$h" =~ ^(5|10)$ && "$epoch" =~ ^[1-9][0-9]*$ ]] ||
    { echo "Usage: bash $0 RADAR_SWEEPS FUTURE_SCANS EPOCH"; exit 2; }
SSD1=${SSD1:-/mnt/3D10B36523559581}
SSD2=${SSD2:-/media/arrubuntu20/SSD_2}
mountpoint -q "$SSD1" || { echo "SSD1 is not mounted at $SSD1"; exit 1; }
export BASE=${BASE:-"$SSD1/Gianluca"}
export ROOT=${ROOT:-"$BASE/VoD_Fog_Official_L4DR"}
export OLD="$ROOT/experiment_A_r2_5f"
export MILD_RUN="$ROOT/experiment_A_l4dr_range_v1"
export L4_SOURCE="$ROOT/experiment_A_l4dr_L4_only_v1"
export DENSE="$ROOT/experiment_A_l4dr_L4_future16_v1"
export VOD=${VOD:-"$SSD1/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC"}
export DETECTOR=${DETECTOR:-"$BASE/Object_Detection/SVEFusion"}
SRC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
AURA=${AURA_STAGE:-"$SSD2/FZI_AURA_AEVA_Stage2"}
MODEL="$L4_SOURCE/r2-source"
ORIGINAL="$ROOT/tools/model-e07530fd24d7d844a7da7d1377b7fbe2bdd7be22"
D="$DETECTOR/upstream"
LIVE="$DENSE/radar$n/future$h"
SNAP="$DENSE/snapshots/epoch$epoch"
RUNTIME="$SNAP/runtime"
test -s "$LIVE/experiment.json" || { echo "No dense R2 training in $LIVE"; exit 1; }
mkdir -p "$RUNTIME"/{cuda,numba,torch}
exec 8>>"$DENSE/snapshots/evaluation.lock"
flock -n 8 || { echo "Another snapshot is being evaluated"; exit 1; }
export TMPDIR=/dev/shm TEMP=/dev/shm TMP=/dev/shm
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DETECTOR_WORKERS=2
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export XDG_CACHE_HOME="$RUNTIME" CUDA_CACHE_PATH="$RUNTIME/cuda" TORCH_HOME="$RUNTIME/torch"
export NUMBA_CACHE_DIR="$RUNTIME/numba"
echo "VoD L4 | radar$n +$h | requested EMA epoch $epoch | $(date -Is)"
stage() (
    source "$BASE/stage2-clean/env.sh" || exit 1
    set -euo pipefail
    cd "$MODEL"
    export STAGE2_CODE="$MODEL"
    export PYTHONPATH="$MODEL:$SRC:$ROOT/runtime/deps:$AURA/runtime/fog-b-python:$AURA/runtime/fov-python:$SSD2/FZI_AURA_AEVA_Localization/python:$AURA/python:$AURA/python-deps${PYTHONPATH:+:$PYTHONPATH}"
    export TMPDIR=/dev/shm TMP=/dev/shm TEMP=/dev/shm PYTHONNOUSERSITE=1
    "$STAGE2_PY" -u -m vod_wide.dense_snapshot "$1" "$n" "$h" "$epoch"
)
stage pin
df -hP "$ROOT" /dev/shm
stage reconstruct
echo "Geometry $SNAP/radar$n/future$h/official.csv"
cd "$D/tools"
export PYTHONPATH="$D:$D/tools:$ORIGINAL/Object_Detection/SVEFusion:$SRC"
failed=()
for name in PP_lidar SVEFusion L4DR; do
    echo "Frozen $name | batch 1 | $(date -Is)"
    "$DETECTOR/env/bin/python" -u -m vod_wide.dense_snapshot "$name" "$n" "$h" "$epoch" || failed+=("$name")
done
echo "Detection $SNAP/detection/radar$n/future$h/comparison.csv"
if (( ${#failed[@]} )); then
    echo "Failed detectors ${failed[*]}. Fix and rerun to reuse completed results."
    exit 1
fi
echo "Finished epoch $epoch snapshot. Training files are unchanged."
