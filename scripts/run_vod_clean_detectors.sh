#!/usr/bin/env bash
# No downloads, no R2 refit. Use the existing SVEFusion environment and clear VoD scans.
set -euo pipefail
action=${1:-all}
n=${2:-5}
h=${3:-5}
epoch=${4:-14}
case "$action" in
    all|find|train|score) ;;
    *) echo "Use all, find, train or score"; exit 2 ;;
esac
[[ "$n" =~ ^(5|20)$ && "$h" =~ ^(5|10)$ && "$epoch" =~ ^[1-9][0-9]*$ ]] ||
    { echo "Expected radar 5/20, future 5/10, epoch > 0"; exit 2; }
SSD1=${SSD1:-/mnt/3D10B36523559581}
export SSD2=${SSD2:-/media/arrubuntu20/SSD_2}
mountpoint -q "$SSD1" || { echo "SSD1 is not mounted at $SSD1"; exit 1; }
BASE=${BASE:-"$SSD1/Gianluca"}
export ROOT=${ROOT:-"$BASE/VoD_Fog_Official_L4DR"}
export DETECTOR=${DETECTOR:-"$BASE/Object_Detection/SVEFusion"}
export VOD=${VOD:-"$SSD1/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC"}
export CLEAN_WORK="$ROOT/clean_detectors_v1"
SRC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
ORIGINAL="$ROOT/tools/model-e07530fd24d7d844a7da7d1377b7fbe2bdd7be22"
D="$DETECTOR/upstream"
PY="$DETECTOR/env/bin/python"
DENSE="$ROOT/experiment_A_l4dr_L4_future16_v1"
SNAP="$DENSE/snapshots/epoch$epoch"
RUNTIME="$CLEAN_WORK/runtime"
for f in "$PY" "$VOD/lidar/ImageSets/"{train,val}.txt "$ORIGINAL/Object_Detection/SVEFusion/experiment.py" \
         "$D"/tools/cfgs/VoD_models/{SVEFusion,PP_lidar}.yaml; do
    test -s "$f" || { echo "Missing file $f"; exit 1; }
done
mkdir -p "$RUNTIME"/{cuda,numba,torch}
exec 8>>"$CLEAN_WORK/job.lock"
flock -n 8 || { echo "A clean detector job is already active"; exit 1; }
export TMPDIR=/dev/shm TEMP=/dev/shm TMP=/dev/shm
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export XDG_CACHE_HOME="$RUNTIME" CUDA_CACHE_PATH="$RUNTIME/cuda" TORCH_HOME="$RUNTIME/torch"
export NUMBA_CACHE_DIR="$RUNTIME/numba"
export PYTHONPATH="$D:$D/tools:$ORIGINAL/Object_Detection/SVEFusion:$SRC"
cd "$D/tools"
run_detector() {
    "$PY" -u -m vod_wide.clean_detectors "$1" "$n" "$h" "$epoch"
}
echo "Clean detector job | $action | radar$n +$h | R2 epoch $epoch | $(date -Is)"
df -hP "$ROOT" /dev/shm
if [[ -f "$SNAP/evaluation.log" ]]; then
    echo "Prior snapshot errors, if any"
    grep -E 'Error:|Exception:|CUDA out of memory|No completed frozen' "$SNAP/evaluation.log" | tail -12 || true
fi
found=0
if [[ "$action" != train ]]; then
    if run_detector find; then
        found=1
    else
        rc=$?
        if ((rc != 3)); then exit "$rc"; fi
        echo "No verified SVEFusion weights available. SVEFusion training is disabled."
    fi
    if [[ "$action" == find ]]; then exit 0; fi
fi
exec 9>>"$ROOT/experiment-A.lock"
flock -n 9 || { echo "Waiting for the running VoD experiment to release the GPU"; flock 9; }
if [[ -d "$DENSE/snapshots" ]]; then
    exec 7>>"$DENSE/snapshots/evaluation.lock"
    flock -n 7 || { echo "Waiting for snapshot evaluation"; flock 7; }
fi
if [[ -d "$DENSE/detection" ]]; then
    exec 6>>"$DENSE/detection/run.lock"
    flock -n 6 || { echo "Waiting for the detector watcher"; flock 6; }
fi
failed=()
if [[ "$action" == all || "$action" == score ]]; then
    if [[ ! -s "$SNAP/radar$n/future$h/official.json" ]]; then
        echo "Missing completed snapshot in $SNAP/radar$n/future$h"
        exit 1
    fi
    if ((found)); then
        run_detector SVEFusion || failed+=("SVEFusion")
    else
        failed+=("SVEFusion weights missing")
    fi
fi
if [[ "$action" == all || "$action" == train ]]; then
    echo "Starting or resuming PointPillars on clean VoD"
    run_detector train
    if [[ "$action" == train ]]; then exit 0; fi
fi
run_detector PP_lidar || failed+=("PP_lidar")
echo "Comparison $SNAP/clean_detectors/detection/radar$n/future$h/comparison.csv"
if (( ${#failed[@]} )); then
    echo "Incomplete comparisons: ${failed[*]}. Completed results have been kept."
    exit 1
fi
echo "Finished $(date -Is)"
