#!/usr/bin/env bash
# No training. Respect the GPU lock used by the intensity suite.
set -euo pipefail
ssd=/mnt/3D10B36523559581
mountpoint -q "$ssd" || { echo "SSD1 is not mounted"; exit 1; }
base="$ssd/Gianluca"
export ROOT="$base/VoD_Fog_Official_L4DR"
export SUITE="$ROOT/unified_L4_radar5_losses_v1"
export VOD="$ssd/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC"
export DETECTOR="$base/Object_Detection/SVEFusion"
src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
original="$ROOT/tools/model-e07530fd24d7d844a7da7d1377b7fbe2bdd7be22/Object_Detection/SVEFusion"
py="$DETECTOR/env/bin/python"
run="$ROOT/unified_L4_radar5_intensity_v1"
out="$run/r1_detection_v1"
if [[ ${1:-} != worker ]]; then
    mkdir -p "$out"
    log="$out/evaluation.log"
    nohup bash "$src/scripts/run_vod_r1_detection.sh" worker >>"$log" 2>&1 </dev/null &
    pid=$!
    echo "PID $pid | $log"
    tail --pid="$pid" -n 12 -F "$log"
    wait "$pid"
    exit 0
fi
echo "R1 WBCE and R1 intensity | $(date -Is)"
exec 8>>"$out/job.lock"
flock -n 8 || { echo "R1 evaluation already running"; exit 1; }
exec 9>>"$ROOT/experiment-A.lock"
flock -n 9 || { echo "Waiting for the current VoD GPU job to finish"; flock 9; }
for f in "$py" "$original/experiment.py" "$SUITE/wbce/ids.json" "$SUITE/wbce/release.json" \
         "$run"/{r1_wbce,r1_intensity}/{repairs/policy.json,repairs/01248.npz,r2/results.json}; do
    test -s "$f" || { echo "Missing $f. Complete both R1 exports first."; exit 1; }
done
mkdir -p "$out/runtime"/{cuda,numba,torch}
export TMPDIR=/dev/shm TEMP=/dev/shm TMP=/dev/shm
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export XDG_CACHE_HOME="$out/runtime" CUDA_CACHE_PATH="$out/runtime/cuda" TORCH_HOME="$out/runtime/torch"
export NUMBA_CACHE_DIR="$out/runtime/numba" DETECTOR_WORKERS=${DETECTOR_WORKERS:-2}
export PYTHONPATH="$DETECTOR/upstream:$DETECTOR/upstream/tools:$original:$src"
cd "$DETECTOR/upstream/tools"
"$py" -m unittest vod_wide.test_r1_detection
exec "$py" -u -m vod_wide.r1_detection
