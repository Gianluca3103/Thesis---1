#!/usr/bin/env bash
set -euo pipefail
ssd=/mnt/3D10B36523559581
mountpoint -q "$ssd"
base="$ssd/Gianluca"
export ROOT="$base/VoD_Fog_Official_L4DR"
export OUT="$ROOT/r1_xy512_L4_radar5_v1"
export VOD="$ssd/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC"
export DETECTOR="$base/Object_Detection/SVEFusion"
src=$(cd "$(dirname "$0")/.." && pwd -P)
model="$ROOT/experiment_A_l4dr_L4_only_v1/r2-source"
original="$ROOT/tools/model-e07530fd24d7d844a7da7d1377b7fbe2bdd7be22/Object_Detection/SVEFusion"
mkdir -p "$OUT" "$ROOT/runtime"/{cuda,numba,torch}
exec 9>>"$OUT/job.lock"
flock -n 9 || { echo "R1 XY already running"; exit 1; }
export PYTHONWARNINGS=ignore PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR=/dev/shm TEMP=/dev/shm TMP=/dev/shm
export CUDA_CACHE_PATH="$ROOT/runtime/cuda" NUMBA_CACHE_DIR="$ROOT/runtime/numba" TORCH_HOME="$ROOT/runtime/torch"
echo "VoD L4 R1 | XY bottleneck 512 | WBCE | $(date -Is)"
(
    source "$base/stage2-clean/env.sh"
    export VOD_LOSS_TRIAL=wbce VOD_POD_R1=1 STAGE2_CODE="$model"
    code=$(mktemp -d "$OUT/code-XXXXXX")
    export PYTHONPATH="$code:$ROOT/unified_L4_radar5_intensity_v1/xgboost-cpu-3.1.3:$ROOT/unified_L4_radar5_losses_v1/xgboost-cpu-3.1.3:$model:$src:$ROOT/unified_L4_radar5_v1/xgboost-cpu-3.1.3:$ROOT/runtime/deps${PYTHONPATH:+:$PYTHONPATH}"
    cd "$code"
    "$STAGE2_PY" "$src/vod_wide/vod_only.py" "$model" "$code"
    "$STAGE2_PY" -m vod_pod.xy_stage "$model" "$code"
    "$STAGE2_PY" -u -m vod_pod.xy_block
    if [[ ${1:-} == smoke ]]; then exit 0; fi
    "$STAGE2_PY" -u -m vod_pod.benchmark benchmark
    "$STAGE2_PY" -u -m vod_pod.benchmark train
    "$STAGE2_PY" -u -m vod_wide.unified evaluate
)
if [[ ${1:-} == smoke ]]; then exit 0; fi
cd "$DETECTOR/upstream/tools"
export PYTHONPATH="$DETECTOR/upstream:$DETECTOR/upstream/tools:$original:$src"
for detector in L4DR SVEFusion; do
    "$DETECTOR/env/bin/python" -u -m vod_pod.xy_report "$detector"
done
echo "Finished | $OUT/comparison.csv | $OUT/detection.csv"
