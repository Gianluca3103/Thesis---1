#!/usr/bin/env bash
set -euo pipefail
ssd=/mnt/3D10B36523559581
mountpoint -q "$ssd"
base="$ssd/Gianluca"
export ROOT="$base/VoD_Fog_Official_L4DR"
export VOD="$ssd/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC"
export DETECTOR="$base/Object_Detection/SVEFusion"
src=$(cd "$(dirname "$0")/.." && pwd -P)
model="$ROOT/experiment_A_l4dr_L4_only_v1/r2-source"
original="$ROOT/tools/model-e07530fd24d7d844a7da7d1377b7fbe2bdd7be22/Object_Detection/SVEFusion"
export AUDIT=${AUDIT:-$(mktemp -d "$ROOT/r1-car-XXXXXX")}
echo "Results $AUDIT"
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TMPDIR=/dev/shm
export NUMBA_CACHE_DIR="$ROOT/runtime/numba" CUDA_CACHE_PATH="$ROOT/runtime/cuda" TORCH_HOME="$ROOT/runtime/torch"
trap 'echo "Failed. See $AUDIT/details.log"; tail -c 900 "$AUDIT/details.log"' ERR
if [[ ! -s "$AUDIT/summary.csv" ]]; then
(
    source "$base/stage2-clean/env.sh"
    export STAGE2_CODE="$model"
    overlay=$(mktemp -d "$AUDIT/code-XXXXXX")
    "$STAGE2_PY" "$src/vod_wide/vod_only.py" "$model" "$overlay"
    cd "$overlay"
    export PYTHONPATH="$ROOT/unified_L4_radar5_intensity_v1/xgboost-cpu-3.1.3:$ROOT/unified_L4_radar5_losses_v1/xgboost-cpu-3.1.3:$overlay:$model:$src:$ROOT/unified_L4_radar5_v1/xgboost-cpu-3.1.3:$ROOT/runtime/deps${PYTHONPATH:+:$PYTHONPATH}"
    "$STAGE2_PY" -W ignore -u -m vod_wide.car_audit prepare
) 2>>"$AUDIT/details.log" | tee "$AUDIT/geometry.txt"
fi
cd "$DETECTOR/upstream/tools"
export PYTHONPATH="$DETECTOR/upstream:$DETECTOR/upstream/tools:$original:$src"
"$DETECTOR/env/bin/python" -W ignore -u -m vod_wide.car_audit detect 2>>"$AUDIT/details.log" | tee "$AUDIT/ap.txt"
echo "Finished $AUDIT"
