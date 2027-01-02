#!/usr/bin/env bash
# Frozen, five-sweep R2 only. Never invoke the interrupted trainer.
set -euo pipefail
ssd=/mnt/3D10B36523559581
mountpoint -q "$ssd" || { echo "SSD1 is not mounted at $ssd"; exit 1; }
base="$ssd/Gianluca"
export ROOT="$base/VoD_Fog_Official_L4DR"
export VOD="$ssd/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC"
export DETECTOR="$base/Object_Detection/SVEFusion"
src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
driver="$src/scripts/vod_gate32_snapshot.py"
original="$ROOT/tools/model-e07530fd24d7d844a7da7d1377b7fbe2bdd7be22/Object_Detection/SVEFusion"
model="$ROOT/experiment_A_l4dr_L4_only_v1/r2-source"
best="$ROOT/experiment_A_l4dr_L4_gate32_v1/radar5/r2/best_fault_area.ckpt"
py="$DETECTOR/env/bin/python"
if [[ ${1:-} != worker ]]; then
    test -s "$best" || { echo "Missing $best"; exit 1; }
    BEST_SHA=$(sha256sum "$best" | cut -d' ' -f1)
    export BEST_SHA SNAPSHOT="$ROOT/gate32_radar5_eval_v1/${BEST_SHA:0:16}"
    mkdir -p "$SNAPSHOT"
    log="$SNAPSHOT/evaluation.log"
    touch "$log"
    start=$(stat -c %s "$log")
    nohup bash "$src/scripts/run_vod_gate32_snapshot.sh" worker >>"$log" 2>&1 </dev/null &
    pid=$!
    echo "PID $pid | Log $log"
    tail --pid="$pid" -c "+$((start+1))" -f "$log"
    wait "$pid"
    exit 0
fi
exec 8>>"$SNAPSHOT/job.lock"
flock -n 8 || { echo "This snapshot is already running. Follow $SNAPSHOT/evaluation.log"; exit 1; }
echo "VoD L4 radar5 | 1.6 m vs 3.2 m | evaluation only | $(date -Is)"
for f in "$py" "$original/experiment.py" "$base/stage2-clean/env.sh" "$model/HDD_Model/train.py" \
         "$VOD/lidar/ImageSets/val.txt" "$ROOT/experiment_A_l4dr_L4_only_v1/radar5"/{prepared/ready.json,repairs/policy.json,r2/results.json}; do
    test -s "$f" || { echo "Missing $f"; exit 1; }
done
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR=/dev/shm TEMP=/dev/shm TMP=/dev/shm DETECTOR_WORKERS=${DETECTOR_WORKERS:-2}
export NUMBA_CACHE_DIR="$ROOT/runtime/numba" CUDA_CACHE_PATH="$ROOT/runtime/cuda" TORCH_HOME="$ROOT/runtime/torch"
ulimit -Sn 8192 2>/dev/null || true
(
    source "$base/stage2-clean/env.sh"
    set -euo pipefail
    export STAGE2_CODE="$model"
    # The checkpoint binds the hashes of the original trainer and calibration code.
    rev=cc4f0660791d7aa9feaa84081038fa63aa52a343
    pinned="$ROOT/tools/vod-l4-32-cc4f066"
    if [[ ! -s "$pinned/vod_wide/expanded.py" ]]; then
        pinned=$(mktemp -d "$SNAPSHOT/source-XXXXXX")
        curl -fsSL --retry 3 "https://codeload.github.com/Gianluca3103/Thesis---1/tar.gz/$rev" \
            | tar -xzm --no-same-owner --strip-components=1 -C "$pinned"
    fi
    overlay=$(mktemp -d "$SNAPSHOT/code-XXXXXX")
    "$STAGE2_PY" "$src/vod_wide/vod_only.py" "$model" "$overlay"
    cd "$overlay"
    export PYTHONPATH="$overlay:$model:$pinned:$ROOT/unified_L4_radar5_intensity_v1/xgboost-cpu-3.1.3:$ROOT/unified_L4_radar5_losses_v1/xgboost-cpu-3.1.3:$ROOT/unified_L4_radar5_v1/xgboost-cpu-3.1.3:$ROOT/runtime/deps${PYTHONPATH:+:$PYTHONPATH}"
    "$STAGE2_PY" -W ignore -u "$driver" export
)
cd "$DETECTOR/upstream/tools"
export PYTHONPATH="$DETECTOR/upstream:$DETECTOR/upstream/tools:$original:$src"
"$py" -W ignore -u "$driver" L4DR
"$py" -W ignore -u "$driver" report L4DR
"$py" -W ignore -u "$driver" SVEFusion
"$py" -W ignore -u "$driver" report L4DR SVEFusion
echo "Finished $(date -Is)"
