#!/usr/bin/env bash
# Resume clean PointPillars only if needed. Never refit XGBoost, R2 or the other detectors.
set -euo pipefail
SSD1=/mnt/3D10B36523559581
mountpoint -q "$SSD1" || { echo "SSD1 is not mounted"; exit 1; }
BASE="$SSD1/Gianluca"
export ROOT="$BASE/VoD_Fog_Official_L4DR"
export SUITE="$ROOT/unified_L4_radar5_losses_v1"
export VOD="$SSD1/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC"
export DETECTOR="$BASE/Object_Detection/SVEFusion"
SRC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
MODEL="$ROOT/experiment_A_l4dr_L4_only_v1/r2-source"
ORIGINAL="$ROOT/tools/model-e07530fd24d7d844a7da7d1377b7fbe2bdd7be22/Object_Detection/SVEFusion"
D="$DETECTOR/upstream"
PY="$DETECTOR/env/bin/python"
AP="$SUITE/detection_ap"
RUNTIME="$AP/runtime"
for f in "$PY" "$VOD/lidar/ImageSets/val.txt" "$BASE/stage2-clean/env.sh" "$ORIGINAL/experiment.py" \
         "$SUITE"/{wbce,bce,wbce_offset}/repairs/policy.json "$MODEL/HDD_Model/train.py"; do
    test -s "$f" || { echo "Missing file $f"; exit 1; }
done
mkdir -p "$SUITE/detection" "$ROOT/clean_detectors_v1" "$RUNTIME"/{cuda,numba,torch}
exec 6>>"$AP/job.lock"
flock -n 6 || { echo "Detection calibration is already running"; exit 1; }
exec 7>>"$SUITE/detection/run.lock"
flock -n 7 || { echo "Waiting for existing A/B/C evaluation"; flock 7; }
exec 8>>"$ROOT/clean_detectors_v1/job.lock"
flock -n 8 || { echo "Waiting for clean detector training"; flock 8; }
exec 9>>"$ROOT/experiment-A.lock"
flock -n 9 || { echo "Waiting for the VoD GPU lock"; flock 9; }
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export TMPDIR=/dev/shm TEMP=/dev/shm TMP=/dev/shm
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export XDG_CACHE_HOME="$RUNTIME" CUDA_CACHE_PATH="$RUNTIME/cuda" TORCH_HOME="$RUNTIME/torch"
export NUMBA_CACHE_DIR="$RUNTIME/numba" DETECTOR_WORKERS=${DETECTOR_WORKERS:-2}
detect() (
    cd "$D/tools"
    export PYTHONPATH="$D:$D/tools:$ORIGINAL:$SRC"
    "$PY" -u -m vod_wide.ap_detection "$@"
)
generate() (
    local root="$ROOT" vod="$VOD" base="$BASE" suite="$SUITE"
    source "$base/stage2-clean/env.sh"
    set -euo pipefail
    export ROOT="$root" VOD="$vod" SUITE="$suite" STAGE2_CODE="$MODEL"
    export TMPDIR=/dev/shm TEMP=/dev/shm TMP=/dev/shm
    export PYTHONPATH="$suite/xgboost-cpu-3.1.3:$OVERLAY:$MODEL:$SRC:$root/unified_L4_radar5_v1/xgboost-cpu-3.1.3:$root/runtime/deps${PYTHONPATH:+:$PYTHONPATH}"
    cd "$OVERLAY"
    if [[ "$1" == setup ]]; then
        "$STAGE2_PY" "$SRC/vod_wide/vod_only.py" "$MODEL" "$OVERLAY"
        "$STAGE2_PY" -c 'from vod_wide.loss_trials import stage; from pathlib import Path; import sys; stage(Path(sys.argv[1]),Path.cwd())' "$MODEL"
        "$STAGE2_PY" -c 'from vod_wide.run import grid_check; import xgboost; grid_check(); print("XGBoost", xgboost.__version__)'
    else
        export VOD_LOSS_TRIAL="$1"
        "$STAGE2_PY" -u -m vod_wide.ap_points "$@"
    fi
)
if [[ ${1:-} == pp-control || ${1:-} == pp-features || ${1:-} == pp-intensity ]]; then
    cd "$D/tools"
    export PYTHONPATH="$D:$D/tools:$ORIGINAL:$SRC"
    if [[ $1 == pp-intensity ]]; then exec "$PY" -u -m vod_wide.intensity_pp; fi
    if [[ $1 == pp-features ]]; then exec "$PY" -u -m vod_wide.pp_features; fi
    exec "$PY" -u -m vod_wide.pp_diagnostic
fi
echo "VoD A/B/C mAP calibration | $(date -Is)"
df -hP "$SUITE" /dev/shm
OVERLAY=$(mktemp -d "$RUNTIME/code-XXXXXX")
generate setup
names=(L4DR SVEFusion)
failed=()
if detect pp; then
    names+=(PP_lidar)
else
    echo "PointPillars unavailable. Retaining other detector results."
    failed+=(PP_lidar)
fi
if [[ -f "${REL_CLEAN_WORK:-$ROOT/clean_lidar_baselines_v1}/REL_independent/best_map.pth" ]]; then
    names+=(REL_clean)
fi
if [[ -f "${B_WORK:-$ROOT/experiment_B_REL_L4_radar5_v1}/rel/seed${REL_SEED:-3103}/best.pth" ]]; then
    names+=(REL_L4)
fi
echo "Inner calibration candidates: ${names[*]}"
for arm in wbce bce wbce_offset; do generate "$arm" inner; done
completed=()
for name in "${names[@]}"; do
    if detect inner "$name"; then completed+=("$name"); else failed+=("$name"); fi
done
(( ${#completed[@]} >= 2 )) || { echo "Need at least two complete detector sweeps"; exit 1; }
echo "Equal-weight mean across: ${completed[*]}"
detect select "${completed[@]}"
for arm in wbce bce wbce_offset; do generate "$arm" official; done
for name in "${completed[@]}"; do detect official "$name"; done
detect report
if (( ${#failed[@]} )); then
    echo "Partial comparison. Missing ${failed[*]}. Fix and rerun to reuse scores."
    exit 1
fi
echo "Finished $(date -Is)"
