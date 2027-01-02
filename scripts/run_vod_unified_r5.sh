#!/usr/bin/env bash
# L4 radar5, single scan, full ground supervision. Never write into the original run.
set -euo pipefail
SSD1=/mnt/3D10B36523559581
mountpoint -q "$SSD1" || { echo "SSD1 is not mounted"; exit 1; }
BASE="$SSD1/Gianluca"
ENV_FILE="$BASE/stage2-clean/env.sh"
test -s "$ENV_FILE" || { echo "Missing $ENV_FILE"; exit 1; }
export TMPDIR=/dev/shm TEMP=/dev/shm TMP=/dev/shm
source "$ENV_FILE"
set -euo pipefail
export ROOT=/mnt/3D10B36523559581/Gianluca/VoD_Fog_Official_L4DR
export VOD=/mnt/3D10B36523559581/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC
export OUT="$ROOT/unified_L4_radar5_v1"
unset VOD_LOSS_TRIAL
case "${1:-}" in
    --adaptive) export OUT="$ROOT/adaptive_voxel_radar5_v1" ;;
    --loss-suite) export OUT="$ROOT/unified_L4_radar5_losses_v1" ;;
    --intensity-suite) export OUT="$ROOT/unified_L4_radar5_intensity_v1" ;;
    "") ;;
    *) echo "Usage: $0 [--loss-suite|--intensity-suite|--adaptive ...]"; exit 2 ;;
esac
SRC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
MODEL="$ROOT/experiment_A_l4dr_L4_only_v1/r2-source"
RUNTIME="$ROOT/runtime"
mkdir -p "$OUT" "$RUNTIME"/{deps,cuda,numba,torch}
exec 9>>"$OUT/run.lock"
flock -n 9 || { echo "Unified R2 is already running"; exit 1; }
if [[ ${1:-} == --intensity-suite || ${1:-} == --adaptive ]]; then
    exec 8>>"$ROOT/experiment-A.lock"
    flock -n 8 || { echo "Waiting for the current VoD GPU evaluation"; flock 8; }
fi
RADAR5="$ROOT/experiment_A_l4dr_L4_only_v1/radar5"
for file in "$MODEL/HDD_Model/train.py" "$RADAR5/repairs/policy.json" "$VOD/lidar/ImageSets/val.txt" \
            "$RADAR5"/prepared/{models.npz,xgboost.json,train.npy,val.npy}; do
    test -s "$file" || { echo "Missing $file"; exit 1; }
done
export TMPDIR=/dev/shm TEMP=/dev/shm TMP=/dev/shm
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export XDG_CACHE_HOME="$RUNTIME" CUDA_CACHE_PATH="$RUNTIME/cuda" TORCH_HOME="$RUNTIME/torch"
export NUMBA_CACHE_DIR="$RUNTIME/numba" STAGE2_CODE="$MODEL"
df -hP "$ROOT" /dev/shm
echo "VoD L4 radar5 | R2 full occupancy | single clean scan | 1.6 m | $(date -Is)"
# Keep the original staged model intact, isolating the unused AURA reader imports.
OVERLAY=$(mktemp -d "$OUT/code-XXXXXX")
"$STAGE2_PY" "$SRC/vod_wide/vod_only.py" "$MODEL" "$OVERLAY"
XGB_DEPS="$OUT/xgboost-cpu-3.1.3"
export PYTHONPATH="$XGB_DEPS:$OVERLAY:$MODEL:$SRC:$ROOT/unified_L4_radar5_v1/xgboost-cpu-3.1.3:$RUNTIME/deps${PYTHONPATH:+:$PYTHONPATH}"
cd "$OVERLAY"
if [[ ${1:-} == --intensity-suite || ${1:-} == --adaptive ]]; then
    export PYTHONPATH="$ROOT/unified_L4_radar5_losses_v1/xgboost-cpu-3.1.3:$PYTHONPATH"
fi
# Training reads saved probabilities. Official validation needs the fitted booster.
# Keep the wheel private to this experiment and preserve the CUDA environment.
if ! "$STAGE2_PY" -c 'import xgboost, sys; sys.exit(xgboost.__version__ != "3.1.3")' 2>/dev/null; then
    echo "Installing CPU XGBoost 3.1.3 into $XGB_DEPS"
    "$STAGE2_PY" -m pip install --no-cache-dir --disable-pip-version-check --only-binary=:all: \
        --no-deps --upgrade --target "$XGB_DEPS" xgboost-cpu==3.1.3
fi
"$STAGE2_PY" - "$RADAR5/prepared" <<'PY'
import sys
import torch, spconv.pytorch, MinkowskiEngine, xgboost
from aura_fog.localization import Fusion
from vod_wide.run import grid_check

grid_check()
if xgboost.__version__ != "3.1.3":
    raise RuntimeError(f"Unexpected XGBoost version at {xgboost.__file__}")
_, localizer = Fusion.load(sys.argv[1])
if localizer.booster is None:
    raise RuntimeError("Missing radar5 XGBoost localizer")
print(torch.cuda.get_device_name(0), "XGBoost", xgboost.__version__, "| saved radar5 localizer loaded")
PY
if [[ ${1:-} == --adaptive ]]; then
    shift
    unset VOD_POD_R1
    "$STAGE2_PY" -m unittest vod_adaptive.test_adaptive
    "$STAGE2_PY" -u -m vod_adaptive.run "$@"
    exit 0
fi
if [[ ${1:-} == --intensity-suite ]]; then
    SUITE=$OUT
    unset VOD_POD_R1
    export VOD_LOSS_TRIAL=wbce
    failed=()
    run_one() (
        set -euo pipefail
        export OUT="$SUITE/$1"
        local code
        code=$(mktemp -d "$OVERLAY/arm-XXXXXX")
        "$STAGE2_PY" -m vod_wide.intensity_stage "$MODEL" "$code" "$1"
        export PYTHONPATH="$code:$PYTHONPATH"
        cd "$code"
        if [[ $1 != r1_wbce ]]; then
            "$STAGE2_PY" -m unittest vod_wide.test_intensity
            "$STAGE2_PY" -m vod_wide.intensity
        fi
        "$STAGE2_PY" -u -m vod_pod.benchmark benchmark
        "$STAGE2_PY" -u -m vod_pod.benchmark train
        "$STAGE2_PY" -u -m vod_wide.unified evaluate
    )
    for arm in r1_wbce r1_intensity r2_intensity; do
        mkdir -p "$SUITE/$arm"
        echo "===== $arm | $(date -Is) ====="
        set +e
        run_one "$arm" 2>&1 | tee -a "$SUITE/$arm/train.log"
        status=$?
        set -e
        if (( status )); then
            echo "Failed $arm | see $SUITE/$arm/train.log"
            failed+=("$arm")
        fi
    done
    "$STAGE2_PY" -c 'from vod_wide.loss_summary import report; from vod_wide.intensity import ARMS; from pathlib import Path; import sys; report(Path(sys.argv[1]),ARMS)' "$SUITE"
    if (( ${#failed[@]} )); then
        echo "Incomplete runs: ${failed[*]}. Rerun to resume."
        exit 1
    fi
    echo "Finished training | $SUITE/comparison.csv"
    exit 0
fi
if [[ ${1:-} == --loss-suite ]]; then
    SUITE=$OUT
    "$STAGE2_PY" -c 'from vod_wide.loss_trials import stage; from pathlib import Path; import sys; stage(Path(sys.argv[1]),Path.cwd())' "$MODEL"
    "$STAGE2_PY" -m unittest vod_wide.test_loss_trials
    failed=()
    for arm in wbce bce wbce_offset; do
        export VOD_LOSS_TRIAL="$arm" OUT="$SUITE/$arm"
        mkdir -p "$OUT"
        echo "===== $arm | $(date -Is) ====="
        if ! (
            "$STAGE2_PY" -u -m vod_pod.benchmark benchmark &&
            "$STAGE2_PY" -u -m vod_pod.benchmark train &&
            "$STAGE2_PY" -u -m vod_wide.unified evaluate
        ) 2>&1 | tee -a "$OUT/train.log"; then
            echo "Failed $arm. See $OUT/train.log. Continuing with remaining arms."
            failed+=("$arm")
        fi
    done
    "$STAGE2_PY" -m vod_wide.loss_summary "$SUITE"
    if (( ${#failed[@]} )); then
        echo "Incomplete runs: ${failed[*]}. Rerun the same command to resume."
        exit 1
    fi
    echo "Finished $(date -Is) | $SUITE/comparison.csv"
    exit 0
fi
"$STAGE2_PY" -u -m vod_wide.unified train
"$STAGE2_PY" -u -m vod_wide.unified evaluate
echo "Finished $(date -Is) | $OUT/comparison.csv"
