#!/usr/bin/env bash
# Train independent 5- and 20-sweep R2 models on the same L4 inputs as the 1.6 m run.
set -euo pipefail
SSD1=${SSD1:-/mnt/3D10B36523559581}
SSD2=${SSD2:-/media/arrubuntu20/SSD_2}
mountpoint -q "$SSD1" || { echo "SSD1 is not mounted at $SSD1"; exit 1; }
export BASE=${BASE:-"$SSD1/Gianluca"}
export ROOT=${ROOT:-"$BASE/VoD_Fog_Official_L4DR"}
export L4_SOURCE="$ROOT/experiment_A_l4dr_L4_only_v1"
export WIDE="$ROOT/experiment_A_l4dr_L4_gate08_v1"
export VOD=${VOD:-"$SSD1/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC"}
export DETECTOR=${DETECTOR:-"$BASE/Object_Detection/SVEFusion"}
SRC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
AURA=${AURA_STAGE:-"$SSD2/FZI_AURA_AEVA_Stage2"}
REV=e07530fd24d7d844a7da7d1377b7fbe2bdd7be22
ORIGINAL="$ROOT/tools/model-$REV"
MODEL="$L4_SOURCE/r2-source"
RUNTIME="$ROOT/runtime"
mkdir -p "$WIDE" "$RUNTIME" "$RUNTIME/cuda" "$RUNTIME/deps"
exec 8>>"$WIDE/run.lock"
flock -n 8 || { echo "Another full-range job is running"; exit 1; }
trap 'echo "Full-range benchmark stopped at line $LINENO. Fix the reported error and rerun the same command." >&2' ERR
ulimit -Sn 8192 2>/dev/null || true
export TMPDIR=/dev/shm TEMP=/dev/shm TMP=/dev/shm
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export XDG_CACHE_HOME="$RUNTIME" CUDA_CACHE_PATH="$RUNTIME/cuda" TORCH_HOME="$RUNTIME/torch"
export NUMBA_CACHE_DIR="$RUNTIME/numba"
export PYTHONUNBUFFERED=1
D="$DETECTOR/upstream"
for file in "$MODEL/HDD_Model/train.py" "$BASE/stage2-clean/env.sh" "$VOD/lidar/ImageSets/val.txt"; do
    test -s "$file" || { echo "Missing required file $file"; exit 1; }
done
df -hP "$ROOT" /dev/shm
# A previous Experiment A process may still be finishing the two clean detectors.
exec 9>>"$ROOT/experiment-A.lock"
flock -n 9 || { echo "Waiting for earlier Experiment A to release the GPU"; flock 9; }
if [[ -f "$AURA/.pipeline.lock" ]]; then
    exec 7<"$AURA/.pipeline.lock"
    flock -n 7 || { echo "Waiting for existing AURA GPU job"; flock 7; }
fi
echo "L4 beta 0.200 | gate 6 voxels / 0.8 m | frozen input filter 1.6 m | $WIDE"
stage() (
    source "$BASE/stage2-clean/env.sh" || exit 1
    set -euo pipefail
    cd "$MODEL" || exit 1
    export STAGE2_CODE="$MODEL"
    export PYTHONPATH="$MODEL:$SRC:$RUNTIME/deps:$AURA/runtime/fog-b-python:$AURA/runtime/fov-python:$SSD2/FZI_AURA_AEVA_Localization/python:$AURA/python:$AURA/python-deps${PYTHONPATH:+:$PYTHONPATH}"
    export TMPDIR=/dev/shm TMP=/dev/shm TEMP=/dev/shm PYTHONNOUSERSITE=1
    "$STAGE2_PY" -u "$@"
)
detect() (
    cd "$D/tools" || exit 1
    export PYTHONPATH="$D:$D/tools:$ORIGINAL/Object_Detection/SVEFusion:$SRC"
    "$DETECTOR/env/bin/python" -u -m vod_wide.narrow_report "$@"
)
stage -c 'import torch, spconv.pytorch, MinkowskiEngine, xgboost; from vod_wide.run import grid_check; grid_check(); print("R2 CUDA",torch.cuda.get_device_name(0),"XGBoost",xgboost.__version__)'
prepared=()
runs=()
failed=()
for n in 5 20; do
    echo "[$n sweeps | prepare] $(date -Is)"
    if stage -m vod_wide.narrow prepare "$n"; then
        prepared+=("$n")
    else
        echo "Failed radar$n prepare. Other runs can still finish."
        failed+=("radar$n")
    fi
done
for n in "${prepared[@]}"; do
    ok=1
    for phase in train evaluate; do
        echo "[$n sweeps | $phase] $(date -Is)"
        if ! stage -m vod_wide.narrow "$phase" "$n"; then
            echo "Failed radar$n $phase. Rerun after correcting the error."
            failed+=("radar$n")
            ok=0
            break
        fi
    done
    if ((ok)); then runs+=("$n"); fi
done
if (( ${#runs[@]} > 0 )); then
    detect "${runs[@]}"
fi
if (( ${#failed[@]} > 0 )); then
    echo "Incomplete: ${failed[*]}"
    exit 1
fi
echo "Finished $(date -Is) | $WIDE/comparison.csv"
