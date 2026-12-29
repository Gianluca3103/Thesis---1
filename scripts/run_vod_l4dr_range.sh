#!/usr/bin/env bash
# Offline VoD data and previous release files on SSD1. Only code is downloaded.
set -euo pipefail
SSD1=${SSD1:-/mnt/3D10B36523559581}
SSD2=${SSD2:-/media/arrubuntu20/SSD_2}
mountpoint -q "$SSD1" || { echo "SSD1 is not mounted at $SSD1"; exit 1; }
export BASE=${BASE:-"$SSD1/Gianluca"}
export ROOT=${ROOT:-"$BASE/VoD_Fog_Official_L4DR"}
export OLD="$ROOT/experiment_A_r2_5f"
export WIDE="$ROOT/experiment_A_l4dr_range_v1"
unset MILD_RUN
stage_options=()
case "${1:-}" in
    --l4)
        export MILD_RUN="$WIDE"
        export WIDE="$ROOT/experiment_A_l4dr_L4_only_v1"
        stage_options=(--l4)
        echo "L4-only | beta 0.200 | reusing frozen wide-grid clean and radar encoders"
        ;;
    "") ;;
    *) echo "Usage: $0 [--l4]"; exit 2 ;;
esac
export VOD=${VOD:-"$SSD1/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC"}
export DETECTOR=${DETECTOR:-"$BASE/Object_Detection/SVEFusion"}
SRC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
AURA=${AURA_STAGE:-"$SSD2/FZI_AURA_AEVA_Stage2"}
REV=e07530fd24d7d844a7da7d1377b7fbe2bdd7be22
ORIGINAL="$ROOT/tools/model-$REV"
MODEL="$WIDE/r2-source"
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
for file in "$OLD"/{ids,release,assignment}.json "$ORIGINAL/.ready" "$BASE/stage2-clean/env.sh" "$DETECTOR/env/bin/python" "$VOD/lidar/ImageSets/val.txt" \
            "$D"/tools/cfgs/VoD_models/{SVEFusion,PP_lidar,L4DR}.yaml; do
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
echo "VoD L4DR range | $(date -Is) | previous output remains in $OLD"
(cd "$SRC" && "$BASE/stage2-clean/env/bin/python" -m vod_wide.stage "$ORIGINAL" "$MODEL" "${stage_options[@]}")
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
    "$DETECTOR/env/bin/python" -u -m vod_wide.score "$@"
)
stage -c 'import torch, spconv.pytorch, MinkowskiEngine, xgboost; from vod_wide.run import grid_check; grid_check(); print("R2 CUDA",torch.cuda.get_device_name(0),"XGBoost",xgboost.__version__)'
runs=()
failed=()
for sweeps in 5 20; do
    arm="radar${sweeps}"
    export OUT="$WIDE/$arm"
    mkdir -p "$OUT"
    reuse=()
    if [[ -n "${MILD_RUN:-}" ]]; then
        reuse=("$MILD_RUN/$arm")
        echo "===== $arm | L4 | reusing inputs from $MILD_RUN/$arm | $(date -Is) ====="
    else
        echo "===== $arm | fresh VoD checkpoints or same-arm resume only | $(date -Is) ====="
    fi
    ok=1
    for phase in prepare train repair; do
        echo "[$arm $phase] $(date -Is)"
        if ! stage -m vod_wide.run "$phase" "$sweeps" "${reuse[@]}"; then
            echo "FAILED $arm $phase. Other arms can still finish. See error above."
            failed+=("$arm")
            ok=0
            break
        fi
    done
    if ((ok)); then runs+=("$arm"); fi
done
if (( ${#runs[@]} > 0 )); then
    if [[ -n "${MILD_RUN:-}" ]]; then
        echo "Detector comparison for ${runs[*]} | frozen checkpoints only"
        complete=1
        for name in L4DR PP_lidar SVEFusion; do
            if ! detect "$name" "${runs[@]}"; then
                echo "Unable to evaluate $name. Other scores are kept."
                complete=0
                failed+=("$name")
            fi
        done
        if ((complete)); then detect report "${runs[@]}"; fi
    else
        echo "Detector comparison for ${runs[*]}. Finishing any incomplete clean detector just once."
        for name in L4DR PP_lidar SVEFusion; do detect "$name" "${runs[@]}"; done
        detect report "${runs[@]}"
    fi
fi
if (( ${#failed[@]} > 0 )); then
    echo "Incomplete arms: ${failed[*]}. Review diagnostics before retrying."
    exit 1
fi
echo "Finished $(date -Is) | $WIDE/comparison.csv"
