#!/usr/bin/env bash
# Read-only access to existing datasets and reconstruction source.
set -euo pipefail
ssd=/mnt/3D10B36523559581
mountpoint -q "$ssd" || { echo "SSD1 is not mounted"; exit 1; }
base="$ssd/Gianluca"
root="$base/VoD_Fog_Official_L4DR"
src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
out="$root/geometric_benchmarks_v1"
action=${1:-pilot}
if (( $# )); then shift; fi
staged="$root/experiment_A_l4dr_L4_only_v1/r2-source"
[[ -s "$staged/vod_fog/cache.py" ]] || { echo "Missing wide R2 source $staged"; exit 1; }
[[ "$(realpath -m "$out")" == "$(realpath "$ssd")/"* ]] || exit 1
mkdir -p "$out"/{runtime,logs}
export TMPDIR=/dev/shm TEMP=/dev/shm TMP=/dev/shm
if [[ -n "${BENCH_PY:-}" ]]; then
    exe=$BENCH_PY
else
    source "$base/stage2-clean/env.sh"
    exe=$STAGE2_PY
fi
export OUT="$out" SOURCE5="$root/experiment_A_l4dr_L4_only_v1/radar5"
export VOD="$ssd/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR=/dev/shm TEMP=/dev/shm TMP=/dev/shm
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export XDG_CACHE_HOME="$OUT/runtime" TORCH_HOME="$OUT/runtime/torch"
export CUDA_CACHE_PATH="$OUT/runtime/cuda" NUMBA_CACHE_DIR="$OUT/runtime/numba"
export MPLCONFIGDIR="$OUT/runtime/mpl" GIT_TERMINAL_PROMPT=0
export PYTHONPATH="$staged:$src:$OUT/runtime/deps"
cd "$out"
if [[ "$action" == serial || "$action" == overnight || "$action" == optimize ]]; then
    export PYTHONUTF8=1 LC_ALL=C.UTF-8 LANG=C.UTF-8 SWEEPS=5 PIP_CACHE_DIR="$OUT/runtime/pip"
    export TORCHINDUCTOR_CACHE_DIR="$OUT/runtime/inductor" TRITON_CACHE_DIR="$OUT/runtime/triton"
    "$exe" -m unittest discover -s "$src/baselines/tests" -b
    if [[ "$action" == optimize ]]; then
        "$exe" -m unittest discover -s "$src/tests" -p 'test_geometry_speed.py' -b
    fi
fi
exec 8>>"$OUT/job.lock"
if ! flock -n 8; then
    if [[ "$action" == optimize && "${1:-}" == --switch-serial ]]; then
        "$exe" -u -m geometry_speed.switch
    elif [[ "$action" == serial && ${1:-} =~ ^[1-9][0-9]+$ ]]; then
        "$exe" -u -m baselines.handoff "$1"
    else
        echo "Another geometry job is active"; exit 1
    fi
    echo "Waiting for the previous GPU turn to finish and release its lock"
    flock -w 3700 8 || { echo "Previous GPU worker still holds the lock"; exit 1; }
fi
df -h "$out" /dev/shm
free=$(df -Pk "$out" | awk 'END {print $4}')
(( free > 5242880 )) || { echo "Less than 5 GiB free"; exit 1; }
"$exe" --version
case "$action" in
    train|infer|smoke|overnight|serial|optimize)
        exec 9>>"$root/experiment-A.lock"
        flock -n 9 || { echo "Waiting for existing GPU job"; flock 9; }
        nvidia-smi --query-gpu=name,memory.free --format=csv
        ;;
    test) exec "$exe" -m unittest discover -s "$src/baselines/tests" -v ;;
esac
if [[ "$action" == optimize ]]; then
    exec "$exe" -u -m geometry_speed.runner
fi
if [[ "$action" == serial || "$action" == overnight ]]; then
    exec "$exe" -u -m baselines.overnight
fi
if [[ "$action" == train && "${GPUS:-1}" -gt 1 ]]; then
    exec "$exe" -m torch.distributed.run --standalone --nproc_per_node="$GPUS" -m baselines.run train "$@"
fi
exec "$exe" -u -m baselines.run "$action" "$@"
