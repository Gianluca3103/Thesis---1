#!/usr/bin/env bash
# Use the existing VoD detector installation, archives and R2 split on SSD1.
set -euo pipefail
mode=${1:-run}
case "$mode" in
    run|smoke|report) ;;
    *) echo "Usage: bash scripts/run_vod_rel_b.sh [run|smoke|report]"; exit 2 ;;
esac
SSD1=${SSD1:-/mnt/3D10B36523559581}
mountpoint -q "$SSD1" || { echo "SSD1 is not mounted at $SSD1"; exit 1; }
BASE=${BASE:-"$SSD1/Gianluca"}
ROOT=${ROOT:-"$BASE/VoD_Fog_Official_L4DR"}
export L4_SOURCE=${L4_SOURCE:-"$ROOT/experiment_A_l4dr_L4_only_v1"}
export B_WORK=${B_WORK:-"$ROOT/experiment_B_REL_L4_radar5_v1"}
export VOD=${VOD:-"$SSD1/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC"}
export DETECTOR=${DETECTOR:-"$BASE/Object_Detection/SVEFusion"}
SRC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
D="$DETECTOR/upstream"
PY="$DETECTOR/env/bin/python"
REV=e07530fd24d7d844a7da7d1377b7fbe2bdd7be22
LIB="$ROOT/tools/model-$REV/Object_Detection/SVEFusion"
AURA=${AURA_STAGE:-/media/arrubuntu20/SSD_2/FZI_AURA_AEVA_Stage2}
RUNTIME="$ROOT/runtime"
export TMPDIR=/dev/shm TEMP=/dev/shm TMP=/dev/shm
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export XDG_CACHE_HOME="$RUNTIME" CUDA_CACHE_PATH="$RUNTIME/cuda" TORCH_HOME="$RUNTIME/torch"
export NUMBA_CACHE_DIR="$RUNTIME/numba"
export PYTHONPATH="$D:$D/tools:$LIB:$SRC"
export BATCH=${BATCH:-8} WORKERS=${WORKERS:-4} EPOCHS=${EPOCHS:-100}
read -r -a seeds <<< "${SEEDS:-3103}"
read -r -a arms <<< "${ARMS:-rel l4dr}"
(( ${#seeds[@]} && ${#arms[@]} )) || exit 2
for arm in "${arms[@]}"; do
    [[ "$arm" == rel || "$arm" == l4dr ]] || { echo "Invalid arm $arm"; exit 2; }
done
for seed in "${seeds[@]}"; do
    [[ "$seed" =~ ^[0-9]+$ ]] || { echo "Invalid seed $seed"; exit 2; }
done
for file in "$PY" "$LIB/experiment.py" "$D/tools/cfgs/VoD_models/L4DR.yaml" \
            "$VOD/lidar/ImageSets/val.txt" "$L4_SOURCE/radar5"/{run,ids,assignment,release,prepared/ready}.json; do
    test -s "$file" || { echo "Missing $file. This launcher uses existing data only."; exit 1; }
done
mkdir -p "$B_WORK" "$RUNTIME/cuda" "$RUNTIME/numba"
cd "$D/tools"
exec 8>>"$B_WORK/run.lock"
flock -n 8 || { echo "Another Experiment B process holds $B_WORK/run.lock"; exit 1; }
trap 'echo "Experiment B stopped on line $LINENO. Fix the error above and rerun to resume." >&2' ERR
ulimit -Sn 8192 2>/dev/null || true
echo "VoD Experiment B | $mode | $(date -Is) | $B_WORK"
df -hP "$ROOT" /dev/shm
if [[ "$mode" != report ]]; then
    exec 9>>"$ROOT/experiment-A.lock"
    flock -n 9 || { echo "Waiting for existing VoD job to release GPU"; flock 9; }
    if [[ -f "$AURA/.pipeline.lock" ]]; then
        exec 7<"$AURA/.pipeline.lock"
        flock -n 7 || { echo "Waiting for existing AURA job to release GPU"; flock 7; }
    fi
fi
for SEED in "${seeds[@]}"; do
    export SEED
    if [[ "$mode" == report ]]; then
        "$PY" -u -m vod_rel.report
        continue
    fi
    for arm in "${arms[@]}"; do
        echo "===== $arm | L4 | radar5 | seed $SEED | $(date -Is) ====="
        if [[ "$mode" == smoke || ! -s "$B_WORK/$arm/seed$SEED/last.pth" ]]; then
            "$PY" -u -m vod_rel.train "$arm" --smoke
        fi
        if [[ "$mode" == run ]]; then
            "$PY" -u -m vod_rel.train "$arm"
            "$PY" -u -m vod_rel.report
        fi
    done
done
echo "Experiment B $mode finished | $(date -Is) | $B_WORK"
