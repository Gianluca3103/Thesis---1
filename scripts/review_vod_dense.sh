#!/usr/bin/env bash
# bash scripts/review_vod_dense.sh match 20 15.297 25.530
# bash scripts/review_vod_dense.sh 5 5 20
set -euo pipefail
SSD1=${SSD1:-/mnt/3D10B36523559581}
SSD2=${SSD2:-/media/arrubuntu20/SSD_2}
mountpoint -q "$SSD1" || { echo "SSD1 is not mounted at $SSD1"; exit 1; }
export BASE=${BASE:-"$SSD1/Gianluca"}
export ROOT=${ROOT:-"$BASE/VoD_Fog_Official_L4DR"}
export L4_SOURCE="$ROOT/experiment_A_l4dr_L4_only_v1"
export DENSE="$ROOT/experiment_A_l4dr_L4_future16_v1"
export VOD=${VOD:-"$SSD1/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC"}
SRC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
AURA=${AURA_STAGE:-"$SSD2/FZI_AURA_AEVA_Stage2"}
MODEL="$L4_SOURCE/r2-source"
for file in "$BASE/stage2-clean/env.sh" "$VOD/lidar/ImageSets/val.txt" "$MODEL/HDD_Model/build_cache.py" "$SRC/vod_wide/review.js" "$DENSE/targets/ready.json"; do
    test -s "$file" || { echo "Missing required file $file"; exit 1; }
done
export TMPDIR=/dev/shm TEMP=/dev/shm TMP=/dev/shm
source "$BASE/stage2-clean/env.sh"
set -euo pipefail
cd "$MODEL"
export STAGE2_CODE="$MODEL"
export PYTHONPATH="$MODEL:$SRC:$ROOT/runtime/deps:$AURA/runtime/fog-b-python:$AURA/runtime/fov-python:$SSD2/FZI_AURA_AEVA_Localization/python:$AURA/python:$AURA/python-deps${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR=/dev/shm TEMP=/dev/shm TMP=/dev/shm
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
RUNTIME="$DENSE/previews/runtime"
mkdir -p "$RUNTIME"/{cuda,numba,torch}
export XDG_CACHE_HOME="$RUNTIME" CUDA_CACHE_PATH="$RUNTIME/cuda" TORCH_HOME="$RUNTIME/torch"
export NUMBA_CACHE_DIR="$RUNTIME/numba"
exec 8>>"$DENSE/previews/preview.lock"
flock -n 8 || { echo "Another preview is being generated"; exit 1; }
echo "Checking retained VoD R2 weights on SSD1"
"$STAGE2_PY" -u -m vod_wide.dense_review prepare "$@"
exec 8>&-
# Inference has exited. Browsing uses only the cached sample files.
exec "$STAGE2_PY" -u -m vod_wide.dense_review serve "$@"
