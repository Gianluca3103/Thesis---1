#!/usr/bin/env bash
# Preview training LiDAR in the browser. No writes to training outputs or cache.
set -euo pipefail
SSD1=${SSD1:-/mnt/3D10B36523559581}
SSD2=${SSD2:-/media/arrubuntu20/SSD_2}
BASE=${BASE:-"$SSD1/Gianluca"}
ROOT=${ROOT:-"$BASE/VoD_Fog_Official_L4DR"}
export DENSE=${DENSE:-"$ROOT/experiment_A_l4dr_L4_future16_v1"}
L4_SOURCE=${L4_SOURCE:-"$ROOT/experiment_A_l4dr_L4_only_v1"}
export VOD=${VOD:-"$SSD1/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC"}
SRC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
MODEL="$L4_SOURCE/r2-source"
AURA=${AURA_STAGE:-"$SSD2/FZI_AURA_AEVA_Stage2"}
for file in "$BASE/stage2-clean/env.sh" "$VOD/lidar/ImageSets/val.txt" "$MODEL/HDD_Model/build_cache.py" "$SRC/vod_wide/stacks.html"; do
    test -s "$file" || { echo "Missing required file $file"; exit 1; }
done
export TMPDIR=/dev/shm TEMP=/dev/shm TMP=/dev/shm
source "$BASE/stage2-clean/env.sh"
cd "$MODEL"
export STAGE2_CODE="$MODEL"
export PYTHONPATH="$MODEL:$SRC:$ROOT/runtime/deps:$AURA/runtime/fog-b-python:$AURA/runtime/fov-python:$SSD2/FZI_AURA_AEVA_Localization/python:$AURA/python:$AURA/python-deps${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR=/dev/shm TEMP=/dev/shm TMP=/dev/shm
export NUMBA_CACHE_DIR="$ROOT/runtime/numba"
export CUDA_VISIBLE_DEVICES=""
echo "Starting read-only VoD LiDAR viewer | $DENSE"
exec "$STAGE2_PY" -u -m vod_wide.stack_viewer
