#!/usr/bin/env bash
# Read trained L4-only arms on SSD1. Never launch training or download data.
set -euo pipefail
SSD1=${SSD1:-/mnt/3D10B36523559581}
SSD2=${SSD2:-/media/arrubuntu20/SSD_2}
mountpoint -q "$SSD1" || { echo "SSD1 not mounted at $SSD1"; exit 1; }
BASE=${BASE:-"$SSD1/Gianluca"}
ROOT=${ROOT:-"$BASE/VoD_Fog_Official_L4DR"}
export WIDE=${WIDE:-"$ROOT/experiment_A_l4dr_L4_only_v1"}
export ORACLE=${ORACLE:-"$WIDE/gate_oracle_v1"}
export VOD=${VOD:-"$SSD1/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC"}
export DETECTOR=${DETECTOR:-"$BASE/Object_Detection/SVEFusion"}
export LEVELS=${LEVELS:-4} SWEEPS=${SWEEPS:-"5 20"}
SRC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
MODEL="$WIDE/r2-source"
ORIGINAL="$ROOT/tools/model-e07530fd24d7d844a7da7d1377b7fbe2bdd7be22"
AURA=${AURA_STAGE:-"$SSD2/FZI_AURA_AEVA_Stage2"}
D="$DETECTOR/upstream"
for file in "$BASE/stage2-clean/env.sh" "$VOD/lidar/ImageSets/val.txt" "$MODEL/HDD_Model/build_cache.py" \
    "$D/tools/cfgs/VoD_models/L4DR.yaml" "$DETECTOR/env/bin/python" "$ORIGINAL/Object_Detection/SVEFusion/experiment.py" \
    "$SRC/vod_wide/oracle.py"; do
    test -s "$file" || { echo "Missing required file $file"; exit 1; }
done
mkdir -p "$ORACLE"
exec 9>>"$ORACLE/run.lock"
flock -n 9 || { echo "Another oracle job is running"; exit 1; }
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR=/dev/shm TEMP=/dev/shm TMP=/dev/shm NUMBA_CACHE_DIR="$ROOT/runtime/numba"
export CUDA_CACHE_PATH="$ROOT/runtime/cuda" XDG_CACHE_HOME="$ROOT/runtime" TORCH_HOME="$ROOT/runtime/torch"
echo "VoD validation | L$LEVELS | reconstruction sweeps $SWEEPS | diagnostic only"
echo "Results under $ORACLE"
(
    source "$BASE/stage2-clean/env.sh"
    cd "$MODEL"
    export STAGE2_CODE="$MODEL"
    export PYTHONPATH="$MODEL:$SRC:$ROOT/runtime/deps:$AURA/runtime/fog-b-python:$AURA/runtime/fov-python:$SSD2/FZI_AURA_AEVA_Localization/python:$AURA/python:$AURA/python-deps${PYTHONPATH:+:$PYTHONPATH}"
    export TMPDIR=/dev/shm TEMP=/dev/shm TMP=/dev/shm PYTHONNOUSERSITE=1
    "$STAGE2_PY" -u -m vod_wide.oracle prepare
)
cd "$D/tools"
export PYTHONPATH="$D:$D/tools:$ORIGINAL/Object_Detection/SVEFusion:$SRC"
exec "$DETECTOR/env/bin/python" -u -m vod_wide.oracle detect
