#!/usr/bin/env bash
# Score the four dense EMA selections, two single-target baselines and retained dense EMAs.
set -euo pipefail
SSD1=${SSD1:-/mnt/3D10B36523559581}
SSD2=${SSD2:-/media/arrubuntu20/SSD_2}
mountpoint -q "$SSD1" || { echo "SSD1 is not mounted at $SSD1"; exit 1; }
export BASE=${BASE:-"$SSD1/Gianluca"}
export ROOT=${ROOT:-"$BASE/VoD_Fog_Official_L4DR"}
export OLD="$ROOT/experiment_A_r2_5f"
export MILD_RUN="$ROOT/experiment_A_l4dr_range_v1"
export L4_SOURCE="$ROOT/experiment_A_l4dr_L4_only_v1"
export DENSE="$ROOT/experiment_A_l4dr_L4_future16_v1"
export VOD=${VOD:-"$SSD1/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC"}
export DETECTOR=${DETECTOR:-"$BASE/Object_Detection/SVEFusion"}
SRC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
AURA=${AURA_STAGE:-"$SSD2/FZI_AURA_AEVA_Stage2"}
MODEL="$L4_SOURCE/r2-source"
ORIGINAL="$ROOT/tools/model-e07530fd24d7d844a7da7d1377b7fbe2bdd7be22"
D="$DETECTOR/upstream"
DEST="$DENSE/l4dr_all"
RUNTIME="$DEST/runtime"
export DET_PY="$DETECTOR/env/bin/python" DET_TOOLS="$D/tools"
export DET_PATH="$D:$D/tools:$ORIGINAL/Object_Detection/SVEFusion:$SRC"
for f in "$OLD/release.json" "$OLD/ids.json" "$VOD/lidar/ImageSets/val.txt" "$BASE/stage2-clean/env.sh" "$DET_PY"; do
    test -s "$f" || { echo "Missing $f"; exit 1; }
done
mkdir -p "$RUNTIME"/{cuda,numba,torch}
exec 8>>"$DEST/run.lock"
flock -n 8 || { echo "L4DR batch evaluation is already running"; exit 1; }
export TMPDIR=/dev/shm TEMP=/dev/shm TMP=/dev/shm
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export L4DR_ORIGINAL_LD=${LD_LIBRARY_PATH-}
export L4DR_ORIGINAL_PATH="$PATH"
original_vod="$VOD"
original_root="$ROOT"
source "$BASE/stage2-clean/env.sh"
set -euo pipefail
export VOD="$original_vod" ROOT="$original_root"
export TMPDIR=/dev/shm TEMP=/dev/shm TMP=/dev/shm
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DETECTOR_WORKERS=2
export XDG_CACHE_HOME="$RUNTIME" CUDA_CACHE_PATH="$RUNTIME/cuda" TORCH_HOME="$RUNTIME/torch"
export NUMBA_CACHE_DIR="$RUNTIME/numba"
export STAGE2_CODE="$MODEL"
export PYTHONPATH="$MODEL:$SRC:$ROOT/runtime/deps:$AURA/runtime/fog-b-python:$AURA/runtime/fov-python:$SSD2/FZI_AURA_AEVA_Localization/python:$AURA/python:$AURA/python-deps${PYTHONPATH:+:$PYTHONPATH}"
echo "Frozen L4DR | beta 0.200 | $(date -Is) | output $DEST"
df -hP "$DENSE" /dev/shm
cd "$MODEL"
"$STAGE2_PY" -u -m vod_wide.l4dr_all
