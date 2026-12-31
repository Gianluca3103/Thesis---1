#!/usr/bin/env bash
set -euo pipefail
SSD=/mnt/3D10B36523559581
mountpoint -q "$SSD" || { echo "SSD1 not mounted"; exit 1; }
BASE="$SSD/Gianluca"
export ROOT="$BASE/VoD_Fog_Official_L4DR"
export VOD="$SSD/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC"
export DETECTOR="$BASE/Object_Detection/SVEFusion"
export OUT="$ROOT/ground_L4_radar5_epoch26_v1"
SRC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
ORIGINAL="$ROOT/tools/model-e07530fd24d7d844a7da7d1377b7fbe2bdd7be22"
D="$DETECTOR/upstream"
PY="$DETECTOR/env/bin/python"
for f in "$BASE/stage2-clean/env.sh" "$PY" "$ORIGINAL/Object_Detection/SVEFusion/experiment.py" \
         "$ROOT/experiment_A_l4dr_L4_only_v1/radar5/repairs/policy.json" "$VOD/lidar/ImageSets/val.txt"; do
    test -s "$f" || { echo "Missing $f"; exit 1; }
done
mkdir -p "$OUT"
exec 9>>"$OUT/job.lock"
flock -n 9 || { echo "Ground job already running"; exit 1; }
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR=/dev/shm TEMP=/dev/shm TMP=/dev/shm
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DETECTOR_WORKERS=2
df -hP "$OUT"
(
    original_root="$ROOT"
    original_out="$OUT"
    original_vod="$VOD"
    original_src="$SRC"
    source "$BASE/stage2-clean/env.sh"
    export ROOT="$original_root" OUT="$original_out" VOD="$original_vod" PYTHONPATH="$original_src"
    export TMPDIR=/dev/shm TEMP=/dev/shm TMP=/dev/shm
    cd "$original_src"
    "$STAGE2_PY" -u -m vod_wide.ground_head train
)
export PYTHONPATH="$D:$D/tools:$ORIGINAL/Object_Detection/SVEFusion:$SRC"
cd "$D/tools"
"$PY" -u -m vod_wide.ground_head score
