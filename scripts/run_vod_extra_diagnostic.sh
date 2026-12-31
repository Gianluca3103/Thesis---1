#!/usr/bin/env bash
set -euo pipefail
SSD1=/mnt/3D10B36523559581
mountpoint -q "$SSD1" || { echo "SSD1 is not mounted"; exit 1; }
BASE="$SSD1/Gianluca"
export ROOT="$BASE/VoD_Fog_Official_L4DR"
export VOD="$SSD1/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC"
export DETECTOR="$BASE/Object_Detection/SVEFusion"
export SVE_CKPT="${SVE_CKPT:-$HOME/SVEFusion-training-fp32-b8w4.iyPDXP/outputs/clean/epoch_080.pth}"
SRC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
ORIGINAL="$ROOT/tools/model-e07530fd24d7d844a7da7d1377b7fbe2bdd7be22"
D="$DETECTOR/upstream"
PY="$DETECTOR/env/bin/python"
for f in "$PY" "$SVE_CKPT" "$ORIGINAL/Object_Detection/SVEFusion/experiment.py" \
         "$ROOT/experiment_A_l4dr_L4_only_v1/radar5/repairs/policy.json"; do
    test -s "$f" || { echo "Missing $f"; exit 1; }
done
mkdir -p "$ROOT/diagnostics"
exec 9>>"$ROOT/diagnostics/extra-r5-e26.lock"
flock -n 9 || { echo "This diagnostic is already running"; exit 1; }
OUT=$(mktemp -d "$ROOT/diagnostics/extra-r5-e26-XXXXXX")
export OUT
echo "Output $OUT"
export TMPDIR=/dev/shm TEMP=/dev/shm TMP=/dev/shm
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DETECTOR_WORKERS=2
export PYTHONPATH="$D:$D/tools:$ORIGINAL/Object_Detection/SVEFusion:$SRC"
cd "$D/tools"
"$PY" -u -m vod_wide.extra_diagnostic 2>&1 | tee "$OUT/evaluation.log"
