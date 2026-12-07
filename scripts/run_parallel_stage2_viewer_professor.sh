#!/usr/bin/env bash
# Export test samples or sweep validation thresholds from the saved fusion run.
set -euo pipefail

PHASE=${1:-viewer}
case "$PHASE" in
  viewer|sweep) ;;
  *) echo "Usage: $0 [viewer|sweep]" >&2; exit 2 ;;
esac
BASE=${BASE:-/mnt/3D10B36523559581/Gianluca}
DATA=${DATA:-$BASE/sensor_fusion_outputs/sensor_fusion_outputs}
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
RUN=${RUN:-$DATA/stage2_parallel_ground_voxel_radar_6vox_1p6m_radar_plus50}
CACHE_SPLIT=test
DESTINATION=viewer20_test
if [[ "$PHASE" == sweep ]]; then
  CACHE_SPLIT=val
  DESTINATION=precision_recall_sweep
fi
OUT=${OUT:-$RUN/$DESTINATION}
CACHE=${CACHE:-$DATA/e2e_pointnetpp1024_lpcr_stage2_partial_only_20261124}
PY=${PY:-$BASE/Sensor-Fusion/.venv_model_v2/bin/python}
DEPS=${DEPS:-$BASE/stage2-architecture-deps}
VOD=${VOD:-/mnt/3D10B36523559581/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC}
DECODER=${LIDAR_DECODER:-$BASE/sensor_fusion_outputs/minkowski_lidar_ae_stage2grid_20261125/model/best.ckpt}
if [[ ! -s "$DECODER" && -s "$DATA/minkowski_lidar_ae_stage2grid_20261125/model/best.ckpt" ]]; then
  DECODER="$DATA/minkowski_lidar_ae_stage2grid_20261125/model/best.ckpt"
fi

FAULT_MANIFEST="$CACHE/partial_loss_faults/$CACHE_SPLIT/manifest.json"
RADAR_CHECKPOINT="$RUN/radar_stage2/voxel_voxel/best_iou.ckpt"
ENCODER="$RUN/radar_assets/best_encoder.ckpt"
FAULTY_LIDAR="$RUN/radar_stage2/faulty_lidar_voxel/best.ckpt"
REPORT="$RUN/parallel_completion.json"
for path in "$REPORT" "$FAULT_MANIFEST" "$RADAR_CHECKPOINT" "$ENCODER" "$FAULTY_LIDAR" "$DECODER"; do
  [[ -s "$path" ]] || { echo "Missing viewer input: $path" >&2; exit 1; }
done

mkdir -p "$OUT" "$BASE/rtmp"
TORCH_LIB=$("$PY" -c 'from pathlib import Path; import torch; print(Path(torch.__file__).parent / "lib")')
export LD_LIBRARY_PATH="$TORCH_LIB:$BASE/stage2-openblas-runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$REPO:$DEPS/python:$DEPS/D-PCC/models:$DEPS/D-PCC/models/pointops${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="$BASE/rtmp" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CROSSMODAL_GPU_NEIGHBORS=0
cd "$REPO"

settings=$("$PY" - "$PHASE" "$REPORT" "$FAULT_MANIFEST" "$RADAR_CHECKPOINT" "$ENCODER" \
  "${GROUND_CKPT:-$RUN/ground_model/best_iou.ckpt}" \
  "$DATA/stage2_parallel_ground_radar/ground_model/best_iou.ckpt" <<'PY'
import json
from pathlib import Path
import sys

from models.radar_lidar_stage2.stage2_io import sha256

phase = sys.argv[1]
report, manifest, radar, encoder, *ground_paths = map(Path, sys.argv[2:])
saved = json.loads(report.read_text())
if not (saved['radar_sha256'] == sha256(radar) and saved['radar_encoder']['sha256'] == sha256(encoder)):
    sys.exit('Radar checkpoints differ from the scored fusion run')
if saved['radar_gate'] != {'min_distinct_radar_voxels': 6, 'radius_m': 1.6}:
    sys.exit('Expected the 6-voxel, 1.6 m fusion report')
ground = next((p for p in ground_paths if p.is_file() and sha256(p) == saved['ground_sha256']), None)
if ground is None:
    sys.exit('Ground checkpoint differs from the scored fusion run. Set GROUND_CKPT to the recorded checkpoint.')
print(ground)
for name in ('ground', 'radar'):
    print(saved[name]['steps'])
    print(saved[name]['threshold'])
print(saved['radar_min_height'] if saved['radar_min_height'] is not None else 'off')
if phase == 'viewer':
    from scripts.visualize_stage2_five_backbones_legacy import select_frames
    faults = json.loads(manifest.read_text())
    frames = select_frames(faults['frame_ids'], faults['frame_faults'], count=20, seed=3103)
    print(' '.join(frames))
PY
)
mapfile -t selection <<< "$settings"
height=(--radar-min-height "${selection[5]}")
if [[ "${selection[5]}" == off ]]; then
  height=(--unfiltered-radar-output)
fi
if [[ "$PHASE" == sweep ]]; then
  evaluation=(--split val --threshold-sweep-reference "$REPORT" --export-limit 0)
else
  read -r -a frame_ids <<< "${selection[6]}"
  evaluation=(--split test --frame-ids "${frame_ids[@]}" --export-limit 20)
fi

"$PY" -u -m scripts.evaluate_parallel_stage2_completion \
  --vod-root "$VOD" --data-cache-root "$CACHE/fixed_frames" \
  --faulty-root "$CACHE/partial_loss_faults" --fault-region-root "$CACHE/fault_regions" \
  --support-cache-root "$CACHE/radar_support6vox_1p6m" \
  --radar-cache-root "$CACHE/radar_filtered_cache6vox_1p6m" \
  --radar-checkpoint "$ENCODER" --lidar-checkpoint "$DECODER" \
  --faulty-lidar-checkpoint "$FAULTY_LIDAR" --stage2-checkpoint "$RADAR_CHECKPOINT" \
  --ground-checkpoint "${selection[0]}" --ground-steps "${selection[1]}" --ground-threshold "${selection[2]}" \
  --radar-steps "${selection[3]}" --radar-threshold "${selection[4]}" "${height[@]}" \
  "${evaluation[@]}" --batch-size 4 --workers 2 \
  --output-root "$OUT"

if [[ "$PHASE" == sweep ]]; then
  exit 0
fi

"$PY" -m scripts.visualize_parallel_stage2_completion \
  --sample-report "$OUT/parallel_completion.json" --fault-manifest "$FAULT_MANIFEST"

PORT=${VIEWER_PORT:-8767}
echo "Open http://127.0.0.1:$PORT/index.html"
python3 -m http.server "$PORT" --bind 127.0.0.1 --directory "$OUT"
