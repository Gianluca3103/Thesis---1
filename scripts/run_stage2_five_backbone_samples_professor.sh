#!/usr/bin/env bash
# Render five matched official-test frames for all completed Stage-II backbones.
set -euo pipefail

BASE=${BASE:-/mnt/3D10B36523559581/Gianluca}
DATA=${DATA:-$BASE/sensor_fusion_outputs/sensor_fusion_outputs}
REPO=${REPO:-$BASE/sensor_fusion_outputs/Thesis-1-stage2-architecture-matrix}
PY=${PY:-$BASE/Sensor-Fusion/.venv_model_v2/bin/python}
VOD=${VOD:-/mnt/3D10B36523559581/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC}
SOURCE_OUT=${SOURCE_OUT:-$DATA/stage2_minkowski_pointnet768_partial_only_20261125}
RUN=${RUN:-$DATA/stage2_five_backbones_minkowski_pointnet768_bce1_lrhalf5_20261203}
VIEW=${VIEW:-$RUN/five_matched_test_samples}
CACHE_OUT=${CACHE_OUT:-$DATA/e2e_pointnetpp1024_lpcr_stage2_partial_only_20261124}
RAW=${RAW:-$CACHE_OUT/fixed_frames}
SUPPORT=${SUPPORT:-$CACHE_OUT/radar_support12vox_1p6m}
MILD=${MILD:-$CACHE_OUT/partial_loss_faults}
REGIONS=${REGIONS:-$CACHE_OUT/fault_regions}
RADAR_CKPT=${RADAR_CKPT:-$SOURCE_OUT/pointnetpp768/best_iou.ckpt}
RADAR_FEATURES=${RADAR_FEATURES:-$SOURCE_OUT/radar_features}
LIDAR_CKPT=${LIDAR_CKPT:-$BASE/sensor_fusion_outputs/minkowski_lidar_ae_stage2grid_20261125/model/best.ckpt}
if [[ ! -s "$LIDAR_CKPT" && -s "$DATA/minkowski_lidar_ae_stage2grid_20261125/model/best.ckpt" ]]; then
  LIDAR_CKPT="$DATA/minkowski_lidar_ae_stage2grid_20261125/model/best.ckpt"
fi
DEPS=${DEPS:-$BASE/stage2-architecture-deps}
UPSTREAM=${UPSTREAM:-$DEPS/D-PCC}
SPLIT=${SPLIT:-test}
COUNT=${COUNT:-5}
SEED=${SEED:-3103}

for path in "$PY" "$LIDAR_CKPT" "$RADAR_CKPT" \
  "$REPO/scripts/visualize_stage2_five_backbones_legacy.py"; do
  [[ -s "$path" ]] || { echo "Missing viewer input: $path" >&2; exit 1; }
done
for architecture in minkowski_unet spconv_unet trellis_transformer voxel_mamba tfdm_mamba; do
  for path in "$RUN/$architecture/best_iou.ckpt" "$RUN/$architecture/selected_val_test.json"; do
    [[ -s "$path" ]] || { echo "Incomplete backbone result: $path" >&2; exit 1; }
  done
done
mkdir -p "$BASE/rtmp" "$VIEW"
TORCH_LIB=$("$PY" -c 'import torch; from pathlib import Path; print(Path(torch.__file__).parent / "lib")')
export LD_LIBRARY_PATH="$TORCH_LIB:$BASE/stage2-openblas-runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$REPO:$DEPS/python:$UPSTREAM/models:$UPSTREAM/models/pointops${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="$BASE/rtmp" OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 CROSSMODAL_GPU_NEIGHBORS=0
cd "$REPO"

"$PY" -u -m scripts.visualize_stage2_five_backbones_legacy \
  --vod-root "$VOD" --data-cache-root "$RAW" \
  --support-cache-root "$SUPPORT" --faulty-root "$MILD" \
  --fault-region-root "$REGIONS" --radar-feature-root "$RADAR_FEATURES" \
  --radar-checkpoint "$RADAR_CKPT" --lidar-checkpoint "$LIDAR_CKPT" \
  --run-root "$RUN" --output-root "$VIEW" \
  --split "$SPLIT" --count "$COUNT" --seed "$SEED"
