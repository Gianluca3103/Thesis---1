#!/usr/bin/env bash
# Train PointNet++ and VoxelNet LiDAR encoders against one frozen decoder.
set -euo pipefail

PHASE=${1:-all}
BASE=${BASE:-/mnt/3D10B36523559581/Gianluca}
DATA=${DATA:-$BASE/sensor_fusion_outputs/sensor_fusion_outputs}
REPO=${REPO:-$BASE/sensor_fusion_outputs/Thesis-1-lidar-encoder-ablation}
PY=${PY:-$BASE/Sensor-Fusion/.venv_model_v2/bin/python}
VOD=${VOD:-/mnt/3D10B36523559581/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC}
UPSTREAM=${UPSTREAM:-$DATA/radar_dpcc_official_12vox_1p6m_20261111/upstream/D-PCC}
OUT=${OUT:-$DATA/lidar_encoder_ablation_20261129}
CACHE=${CACHE:-$OUT/clean_voxels}
DECODER=${DECODER:-$BASE/sensor_fusion_outputs/minkowski_lidar_ae_stage2grid_20261125/model/best.ckpt}
if [[ ! -s "$DECODER" && -s "$DATA/minkowski_lidar_ae_stage2grid_20261125/model/best.ckpt" ]]; then
  DECODER="$DATA/minkowski_lidar_ae_stage2grid_20261125/model/best.ckpt"
fi
EPOCHS=${EPOCHS:-100}
WIDTH=${WIDTH:-128}
WORKERS=${WORKERS:-2}
MASK_FRACTION=${MASK_FRACTION:-0.3}
DISTILL_WEIGHT=${DISTILL_WEIGHT:-0.05}

[[ -x "$PY" && -d "$VOD" && -s "$DECODER" && -s "$REPO/scripts/train_lidar_encoder_ablation.py" ]] || {
  echo "Missing Python, VoD data, frozen Minkowski decoder, or experiment code" >&2
  echo "Decoder looked for: $DECODER" >&2
  exit 1
}
mkdir -p "$OUT" "$BASE/rtmp"
TORCH_LIB=$("$PY" -c 'import torch; from pathlib import Path; print(Path(torch.__file__).parent / "lib")')
export LD_LIBRARY_PATH="$TORCH_LIB:$BASE/stage2-openblas-runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$REPO:$UPSTREAM/models:$UPSTREAM/models/pointops${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="$BASE/rtmp" OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
cd "$REPO"

common=(--vod-root "$VOD" --cache-root "$CACHE" --decoder-checkpoint "$DECODER"
        --width "$WIDTH" --workers "$WORKERS" --mask-fraction "$MASK_FRACTION"
        --distill-weight "$DISTILL_WEIGHT")

check_gpu() {
  "$PY" -c 'import torch, MinkowskiEngine, pointops_cuda; from pointops.functions import pointops; print("CUDA ready:", torch.cuda.get_device_name())'
}

cache() {
  "$PY" -u -m scripts.train_lidar_encoder_ablation \
    "${common[@]}" --phase cache --variant pointnetpp --output-root "$OUT/pointnetpp"
}

smoke() {
  check_gpu
  for variant in pointnetpp voxelnet; do
    "$PY" -u -m scripts.train_lidar_encoder_ablation \
      "${common[@]}" --phase train --variant "$variant" \
      --output-root "$OUT/smoke_$variant" --epochs 1 \
      --train-limit 8 --val-limit 4 \
      2>&1 | tee "$OUT/smoke_$variant.log"
  done
}

train() {
  check_gpu
  for variant in pointnetpp voxelnet; do
    "$PY" -u -m scripts.train_lidar_encoder_ablation \
      "${common[@]}" --phase train --variant "$variant" \
      --output-root "$OUT/$variant" --epochs "$EPOCHS" \
      2>&1 | tee -a "$OUT/$variant.log"
  done
}

evaluate() {
  check_gpu
  for variant in pointnetpp voxelnet; do
    [[ -s "$OUT/$variant/best.ckpt" ]] || {
      echo "Missing trained checkpoint: $OUT/$variant/best.ckpt" >&2; exit 1;
    }
    "$PY" -u -m scripts.train_lidar_encoder_ablation \
      "${common[@]}" --phase evaluate --variant "$variant" \
      --output-root "$OUT/$variant" \
      2>&1 | tee "$OUT/${variant}_evaluation.log"
  done
  "$PY" -u -m scripts.report_lidar_encoder_ablation --output-root "$OUT"
}

case "$PHASE" in
  cache) cache ;;
  smoke) smoke ;;
  train) train ;;
  evaluate) evaluate ;;
  all) cache; smoke; train; evaluate ;;
  *) echo "Usage: bash $0 [cache|smoke|train|evaluate|all]" >&2; exit 2 ;;
esac
