#!/usr/bin/env bash
# Read-only audit of existing PointNet++ and VoxelNet LiDAR encoder checkpoints.
set -euo pipefail

BASE=${BASE:-/mnt/3D10B36523559581/Gianluca}
DATA=${DATA:-$BASE/sensor_fusion_outputs/sensor_fusion_outputs}
REPO=${REPO:-$BASE/sensor_fusion_outputs/Thesis-1-lidar-encoder-ablation}
PY=${PY:-$BASE/Sensor-Fusion/.venv_model_v2/bin/python}
VOD=${VOD:-/mnt/3D10B36523559581/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC}
OUT=${OUT:-$DATA/lidar_encoder_clean_ablation_20261129}
CACHE=${CACHE:-$OUT/clean_voxels}
DECODER=${DECODER:-$BASE/sensor_fusion_outputs/minkowski_lidar_ae_stage2grid_20261125/model/best.ckpt}
UPSTREAM=${UPSTREAM:-$DATA/radar_dpcc_official_12vox_1p6m_20261111/upstream/D-PCC}
AUDIT_LIMIT=${AUDIT_LIMIT:-64}
AUDIT_SEED=${AUDIT_SEED:-3103}

if [[ ! -s "$DECODER" && -s "$DATA/minkowski_lidar_ae_stage2grid_20261125/model/best.ckpt" ]]; then
  DECODER="$DATA/minkowski_lidar_ae_stage2grid_20261125/model/best.ckpt"
fi
for path in "$PY" "$DECODER" "$OUT/pointnetpp/best.ckpt" \
            "$OUT/voxelnet/best.ckpt" "$REPO/scripts/audit_lidar_encoder_latents.py"; do
  [[ -s "$path" ]] || { echo "Missing audit dependency: $path" >&2; exit 1; }
done
[[ -d "$VOD" && -d "$CACHE/val" ]] || {
  echo "Missing VoD root or clean voxel validation cache" >&2; exit 1;
}
mkdir -p "$BASE/rtmp" "$OUT/audit_20261130"
TORCH_LIB=$("$PY" -c 'import torch; from pathlib import Path; print(Path(torch.__file__).parent / "lib")')
export LD_LIBRARY_PATH="$TORCH_LIB:$BASE/stage2-openblas-runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$REPO:$UPSTREAM/models:$UPSTREAM/models/pointops${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="$BASE/rtmp" OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
cd "$REPO"

for variant in pointnetpp voxelnet; do
  checkpoint="$OUT/$variant/best.ckpt"
  evaluation="$OUT/$variant/evaluation.json"
  [[ -s "$evaluation" ]] || { echo "Missing original evaluation: $evaluation" >&2; exit 1; }
  threshold=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_threshold"])' "$evaluation")
  target="$OUT/audit_20261130/$variant"
  mkdir -p "$target"
  "$PY" -u -m scripts.audit_lidar_encoder_latents \
    --checkpoint "$checkpoint" --decoder-checkpoint "$DECODER" \
    --vod-root "$VOD" --cache-root "$CACHE" --limit "$AUDIT_LIMIT" \
    --threshold "$threshold" --seed "$AUDIT_SEED" \
    --output-json "$target/latent_ablations.json" \
    2>&1 | tee "$target/latent_ablations.log"

  "$PY" -u -m scripts.audit_lidar_fresh_decode --phase export \
    --checkpoint "$checkpoint" --vod-root "$VOD" --cache-root "$CACHE" \
    --frame-index 0 --latent "$target/portable_latent.npz" \
    --target "$target/portable_target.npz"
  "$PY" -u -m scripts.audit_lidar_fresh_decode --phase decode \
    --decoder-checkpoint "$DECODER" --latent "$target/portable_latent.npz" \
    --prediction "$target/portable_prediction.npz"
  "$PY" -u -m scripts.audit_lidar_fresh_decode --phase score \
    --target "$target/portable_target.npz" \
    --prediction "$target/portable_prediction.npz" \
    --threshold "$threshold" --output-json "$target/portable_score.json"
done
echo "LiDAR audit results: $OUT/audit_20261130"
