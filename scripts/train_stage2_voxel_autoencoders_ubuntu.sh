#!/usr/bin/env bash
(
  set -euo pipefail

  BASE="${BASE:-$HOME}"
  CACHE="${CACHE:-$BASE/Cache}"
  VOD="${VOD:-$BASE/../View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC}"
  OUT="${OUT:-$BASE/sensor_fusion_outputs/stage2_voxel_autoencoders_6vox_1p6m}"
  EPOCHS="${EPOCHS:-100}"
  PATIENCE="${EARLY_STOP_PATIENCE:-15}"
  WORKERS="${WORKERS:-4}"

  source "$BASE/stage2-clean/env.sh"
  cd "$STAGE2_REPO"
  PY="$STAGE2_PY"

  FIXED="$CACHE/fixed_frames"
  FAULTS="$CACHE/partial_loss_faults"
  RADAR="$CACHE/radar_filtered_cache6vox_1p6m"
  CLEAN_OUT="$OUT/clean_lidar"
  FAULT_OUT="$OUT/faulty_lidar_voxel"
  RADAR_OUT="$OUT/radar_voxel"
  VOXELS="$OUT/clean_voxels"

  for SPLIT in train val; do
    for ROOT in "$FIXED" "$FAULTS" "$RADAR"; do
      if [[ ! -s "$ROOT/$SPLIT/manifest.json" ]]; then
        printf 'Missing cache manifest at %s\n' "$ROOT/$SPLIT/manifest.json" >&2
        exit 1
      fi
    done
  done
  mkdir -p "$CLEAN_OUT" "$FAULT_OUT" "$RADAR_OUT"

  printf '\n[1/3] Clean LiDAR voxel autoencoder\n'
  resume=()
  if [[ -s "$CLEAN_OUT/last.ckpt" ]]; then
    resume=(--resume "$CLEAN_OUT/last.ckpt")
  fi
  "$PY" -u -m scripts.train_lidar_minkowski_ae \
    --phase train --vod-root "$VOD" --cache-root "$VOXELS" --output-root "$CLEAN_OUT" \
    --width 32 --levels 1 --batch-size 1 --num-workers "$WORKERS" \
    --epochs "$EPOCHS" --early-stop-patience "$PATIENCE" "${resume[@]}" \
    2>&1 | tee -a "$CLEAN_OUT/train.log"
  if [[ ! -s "$CLEAN_OUT/best.ckpt" ]]; then
    printf 'Clean LiDAR training produced no best checkpoint at %s\n' "$CLEAN_OUT/best.ckpt" >&2
    exit 1
  fi

  printf '\n[2/3] Faulty LiDAR VoxelNet with frozen clean LiDAR decoder\n'
  "$PY" -u -m scripts.train_lidar_encoder_ablation \
    --phase train --variant voxelnet --vod-root "$VOD" --cache-root "$VOXELS" \
    --source-fault-root "$FAULTS" --decoder-checkpoint "$CLEAN_OUT/best.ckpt" \
    --output-root "$FAULT_OUT" --width 128 --workers "$WORKERS" \
    --epochs "$EPOCHS" --early-stop-patience "$PATIENCE" \
    2>&1 | tee -a "$FAULT_OUT/train.log"

  printf '\n[3/3] Radar voxel self-autoencoder\n'
  resume=()
  if [[ -s "$RADAR_OUT/last.ckpt" ]]; then
    resume=(--resume "$RADAR_OUT/last.ckpt")
  fi
  "$PY" -u -m models.radar_lidar_crossmodal_v1.train_radar_self_autoencoder \
    --raw-root "$FIXED" --cache-root "$RADAR" --stage2-radar-root "$RADAR" \
    --min-distinct-radar-voxels 6 --output-root "$RADAR_OUT" \
    --encoder-width 128 --batch-size 4 --num-workers "$WORKERS" \
    --epochs "$EPOCHS" --early-stop-patience "$PATIENCE" "${resume[@]}" \
    2>&1 | tee -a "$RADAR_OUT/train.log"

  printf '\nTraining outputs: %s\n' "$OUT"
)
