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
  LIDAR_AE_RADAR_VARIANT="${LIDAR_AE_RADAR_VARIANT:-radar}"
  MODE="${1:-all}"
  case "$MODE" in
    all|conditioning|radar) ;;
    *) printf 'Usage: %s [all|conditioning|radar]\n' "$0" >&2; exit 2 ;;
  esac

  source "$BASE/stage2-clean/env.sh"
  CODE="${STAGE2_CODE:-$STAGE2_REPO}"
  cd "$CODE"
  export PYTHONPATH="$CODE${PYTHONPATH:+:$PYTHONPATH}"
  PY="$STAGE2_PY"

  FIXED="$CACHE/fixed_frames"
  FAULTS="$CACHE/partial_loss_faults"
  RADAR="$CACHE/radar_filtered_cache6vox_1p6m"
  CLEAN_OUT="$OUT/clean_lidar"
  FAULT_OUT="$OUT/faulty_lidar_voxel"
  RADAR_OUT="$OUT/radar_voxel"
  VOXELS="$OUT/clean_voxels"
  CLEAN_WIDTH=32
  CLEAN_LEVELS=1
  FAULT_WIDTH=128
  radar_model=(--encoder-width 128)
  if [[ "${FINE_GRID:-0}" == 1 ]]; then
    CLEAN_WIDTH=64
    CLEAN_LEVELS=0
    FAULT_WIDTH=64
    radar_model=(--fine-grid)
  fi
  limits=()
  if [[ -n "${TRAIN_LIMIT:-}" ]]; then limits+=(--train-limit "$TRAIN_LIMIT"); fi
  if [[ -n "${VAL_LIMIT:-}" ]]; then limits+=(--val-limit "$VAL_LIMIT"); fi

  for SPLIT in train val; do
    for ROOT in "$FIXED" "$FAULTS" "$RADAR"; do
      if [[ ! -s "$ROOT/$SPLIT/manifest.json" ]]; then
        printf 'Missing cache manifest at %s\n' "$ROOT/$SPLIT/manifest.json" >&2
        exit 1
      fi
    done
  done
  mkdir -p "$RADAR_OUT"

  if [[ "$MODE" != radar ]]; then
    mkdir -p "$CLEAN_OUT" "$FAULT_OUT"
    DECODER="$CLEAN_OUT/best.ckpt"
    if [[ "$MODE" == all ]]; then
      printf '\n[1/3] Clean LiDAR voxel autoencoder\n'
      resume=()
      if [[ -s "$CLEAN_OUT/last.ckpt" ]]; then
        resume=(--resume "$CLEAN_OUT/last.ckpt")
      fi
      "$PY" -u -m scripts.train_lidar_minkowski_ae \
        --phase train --vod-root "$VOD" --cache-root "$VOXELS" --output-root "$CLEAN_OUT" \
        --radar-variant "$LIDAR_AE_RADAR_VARIANT" \
        --width "$CLEAN_WIDTH" --levels "$CLEAN_LEVELS" --batch-size 1 --num-workers "$WORKERS" \
        --epochs "$EPOCHS" --early-stop-patience "$PATIENCE" "${limits[@]}" "${resume[@]}" \
        2>&1 | tee -a "$CLEAN_OUT/train.log"
    fi
    if [[ ! -s "$DECODER" ]]; then
      printf 'Missing clean LiDAR checkpoint at %s\n' "$DECODER" >&2
      exit 1
    fi
    if [[ "$MODE" == conditioning ]]; then
      BACKUP="$CLEAN_OUT/best_frozen.ckpt"
      if [[ ! -e "$BACKUP" ]]; then
        temporary="$(mktemp "$CLEAN_OUT/.best_frozen.XXXXXX")"
        trap 'rm -f -- "$temporary"' EXIT
        cp -- "$DECODER" "$temporary"
        mv -nT -- "$temporary" "$BACKUP"
      fi
      if ! cmp -s -- "$DECODER" "$BACKUP"; then
        printf 'Frozen copy %s differs from %s\n' "$BACKUP" "$DECODER" >&2
        exit 1
      fi
      DECODER="$BACKUP"
      printf '\nSaved clean LiDAR checkpoint at %s\n' "$DECODER"
    fi

    printf '\n[2/3] Faulty LiDAR VoxelNet with frozen clean LiDAR decoder\n'
    "$PY" -u -m scripts.train_lidar_encoder_ablation \
      --phase train --variant voxelnet --vod-root "$VOD" --cache-root "$VOXELS" \
      --radar-variant "$LIDAR_AE_RADAR_VARIANT" \
      --source-fault-root "$FAULTS" --decoder-checkpoint "$DECODER" \
      --output-root "$FAULT_OUT" --width "$FAULT_WIDTH" --workers "$WORKERS" \
      --epochs "$EPOCHS" --early-stop-patience "$PATIENCE" "${limits[@]}" \
      2>&1 | tee -a "$FAULT_OUT/train.log"
  fi

  printf '\n[3/3] Radar voxel self-autoencoder\n'
  resume=()
  if [[ -s "$RADAR_OUT/last.ckpt" ]]; then
    resume=(--resume "$RADAR_OUT/last.ckpt")
  fi
  radar_args=(--raw-root "$FIXED" --cache-root "$RADAR" --stage2-radar-root "$RADAR"
              --min-distinct-radar-voxels 6 --output-root "$RADAR_OUT" "${radar_model[@]}"
              --epochs "$EPOCHS" --early-stop-patience "$PATIENCE" "${limits[@]}" "${resume[@]}")
  radar_batch=4
  radar_workers="$WORKERS"
  batch_override=()
  report="$RADAR_OUT/benchmarks/latest.json"
  if [[ "${RADAR_AE_BENCHMARK:-0}" == 1 && ! -s "$report" ]]; then
    "$PY" -u -m scripts.benchmark_stage2_radar_ae --report "$report" -- "${radar_args[@]}"
  fi
  if [[ -s "$report" ]]; then
    settings=$("$PY" -c '
import json, sys
with open(sys.argv[1]) as file:
    best = json.load(file)["selected"]
print(best["batch_size"], best["workers"])
' "$report")
    read -r radar_batch radar_workers <<< "$settings"
    batch_override=(--allow-batch-size-change)
  fi
  printf 'Radar AE training | batch %s | workers %s\n' "$radar_batch" "$radar_workers"
  "$PY" -u -m models.radar_lidar_crossmodal_v1.train_radar_self_autoencoder \
    "${radar_args[@]}" --batch-size "$radar_batch" --num-workers "$radar_workers" "${batch_override[@]}" \
    2>&1 | tee -a "$RADAR_OUT/train.log"

  printf '\nTraining outputs: %s\n' "$OUT"
)
