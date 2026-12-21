#!/usr/bin/env bash
(
  set -euo pipefail

  BASE="${BASE:-$HOME}"
  CACHE="${CACHE:-$BASE/Cache}"
  VOD="${VOD:-$BASE/../View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC}"
  OUT="${OUT:-$BASE/sensor_fusion_outputs/stage2_fine_grid_256}"
  CODE="${STAGE2_CODE:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
  WORKERS="${WORKERS:-4}"
  MODE="${1:-train}"
  RADAR_ABLATION="${RADAR_ABLATION:-}"
  GROUND_CONFIG="${RADAR_GROUND_CONFIG:-}"
  PREPARE_RADAR_TARGETS="${PREPARE_RADAR_TARGETS:-0}"
  ground_options=()
  default_steps=8
  if [[ "$MODE" == spconv-divisor1-offset ]]; then default_steps=4; fi
  STEPS="${STEPS:-$default_steps}"
  GRADIENT_STEPS="${GRADIENT_STEPS:-$STEPS}"
  AE_EPOCHS="${AE_EPOCHS:-100}"
  STAGE2_EPOCHS="${STAGE2_EPOCHS:-100}"
  STAGE2_LR="${STAGE2_LR:-2e-4}"
  SPCONV_LEVELS="${SPCONV_LEVELS:-4}"
  SPCONV_ONE_DOWNSAMPLE="${SPCONV_ONE_DOWNSAMPLE:-0}"
  case "$SPCONV_LEVELS" in
    3)
      DENOISER_NAME=spconv_3level_mse0.5_bce1.5
      MSE_WEIGHT=0.5
      BCE_WEIGHT=1.5
      ;;
    4)
      DENOISER_NAME=spconv
      MSE_WEIGHT=0.2
      BCE_WEIGHT=2
      ;;
    *) printf 'SPCONV_LEVELS must be 3 or 4\n' >&2; exit 2 ;;
  esac
  spconv_options=()
  if [[ "${REUSE_PRETRAINED_LIDAR:-0}" == 1 ]]; then
    spconv_options+=(--reuse-pretrained-lidar)
  fi
  case "$SPCONV_ONE_DOWNSAMPLE" in
    0) ;;
    1)
      if [[ "$SPCONV_LEVELS" != 3 ]]; then
        printf 'SPCONV_ONE_DOWNSAMPLE=1 requires SPCONV_LEVELS=3\n' >&2
        exit 2
      fi
      DENOISER_NAME="${DENOISER_NAME}_1down"
      spconv_options+=(--spconv-one-downsample)
      ;;
    *) printf 'SPCONV_ONE_DOWNSAMPLE must be 0 or 1\n' >&2; exit 2 ;;
  esac
  case "${RADAR_ONLY_FEATURES:-0}" in
    0) ;;
    1)
      DENOISER_NAME="${DENOISER_NAME}_radar_only"
      spconv_options+=(--radar-only-features)
      ;;
    *) printf 'RADAR_ONLY_FEATURES must be 0 or 1\n' >&2; exit 2 ;;
  esac
  INITIAL_WIDTH="${SPCONV_INITIAL_WIDTH:-}"
  if [[ -n "$INITIAL_WIDTH" && "${SPCONV_WIDE:-0}" != 1 ]]; then
    printf 'SPCONV_INITIAL_WIDTH requires SPCONV_WIDE=1\n' >&2
    exit 2
  fi
  case "${SPCONV_WIDE:-0}" in
    0) ;;
    1)
      if [[ "$SPCONV_LEVELS" != 3 ]]; then
        printf 'SPCONV_WIDE=1 requires SPCONV_LEVELS=3\n' >&2
        exit 2
      fi
      INITIAL_WIDTH="${INITIAL_WIDTH:-128}"
      case "$INITIAL_WIDTH" in
        64|128|192) ;;
        *) printf 'SPCONV_INITIAL_WIDTH must be 64, 128, or 192\n' >&2; exit 2 ;;
      esac
      DENOISER_NAME="${DENOISER_NAME}_width${INITIAL_WIDTH}_256_512"
      spconv_options+=(--spconv-wide)
      if [[ "$INITIAL_WIDTH" != 128 ]]; then
        spconv_options+=(--spconv-initial-width "$INITIAL_WIDTH")
      fi
      ;;
    *) printf 'SPCONV_WIDE must be 0 or 1\n' >&2; exit 2 ;;
  esac
  case "${LIDAR_FEATURE_ADAPTER:-0}" in
    0) ;;
    1)
      if [[ "${RADAR_ONLY_FEATURES:-0}" == 1 ]]; then
        printf 'The LiDAR adapter requires faulty-LiDAR features\n' >&2
        exit 2
      fi
      DENOISER_NAME="${DENOISER_NAME}_lidar64"
      spconv_options+=(--lidar-feature-adapter)
      ;;
    *) printf 'LIDAR_FEATURE_ADAPTER must be 0 or 1\n' >&2; exit 2 ;;
  esac
  LATENT_SCALE=4
  case "${DIFFUSION_CHANNELS:-256}" in
    256) ;;
    128)
      DENOISER_NAME="${DENOISER_NAME}_latent128"
      spconv_options+=(--diffusion-channels 128)
      ;;
    *) printf 'DIFFUSION_CHANNELS must be 128 or 256\n' >&2; exit 2 ;;
  esac
  X0_CLIP=2
  OFFSET_WEIGHT=0
  BATCH_SIZE="${BATCH_SIZE:-}"
  MICROBATCH_SIZE=1
  activation=(--activation-checkpoint)
  checkpointing=on
  TRAIN_LIMIT=
  VAL_LIMIT=
  limits=()
  case "$MODE" in
    train) ;;
    smoke)
      OUT="$OUT/smoke"
      AE_EPOCHS=1
      STAGE2_EPOCHS=1
      TRAIN_LIMIT=16
      VAL_LIMIT=8
      limits=(--train-limit "$TRAIN_LIMIT" --val-limit "$VAL_LIMIT" --skip-final-evaluation)
      ;;
    spconv|spconv-divisor1|spconv-divisor1-offset)
      BATCH_SIZE="${BATCH_SIZE:-2}"
      MICROBATCH_SIZE="$BATCH_SIZE"
      activation=()
      checkpointing=off
      ;;
    *) printf 'Usage: %s [train|smoke|spconv|spconv-divisor1|spconv-divisor1-offset]\n' "$0" >&2; exit 2 ;;
  esac
  BATCH_SIZE="${BATCH_SIZE:-1}"
  case "${RADAR_ACTIVATION_CHECKPOINT:-$checkpointing}" in
    on) activation=(--activation-checkpoint); checkpointing=on ;;
    off) activation=(); checkpointing=off ;;
    *) printf 'RADAR_ACTIVATION_CHECKPOINT must be on or off\n' >&2; exit 2 ;;
  esac

  if [[ "$MODE" == spconv-divisor1 || "$MODE" == spconv-divisor1-offset ]]; then
    LATENT_SCALE=1
    # Keep the effective bound in the frozen decoder's units at ±8.
    X0_CLIP=8
    DENOISER_NAME="${DENOISER_NAME}_divisor1"
  fi
  if [[ "$MODE" == spconv-divisor1-offset ]]; then
    case "${POINT_OFFSETS:-1}" in
      0) DENOISER_NAME="${DENOISER_NAME}_no_offset" ;;
      1)
        OFFSET_WEIGHT=0.2
        DENOISER_NAME="${DENOISER_NAME}_offset${OFFSET_WEIGHT}"
        ;;
      *) printf 'POINT_OFFSETS must be 0 or 1\n' >&2; exit 2 ;;
    esac
    if [[ ! "$STEPS" =~ ^[0-9]+$ || ! "$GRADIENT_STEPS" =~ ^[0-9]+$ ]]; then
      printf 'STEPS and GRADIENT_STEPS must be integers\n' >&2
      exit 2
    fi
    # Keep the original eight-step run resumable at its published path.
    if [[ "$STEPS" != 8 || "$GRADIENT_STEPS" != 8 ]]; then
      DENOISER_NAME="${DENOISER_NAME}_steps${STEPS}"
      if [[ "$GRADIENT_STEPS" != "$STEPS" ]]; then
        DENOISER_NAME="${DENOISER_NAME}_grad${GRADIENT_STEPS}"
      fi
    fi
  fi
  if [[ -n "$RADAR_ABLATION" || -n "$GROUND_CONFIG" ]]; then
    if [[ "$MODE" != spconv-divisor1-offset ]]; then
      printf 'Radar ground targets use the spconv-divisor1-offset launcher mode\n' >&2
      exit 2
    fi
    if [[ -n "$GROUND_CONFIG" ]]; then
      if [[ -n "$RADAR_ABLATION" || ! -f "$GROUND_CONFIG" ]]; then
        printf 'Use either RADAR_ABLATION or a readable RADAR_GROUND_CONFIG\n' >&2
        exit 2
      fi
      GROUND_CONFIG="$(realpath -- "$GROUND_CONFIG")"
      ground_options=(--radar-reconstruction-config "$GROUND_CONFIG")
      config_hash="$(sha256sum "$GROUND_CONFIG")"
      DENOISER_NAME="${DENOISER_NAME}_ground_${config_hash:0:12}"
    else
      case "$RADAR_ABLATION" in
        A|B|C|D|E) ;;
        *) printf 'RADAR_ABLATION must be A, B, C, D or E\n' >&2; exit 2 ;;
      esac
      ground_options=(--radar-ground-ablation "$RADAR_ABLATION")
      DENOISER_NAME="${DENOISER_NAME}_ground_${RADAR_ABLATION}"
    fi
    ground_options+=(--radar-ground-cache-root "${RADAR_GROUND_CACHE:-$CACHE/radar_ground_targets}")
  fi

  if [[ "$MODE" == train || "$MODE" == smoke ]]; then
    BASE="$BASE" CACHE="$CACHE" VOD="$VOD" STAGE2_CODE="$CODE" OUT="$OUT/autoencoders" \
      EPOCHS="$AE_EPOCHS" WORKERS="$WORKERS" FINE_GRID=1 \
      TRAIN_LIMIT="$TRAIN_LIMIT" VAL_LIMIT="$VAL_LIMIT" \
      bash "$CODE/scripts/train_stage2_voxel_autoencoders_ubuntu.sh"
  fi

  source "$BASE/stage2-clean/env.sh"
  if [[ -n "${STAGE2_TMP_ROOT:-}" ]]; then
    export TMPDIR="$STAGE2_TMP_ROOT" TMP="$STAGE2_TMP_ROOT" TEMP="$STAGE2_TMP_ROOT"
  fi
  cd "$CODE"
  export PYTHONPATH="$CODE${PYTHONPATH:+:$PYTHONPATH}"
  spconv_amp_warnings='ignore:`torch.cuda.amp.custom_fwd:FutureWarning:spconv.pytorch.functional,ignore:`torch.cuda.amp.custom_bwd:FutureWarning:spconv.pytorch.functional'
  export PYTHONWARNINGS="${PYTHONWARNINGS:+$PYTHONWARNINGS,}$spconv_amp_warnings"
  geometry_args=(
    --vod-root "$VOD" --data-cache-root "$CACHE/fixed_frames"
    --support-cache-root "$CACHE/radar_support6vox_1p6m" --min-distinct-radar-voxels 6
    --faulty-root "$CACHE/partial_loss_faults" --fault-region-root "$CACHE/fault_regions"
    --lidar-checkpoint "$OUT/autoencoders/clean_lidar/best.ckpt"
  )
  if [[ "$PREPARE_RADAR_TARGETS" == 1 ]]; then
    if ((${#ground_options[@]} == 0)); then
      printf 'Set RADAR_ABLATION or RADAR_GROUND_CONFIG before preparing targets\n' >&2
      exit 2
    fi
    target_storage=()
    if [[ "${RADAR_GROUND_MASK_ONLY:-0}" == 1 ]]; then
      target_storage=(--mask-only)
    fi
    "$STAGE2_PY" -u -m scripts.prepare_stage2_radar_ground "${geometry_args[@]}" \
      --latent-scale "$LATENT_SCALE" "${ground_options[@]}" "${target_storage[@]}"
    exit
  fi
  if [[ "$WORKERS" != 0 ]]; then
    # Keep multiprocessing's Unix sockets on a short, local path.
    WORKER_TMP="$(mktemp -d "${STAGE2_WORKER_TMP_ROOT:-${STAGE2_TMP_ROOT:-/dev/shm}}/stage2.${UID}.XXXXXXXX")"
    trap 'rmdir -- "$WORKER_TMP" 2>/dev/null || true' EXIT
    export TMPDIR="$WORKER_TMP" TMP="$WORKER_TMP" TEMP="$WORKER_TMP"
    "$STAGE2_PY" -c '
from multiprocessing.connection import Listener
import os
from pathlib import Path
from tempfile import TemporaryDirectory

root = os.environ["TMPDIR"]
try:
    with TemporaryDirectory(prefix="pymp-", dir=root) as directory:
        with Listener(str(Path(directory) / "listener-xxxxxxxx"), family="AF_UNIX"):
            pass
except OSError as error:
    raise SystemExit(f"Cannot create a Stage II worker socket under {root}: {error}")
'
    printf 'Stage II worker sockets in %s\n' "$WORKER_TMP"
  fi
  RADAR="$CACHE/radar_filtered_cache6vox_1p6m"
  selection=(--select-in-gate-iou-checkpoint)
  if [[ -n "${RADAR_FIXED_IN_GATE_THRESHOLD:-}" ]]; then
    selection=(--fixed-in-gate-threshold "$RADAR_FIXED_IN_GATE_THRESHOLD")
    DENOISER_NAME="${DENOISER_NAME}_fixed_iou${RADAR_FIXED_IN_GATE_THRESHOLD}"
  fi
  if [[ "${RADAR_EXACT_IN_GATE_ONLY:-0}" == 1 ]]; then
    selection+=(--exact-in-gate-only)
  fi
  if [[ -n "${RADAR_FORWARD_TIMESTEP:-}" ]]; then
    selection+=(--forward-timestep "$RADAR_FORWARD_TIMESTEP")
  fi
  if [[ "${RADAR_MIRROR_YAW_AUGMENTATION:-0}" == 1 ]]; then
    selection+=(--mirror-yaw-augmentation)
  fi
  DENOISER="$OUT/$DENOISER_NAME"
  resume=()
  benchmark=()
  evaluation=()
  if [[ -n "${RADAR_SWEEP_EPOCH:-}" ]]; then
    if [[ ! "$RADAR_SWEEP_EPOCH" =~ ^[1-9][0-9]*$ || -n "${RADAR_BENCHMARK_DIR:-}" ]]; then
      printf 'Set RADAR_SWEEP_EPOCH to a positive epoch without benchmarking\n' >&2
      exit 2
    fi
    evaluation=(--phase evaluate --checkpoint "$DENOISER/best_in_gate_iou.ckpt"
                --validation-threshold-sweep --expected-checkpoint-epoch "$RADAR_SWEEP_EPOCH")
    DENOISER="$DENOISER/threshold-sweep-epoch-$RADAR_SWEEP_EPOCH"
  elif [[ -n "${RADAR_BENCHMARK_DIR:-}" ]]; then
    DENOISER="$RADAR_BENCHMARK_DIR"
    benchmark=(--benchmark-frames "${RADAR_BENCHMARK_FRAMES:-96}" --benchmark-timing)
  elif [[ -s "$DENOISER/last.ckpt" ]]; then
    resume=(--resume "$DENOISER/last.ckpt")
  elif [[ -n "${RADAR_INIT_WEIGHTS:-}" ]]; then
    resume=(--init-weights "$RADAR_INIT_WEIGHTS")
    if [[ -n "${RADAR_INIT_EPOCH:-}" ]]; then
      resume+=(--expected-checkpoint-epoch "$RADAR_INIT_EPOCH")
    fi
  fi
  mkdir -p "$DENOISER"

  printf '\nFine-grid SpConv | batch %s | workers %s | activation checkpointing %s | %s levels\n' \
    "$BATCH_SIZE" "$WORKERS" "$checkpointing" "$SPCONV_LEVELS"
  "$STAGE2_PY" -u -m scripts.train_stage2_minkowski_completion \
    "${geometry_args[@]}" \
    --radar-cache-root "$RADAR" --radar-feature-root "$RADAR" \
    --faulty-lidar-checkpoint "$OUT/autoencoders/faulty_lidar_voxel/best.ckpt" \
    --radar-checkpoint "$OUT/autoencoders/radar_voxel/best.ckpt" \
    --architecture spconv_unet_fine_grid --spconv-levels "$SPCONV_LEVELS" "${spconv_options[@]}" \
    --radar-encoder voxel --faulty-lidar-encoder voxel \
    --prediction-type x0 --mse-weight "$MSE_WEIGHT" --bce-weight "$BCE_WEIGHT" \
    --point-offset-weight "$OFFSET_WEIGHT" \
    --latent-scale "$LATENT_SCALE" --x0-clip "$X0_CLIP" \
    --rollout-steps "$STEPS" --gradient-steps "$GRADIENT_STEPS" --validation-steps "$STEPS" \
    "${selection[@]}" --epochs "$STAGE2_EPOCHS" --lr "$STAGE2_LR" \
    --batch-size "$BATCH_SIZE" --train-microbatch-size "$MICROBATCH_SIZE" \
    --workers "$WORKERS" --output-root "$DENOISER" \
    "${activation[@]}" "${limits[@]}" "${resume[@]}" "${ground_options[@]}" "${benchmark[@]}" "${evaluation[@]}" \
    2>&1 | tee -a "$DENOISER/train.log"
)
