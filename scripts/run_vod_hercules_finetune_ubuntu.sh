#!/usr/bin/env bash
set -euo pipefail

CODE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export BASE="${BASE:-/mnt/3D10B36523559581/Gianluca}"
export CACHE="${VOD_CACHE:-$BASE/Cache}"
export STAGE2_TMP_ROOT="${STAGE2_TMP_ROOT:-/dev/shm}"
SOURCE_WORK="${HERCULES_WORK:-/media/arrubuntu20/SSD_2/HeRCULES_Stage2_40sweeps}"
SOURCE_EPOCH="${HERCULES_SOURCE_EPOCH:-25}"
if [[ ! "$SOURCE_EPOCH" =~ ^[1-9][0-9]*$ ]]; then
  printf 'HERCULES_SOURCE_EPOCH must be a positive epoch\n' >&2
  exit 2
fi
MODEL=spconv_3level_mse0.5_bce1.5_lidar64_latent128_divisor1_no_offset_steps1_ground_B_fixed_iou0.5
REFERENCE_OUT="${VOD_FINETUNE_REFERENCE_OUT:-$HOME/stage2-vod-from-hercules40-epoch$SOURCE_EPOCH}"
FORWARD_TIMESTEP="${VOD_FORWARD_TIMESTEP:-}"
BCE_DROPOUT="${VOD_BCE_DROPOUT:-0}"
SUFFIX=
if [[ -n "$FORWARD_TIMESTEP" ]]; then
  if [[ ! "$FORWARD_TIMESTEP" =~ ^(0|[1-9][0-9]{0,2})$ ]]; then
    printf 'VOD_FORWARD_TIMESTEP must be between 0 and 999\n' >&2
    exit 2
  fi
  SUFFIX="-t$FORWARD_TIMESTEP"
fi
if [[ "$BCE_DROPOUT" != 0 ]]; then
  if [[ ! "$BCE_DROPOUT" =~ ^0\.[0-9]+$ ]]; then
    printf 'VOD_BCE_DROPOUT must be a probability in [0, 1)\n' >&2
    exit 2
  fi
  SUFFIX="$SUFFIX-bcedrop$BCE_DROPOUT"
fi
source_default="$SOURCE_WORK/models/$MODEL/best_in_gate_iou.ckpt"
if [[ -s "$REFERENCE_OUT/hercules_epoch${SOURCE_EPOCH}.ckpt" ]]; then
  source_default="$REFERENCE_OUT/hercules_epoch${SOURCE_EPOCH}.ckpt"
fi
SOURCE_CHECKPOINT="${HERCULES_CHECKPOINT:-$source_default}"
SOURCE_ENCODERS="$(realpath -e -- "$SOURCE_WORK/models/autoencoders")"
export OUT="${VOD_FINETUNE_OUT:-$REFERENCE_OUT$SUFFIX}"
mkdir -p "$OUT"
exec 9>"$OUT/run.lock"
flock -n 9 || { printf 'A fine-tuning process already uses %s\n' "$OUT" >&2; exit 1; }

source "$BASE/stage2-clean/env.sh"
if [[ ! -d "$STAGE2_TMP_ROOT" || ! -w "$STAGE2_TMP_ROOT" ]]; then
  printf 'Cannot write runtime temporary files in %s\n' "$STAGE2_TMP_ROOT" >&2
  exit 1
fi
export TMPDIR="$STAGE2_TMP_ROOT" TMP="$STAGE2_TMP_ROOT" TEMP="$STAGE2_TMP_ROOT"
printf 'Runtime temporary files: %s\n' "$TMPDIR"
export STAGE2_CODE="$CODE"
for split in train val test; do
  for directory in fixed_frames radar_support6vox_1p6m partial_loss_faults fault_regions radar_filtered_cache6vox_1p6m; do
    manifest="$CACHE/$directory/$split/manifest.json"
    test -s "$manifest" || { printf 'Missing VoD cache manifest at %s\n' "$manifest" >&2; exit 1; }
  done
done
VOD=$("$STAGE2_PY" -c '
import json, sys
with open(sys.argv[1]) as file:
    manifest = json.load(file)
if manifest["radar_variant"] != "radar_20frames_verified_doppler_radial":
    raise SystemExit("Expected the cached VoD 20-sweep radar input")
print(manifest["vod_root"])
' "$CACHE/fixed_frames/train/manifest.json")
export VOD

PINNED="$OUT/hercules_epoch${SOURCE_EPOCH}.ckpt"
CANDIDATE="$PINNED"
if [[ ! -s "$PINNED" ]]; then
  test -s "$SOURCE_CHECKPOINT" || { printf 'Missing HeRCULES checkpoint at %s\n' "$SOURCE_CHECKPOINT" >&2; exit 1; }
  CANDIDATE="$(mktemp "$OUT/.hercules-epoch${SOURCE_EPOCH}.XXXXXX")"
  trap 'rm -f -- "$CANDIDATE"' EXIT
  cp -- "$SOURCE_CHECKPOINT" "$CANDIDATE"
fi
"$STAGE2_PY" -c '
import hashlib
from pathlib import Path
import sys

import torch

path, expected, encoder_dir = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
source = torch.load(path, map_location="meta", weights_only=True)
selection = source.get("iou_selection", {})
if source["epoch"] != expected:
    raise SystemExit("Requested HeRCULES epoch {} but this checkpoint is epoch {}. "
                     "Set HERCULES_CHECKPOINT to the saved epoch {} file.".format(expected, source["epoch"], expected))
if selection.get("objective") != "in_gate" or selection.get("threshold") != 0.5:
    raise SystemExit("Expected a best exact in-gate checkpoint selected at 0.5")
for name, identity_key in (
    ("clean_lidar", "lidar_checkpoint_sha256"),
    ("faulty_lidar_voxel", "faulty_lidar_checkpoint_sha256"),
    ("radar_voxel", "radar_checkpoint_sha256"),
):
    frozen = encoder_dir / name / "best.ckpt"
    with frozen.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if source["identity"][identity_key] != digest:
        raise SystemExit(f"Frozen checkpoint differs from the original HeRCULES run: {frozen}")
print("HeRCULES epoch {} | source exact in-gate IoU {:.2%} @ 0.5".format(expected, selection["iou"]))
' "$CANDIDATE" "$SOURCE_EPOCH" "$SOURCE_ENCODERS"
if [[ "$CANDIDATE" != "$PINNED" ]]; then
  mv -- "$CANDIDATE" "$PINNED"
  trap - EXIT
fi
if [[ ! -e "$OUT/autoencoders" && ! -L "$OUT/autoencoders" ]]; then
  ln -s -- "$SOURCE_ENCODERS" "$OUT/autoencoders"
fi
if [[ "$(realpath -e -- "$OUT/autoencoders")" != "$SOURCE_ENCODERS" ]]; then
  printf 'Wrong frozen encoder directory at %s\n' "$OUT/autoencoders" >&2
  exit 1
fi

unset SPCONV_INITIAL_WIDTH RADAR_GROUND_CONFIG RADAR_BENCHMARK_DIR RADAR_SWEEP_EPOCH
export BATCH_SIZE="${VOD_FINETUNE_BATCH_SIZE:-4}" WORKERS="${VOD_FINETUNE_WORKERS:-8}"
export STAGE2_EPOCHS="${VOD_FINETUNE_EPOCHS:-30}" STAGE2_LR="${VOD_FINETUNE_LR:-5e-5}"
export RADAR_ACTIVATION_CHECKPOINT=off
export SPCONV_LEVELS=3 SPCONV_WIDE=0 SPCONV_ONE_DOWNSAMPLE=0
export LIDAR_FEATURE_ADAPTER=1 RADAR_ONLY_FEATURES=0 REUSE_PRETRAINED_LIDAR=1
export DIFFUSION_CHANNELS=128 STEPS=1 GRADIENT_STEPS=1 POINT_OFFSETS=0
export RADAR_ABLATION=B RADAR_FIXED_IN_GATE_THRESHOLD=0.5 RADAR_EXACT_IN_GATE_ONLY=1
target_default="$OUT/ground_targets"
if [[ -n "$SUFFIX" && -d "$REFERENCE_OUT/ground_targets" ]]; then
  target_default="$REFERENCE_OUT/ground_targets"
fi
export RADAR_GROUND_CACHE="${VOD_FINETUNE_GROUND_CACHE:-$target_default}"
export RADAR_INIT_WEIGHTS="$PINNED" RADAR_INIT_EPOCH="$SOURCE_EPOCH"
export RADAR_FORWARD_TIMESTEP="$FORWARD_TIMESTEP"
export RADAR_BCE_DROPOUT="$BCE_DROPOUT"

LAUNCH="$CODE/scripts/run_stage2_fine_grid_ubuntu.sh"
if [[ ! -s "$OUT/$MODEL/last.ckpt" ]]; then
  RADAR_GROUND_MASK_ONLY=1 PREPARE_RADAR_TARGETS=1 bash "$LAUNCH" spconv-divisor1-offset
fi
PREPARE_RADAR_TARGETS=0 bash "$LAUNCH" spconv-divisor1-offset
