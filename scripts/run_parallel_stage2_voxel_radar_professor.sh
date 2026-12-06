#!/usr/bin/env bash
# Use the selected radar self-AE as frozen conditioning for both-branch completion.
set -euo pipefail

phase=${1:-all}
case "$phase" in
  smoke|evaluate|all) ;;
  *) echo "Usage: $0 [smoke|evaluate|all]" >&2; exit 2 ;;
esac

BASE=${BASE:-/mnt/3D10B36523559581/Gianluca}
DATA=${DATA:-$BASE/sensor_fusion_outputs/sensor_fusion_outputs}
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
PY=${PY:-$BASE/Sensor-Fusion/.venv_model_v2/bin/python}
CACHE=${CACHE:-$DATA/e2e_pointnetpp1024_lpcr_stage2_partial_only_20261124}
OUT=${OUT:-$DATA/stage2_parallel_ground_voxel_radar}
SOURCE=${RADAR_AE_RUN:-$DATA/stage2_spconv_encoder_combinations_radar128_bce1_20261206}
RADAR_VOXEL_AE=${RADAR_VOXEL_AE:-$SOURCE/radar_voxel/best.ckpt}
DECODER=${LIDAR_DECODER:-$BASE/sensor_fusion_outputs/minkowski_lidar_ae_stage2grid_20261125/model/best.ckpt}
if [[ ! -s "$DECODER" ]]; then
  DECODER="$DATA/minkowski_lidar_ae_stage2grid_20261125/model/best.ckpt"
fi
RADAR_STAGE2_EPOCHS=${RADAR_STAGE2_EPOCHS:-100}
BRANCH_OUT="$OUT/radar_stage2"
SNAPSHOT="$OUT/radar_assets/best_encoder.ckpt"
ORIGINAL_GROUND="$DATA/stage2_parallel_ground_radar/ground_model"
if [[ -z "${GROUND_OUT:-}" && -s "$ORIGINAL_GROUND/last.ckpt" ]]; then
  GROUND_OUT="$ORIGINAL_GROUND"
fi
GROUND_OUT=${GROUND_OUT:-$OUT/ground_model}

[[ -x "$PY" ]] || { echo "Missing professor Python: $PY" >&2; exit 1; }
[[ -s "$DECODER" ]] || { echo "Missing frozen LiDAR decoder: $DECODER" >&2; exit 1; }

snapshot_file() {
  local source=$1 target=$2
  mkdir -p "$(dirname "$target")"
  cp -- "$source" "$target.tmp.$$"
  mv -f -- "$target.tmp.$$" "$target"
}

if [[ ! -s "$SNAPSHOT" ]]; then
  [[ -s "$RADAR_VOXEL_AE" ]] || {
    echo "Missing radar self-autoencoder: $RADAR_VOXEL_AE" >&2
    echo "Set RADAR_VOXEL_AE to the best.ckpt from the radar self-AE run." >&2
    exit 1
  }
  snapshot_file "$RADAR_VOXEL_AE" "$SNAPSHOT"
  echo "Saved a frozen copy of $RADAR_VOXEL_AE"
fi

encoder_info=$("$PY" -c '
import sys, torch
checkpoint = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
identity = checkpoint["identity"]
width = identity.get("encoder_width", 64)
if not identity.get("stage2_cropped_radar") or width not in (64, 128):
    sys.exit("Expected a cropped voxel radar self-autoencoder checkpoint.")
print(width, checkpoint["epoch"])
' "$SNAPSHOT")
read -r RADAR_WIDTH RADAR_AE_EPOCH <<< "$encoder_info"
echo "Frozen voxel radar autoencoder: width $RADAR_WIDTH, epoch $RADAR_AE_EPOCH, $SNAPSHOT"

# Reuse the earlier Stage II branch only when its saved conditioning weights
# match the exact frozen radar checkpoint and its validation threshold is ready.
source_matches() {
  "$PY" -c '
import hashlib, json, pathlib, sys, torch
def checksum(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

run, radar, faulty, decoder = map(pathlib.Path, sys.argv[1:])
model_path = run / "best_iou.ckpt"
report_path = run / "selected_val_test.json"
if not all(path.is_file() for path in (model_path, report_path, faulty)):
    sys.exit(1)
saved = torch.load(model_path, map_location="cpu", weights_only=True)
report = json.loads(report_path.read_text())
identity = saved["identity"]
matched = (
    identity["architecture"] == "spconv_unet"
    and identity["radar_encoder"] == "voxel"
    and identity["faulty_lidar_encoder"] == "voxel"
    and identity["radar_checkpoint_sha256"] == checksum(radar)
    and identity["faulty_lidar_checkpoint_sha256"] == checksum(faulty)
    and identity["lidar_checkpoint_sha256"] == checksum(decoder)
    and report["checkpoint_sha256"] == checksum(model_path)
    and report["checkpoint_epoch"] == saved["epoch"]
)
sys.exit(0 if matched else 1)
' "$1" "$SNAPSHOT" "$2" "$DECODER"
}

RADAR_RUN="$BRANCH_OUT/voxel_voxel"
FAULTY_LIDAR="$BRANCH_OUT/faulty_lidar_voxel/best.ckpt"
PRIOR_FAULTY="$SOURCE/faulty_lidar_voxel/best.ckpt"
if [[ ! -s "$RADAR_RUN/last.ckpt" ]] && source_matches "$SOURCE/voxel_voxel" "$PRIOR_FAULTY"; then
  RADAR_RUN="$SOURCE/voxel_voxel"
  FAULTY_LIDAR="$PRIOR_FAULTY"
  echo "Reusing the matching voxel-conditioned Stage II model: $RADAR_RUN"
elif ! source_matches "$RADAR_RUN" "$FAULTY_LIDAR"; then
  if [[ "$phase" != all ]]; then
    echo "No finished matching voxel Stage II checkpoint. Run this launcher with all." >&2
    exit 1
  fi
  if [[ ! -s "$FAULTY_LIDAR" && -s "$PRIOR_FAULTY" ]] && "$PY" -c '
import hashlib, pathlib, sys, torch
def checksum(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

checkpoint, decoder, fault_root = map(pathlib.Path, sys.argv[1:])
saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
expected = {split: checksum(fault_root / split / "manifest.json") for split in ("train", "val")}
valid = (
    saved.get("variant") == "voxelnet"
    and saved.get("decoder_sha256") == checksum(decoder)
    and saved.get("source_fault_manifest_sha256") == expected
)
sys.exit(0 if valid else 1)
' "$PRIOR_FAULTY" "$DECODER" "$CACHE/partial_loss_faults"; then
    snapshot_file "$PRIOR_FAULTY" "$FAULTY_LIDAR"
    echo "Reusing the faulty-LiDAR voxel encoder from $PRIOR_FAULTY"
  fi
  BASE="$BASE" DATA="$DATA" REPO="$REPO" PY="$PY" CACHE_OUT="$CACHE" \
    OUT="$BRANCH_OUT" CONFIGURATION=voxel_voxel LIDAR_CKPT="$DECODER" \
    FAULT_ENCODER_ROOT="$BRANCH_OUT" VOXEL_RADAR_CKPT="$SNAPSHOT" \
    RADAR_VOXEL_WIDTH="$RADAR_WIDTH" EPOCHS="$RADAR_STAGE2_EPOCHS" \
    bash "$REPO/scripts/run_stage2_spconv_encoder_combinations_professor.sh" all
  if ! source_matches "$RADAR_RUN" "$FAULTY_LIDAR"; then
    echo "The trained Stage II checkpoint does not match the frozen voxel encoder." >&2
    exit 1
  fi
fi

BASE="$BASE" DATA="$DATA" REPO="$REPO" PY="$PY" CACHE="$CACHE" OUT="$OUT" \
  GROUND_OUT="$GROUND_OUT" RADAR_RUN="$RADAR_RUN" RADAR_ENCODER="$SNAPSHOT" \
  FAULTY_LIDAR_CKPT="$FAULTY_LIDAR" LIDAR_DECODER="$DECODER" \
  bash "$REPO/scripts/run_parallel_stage2_completion_professor.sh" "$phase"
