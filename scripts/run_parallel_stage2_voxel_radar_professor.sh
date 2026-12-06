#!/usr/bin/env bash
# Use the selected radar self-AE as frozen conditioning for both-branch completion.
set -euo pipefail

phase=${1:-all}
case "$phase" in
  cache|radar_ae|smoke|evaluate|all) ;;
  *) echo "Usage: $0 [cache|radar_ae|smoke|evaluate|all]" >&2; exit 2 ;;
esac

BASE=${BASE:-/mnt/3D10B36523559581/Gianluca}
DATA=${DATA:-$BASE/sensor_fusion_outputs/sensor_fusion_outputs}
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
PY=${PY:-$BASE/Sensor-Fusion/.venv_model_v2/bin/python}
VOD=${VOD:-/mnt/3D10B36523559581/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC}
CACHE=${CACHE:-$DATA/e2e_pointnetpp1024_lpcr_stage2_partial_only_20261124}
OUT=${OUT:-$DATA/stage2_parallel_ground_voxel_radar_6vox_1p6m}
SUPPORT=${SUPPORT:-$CACHE/radar_support6vox_1p6m}
FILTERED_RADAR=${FILTERED_RADAR:-$CACHE/radar_filtered_cache6vox_1p6m}
SOURCE=${RADAR_AE_RUN:-$DATA/stage2_spconv_encoder_combinations_radar128_bce1_20261206}
RADAR_VOXEL_AE=${RADAR_VOXEL_AE:-$SOURCE/radar_voxel/best.ckpt}
RADAR_AE_OUT=${RADAR_AE_OUT:-$DATA/stage2_radar_voxel128_6vox_1p6m}
RADAR_AE_EPOCHS=${RADAR_AE_EPOCHS:-100}
RADAR_AE_BATCH=${RADAR_AE_BATCH:-4}
WORKERS=${WORKERS:-4}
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
mkdir -p "$OUT" "$BASE/rtmp"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$BASE/stage2-openblas-runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TMPDIR="$BASE/rtmp" OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 CROSSMODAL_GPU_NEIGHBORS=0
cd "$REPO"

prepare_filtered_radar() {
  local split
  for split; do
    "$PY" -u -m scripts.pointnetpp_stage2_radar_data --vod-root "$VOD" \
      --cache-root "$FILTERED_RADAR" --split "$split" --min-distinct-radar-voxels 6
  done
}

prepare_caches() {
  local split
  for split in both test; do
    "$PY" -u -m scripts.cache_radar_pruner_stage1 --vod-root "$VOD" \
      --data-cache-root "$CACHE/fixed_frames" --output-root "$SUPPORT" \
      --split "$split" --radius-m 1.6 --min-distinct-radar-voxels 6 --num-workers "$WORKERS"
  done
  prepare_filtered_radar train val test
}

if [[ "$phase" == cache ]]; then
  prepare_caches
  exit
fi
if [[ "$phase" == radar_ae ]]; then
  prepare_filtered_radar train val
  mkdir -p "$RADAR_AE_OUT"
  resume=()
  if [[ -s "$RADAR_AE_OUT/last.ckpt" ]]; then
    resume=(--resume "$RADAR_AE_OUT/last.ckpt")
  fi
  "$PY" -u -m models.radar_lidar_crossmodal_v1.train_radar_self_autoencoder \
    --raw-root "$CACHE/fixed_frames" --cache-root "$FILTERED_RADAR" \
    --stage2-radar-root "$FILTERED_RADAR" --min-distinct-radar-voxels 6 \
    --encoder-width 128 --output-root "$RADAR_AE_OUT" --epochs "$RADAR_AE_EPOCHS" \
    --batch-size "$RADAR_AE_BATCH" --num-workers "$WORKERS" \
    "${resume[@]}" 2>&1 | tee -a "$RADAR_AE_OUT/train.log"
  exit
fi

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
echo 'Radar reconstruction and conditioning both use at least 6 radar voxels within 1.6 m.'
if [[ "$phase" == all ]]; then
  prepare_caches
fi

# Reuse the earlier Stage II branch only when its saved conditioning weights
# match the exact frozen radar checkpoint and its validation threshold is ready.
source_matches() {
  "$PY" -c '
import hashlib, json, pathlib, sys, torch
def checksum(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

run, radar, faulty, decoder, support, filtered = map(pathlib.Path, sys.argv[1:])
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
    and identity.get("min_distinct_radar_voxels", 12) == 6
    and identity["radar_checkpoint_sha256"] == checksum(radar)
    and identity["faulty_lidar_checkpoint_sha256"] == checksum(faulty)
    and identity["lidar_checkpoint_sha256"] == checksum(decoder)
    and report["checkpoint_sha256"] == checksum(model_path)
    and report["checkpoint_epoch"] == saved["epoch"]
    and all(identity["manifests"][split][key] == checksum(root / split / "manifest.json")
            for split in ("train", "val", "test")
            for key, root in (("support", support), ("filtered_radar", filtered)))
)
sys.exit(0 if matched else 1)
' "$1" "$SNAPSHOT" "$2" "$DECODER" "$SUPPORT" "$FILTERED_RADAR"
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
  BASE="$BASE" DATA="$DATA" REPO="$REPO" PY="$PY" VOD="$VOD" CACHE_OUT="$CACHE" \
    OUT="$BRANCH_OUT" CONFIGURATION=voxel_voxel LIDAR_CKPT="$DECODER" \
    FAULT_ENCODER_ROOT="$BRANCH_OUT" VOXEL_RADAR_CKPT="$SNAPSHOT" \
    SUPPORT="$SUPPORT" FILTERED_RADAR="$FILTERED_RADAR" RADAR_MIN_VOXELS=6 WORKERS="$WORKERS" \
    RADAR_VOXEL_WIDTH="$RADAR_WIDTH" EPOCHS="$RADAR_STAGE2_EPOCHS" \
    bash "$REPO/scripts/run_stage2_spconv_encoder_combinations_professor.sh" all
  if ! source_matches "$RADAR_RUN" "$FAULTY_LIDAR"; then
    echo "The trained Stage II checkpoint does not match the frozen voxel encoder." >&2
    exit 1
  fi
fi

BASE="$BASE" DATA="$DATA" REPO="$REPO" PY="$PY" VOD="$VOD" CACHE="$CACHE" OUT="$OUT" \
  SUPPORT="$SUPPORT" FILTERED_RADAR="$FILTERED_RADAR" WORKERS="$WORKERS" \
  GROUND_OUT="$GROUND_OUT" RADAR_RUN="$RADAR_RUN" RADAR_ENCODER="$SNAPSHOT" \
  FAULTY_LIDAR_CKPT="$FAULTY_LIDAR" LIDAR_DECODER="$DECODER" \
  bash "$REPO/scripts/run_parallel_stage2_completion_professor.sh" "$phase"
