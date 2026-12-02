#!/usr/bin/env bash
# One frozen target AE, four frozen conditioning encoders, and 20 epsilon models.
set -euo pipefail

BASE=${BASE:-/mnt/3D10B36523559581/Gianluca}
MODE=${1:-all}
[[ "$MODE" == all || "$MODE" == smoke ]] || {
  echo 'Usage: run_stage2_architecture_matrix_professor.sh [smoke|all]' >&2; exit 2;
}
DATA=${DATA:-$BASE/sensor_fusion_outputs/sensor_fusion_outputs}
REPO=${REPO:-$BASE/sensor_fusion_outputs/Thesis-1-stage2-architecture-matrix}
PY=${PY:-$BASE/Sensor-Fusion/.venv_model_v2/bin/python}
VOD=${VOD:-/mnt/3D10B36523559581/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC}
CACHE_OUT=${CACHE_OUT:-$DATA/e2e_pointnetpp1024_lpcr_stage2_partial_only_20261124}
if [[ "$MODE" == smoke ]]; then
  OUT=${OUT:-$DATA/stage2_architecture_matrix_smoke_20261202}
  SHARED_EPOCHS=1
  SHARED_LIMITS=(--train-limit 32 --val-limit 8)
  AUDIT_FRAMES=8
  EARLY_STOP_PATIENCE=0
else
  OUT=${OUT:-$DATA/stage2_architecture_matrix_20261201}
  SHARED_EPOCHS=100
  SHARED_LIMITS=()
  AUDIT_FRAMES=64
  EARLY_STOP_PATIENCE=${EARLY_STOP_PATIENCE:-15}
fi
DEPS=${DEPS:-$BASE/stage2-architecture-deps}
UPSTREAM=${UPSTREAM:-$DEPS/D-PCC}
WORKERS=${WORKERS:-2}
STAGE2_BATCH=${STAGE2_BATCH:-4}
SEED=${SEED:-3103}

[[ -x "$PY" && -d "$VOD" && -s "$REPO/scripts/train_stage2_minkowski_completion.py" ]] || {
  echo 'Missing professor Python, VoD, or pinned Stage-II source' >&2; exit 1;
}
mkdir -p "$OUT" "$BASE/rtmp"
TORCH_LIB=$("$PY" -c 'import torch; from pathlib import Path; print(Path(torch.__file__).parent / "lib")')
export LD_LIBRARY_PATH="$TORCH_LIB:$BASE/stage2-openblas-runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$REPO:$DEPS/python:$UPSTREAM/models:$UPSTREAM/models/pointops${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="$BASE/rtmp" OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 CROSSMODAL_GPU_NEIGHBORS=0
cd "$REPO"

report_status() {
  if [[ -s "$OUT/shared_assets.json" && -s "$OUT/capacity.json" ]]; then
    "$PY" -m scripts.report_stage2_architecture_matrix --output-root "$OUT" || true
  fi
}
trap report_status EXIT

require_existing_cache() {
  for split in train val test; do
    for folder in fixed_frames radar_support12vox_1p6m partial_loss_faults radar_filtered_cache; do
      [[ -s "$CACHE_OUT/$folder/$split/manifest.json" ]] || {
        echo "Missing immutable $folder/$split cache. Run the existing partial-only cache preparation first: $CACHE_OUT" >&2
        exit 1
      }
    done
  done
  # Footprints are deterministic metadata of the already-cached partial-loss
  # injector. Build them only when absent; this never creates a fault sample.
  if [[ ! -s "$CACHE_OUT/fault_regions/train/regions.json" ||
        ! -s "$CACHE_OUT/fault_regions/val/regions.json" ||
        ! -s "$CACHE_OUT/fault_regions/test/regions.json" ]]; then
    "$PY" -u -m scripts.cache_stage2_fault_regions \
      --vod-root "$VOD" --data-cache-root "$CACHE_OUT/fixed_frames" \
      --faulty-root "$CACHE_OUT/partial_loss_faults" \
      --output-root "$CACHE_OUT/fault_regions" --split all
  fi
  for split in train val test; do
    [[ -s "$CACHE_OUT/fault_regions/$split/manifest.json" &&
       -s "$CACHE_OUT/fault_regions/$split/regions.json" ]] || {
      echo "Missing frozen injector footprint for $split" >&2; exit 1;
    }
  done
  "$PY" -c 'import torch, MinkowskiEngine, pointops_cuda, spconv.pytorch; from mamba_ssm import Mamba; print("All CUDA backbones available:", torch.cuda.get_device_name())'
}

train_target() {
  if [[ "$MODE" == all ]]; then
    "$PY" -u -m scripts.train_lidar_minkowski_ae \
      --phase cache --vod-root "$VOD" --cache-root "$OUT/clean_voxels" \
      --output-root "$OUT/target_ae"
  fi
  resume=()
  [[ ! -s "$OUT/target_ae/last.ckpt" ]] || resume=(--resume "$OUT/target_ae/last.ckpt")
  "$PY" -u -m scripts.train_lidar_minkowski_ae \
    --phase train --vod-root "$VOD" --cache-root "$OUT/clean_voxels" \
    --output-root "$OUT/target_ae" --epochs "$SHARED_EPOCHS" --batch-size 1 \
    --width 32 --levels 1 --num-workers "$WORKERS" --seed "$SEED" \
    --early-stop-patience "$EARLY_STOP_PATIENCE" \
    "${SHARED_LIMITS[@]}" "${resume[@]}" \
    2>&1 | tee -a "$OUT/target_ae.log"
  [[ -s "$OUT/target_ae/last.ckpt" ]] || exit 1
  "$PY" -u -m scripts.audit_lidar_minkowski_ae \
    --vod-root "$VOD" --cache-root "$OUT/clean_voxels" \
    --checkpoint "$OUT/target_ae/last.ckpt" \
    --output-json "$OUT/target_ae_audit.json" --frames "$AUDIT_FRAMES"
  "$PY" -c 'import json,sys; r=json.load(open(sys.argv[1])); assert r["target_free_decode_identical"], "Decoder accessed clean target"' \
    "$OUT/target_ae_audit.json"
}

train_radar_pointnet2() {
  "$PY" -u -m scripts.train_pointnetpp_stage2_radar \
    --variant pointnetpp --cache-root "$CACHE_OUT/radar_filtered_cache" \
    --output-root "$OUT/radar_pointnet2" --epochs "$SHARED_EPOCHS" --batch-size 4 \
    --workers "$WORKERS" --input-points 2048 --anchors 512 \
    --width 768 --children 4 --dropout-p 0 --seed "$SEED" \
    --early-stop-patience "$EARLY_STOP_PATIENCE" \
    "${SHARED_LIMITS[@]}" \
    2>&1 | tee -a "$OUT/radar_pointnet2.log"
  [[ -s "$OUT/radar_pointnet2/best_iou.ckpt" ]] || exit 1
}

train_radar_voxel() {
  resume=()
  [[ ! -s "$OUT/radar_voxel/last.ckpt" ]] || resume=(--resume "$OUT/radar_voxel/last.ckpt")
  "$PY" -u -m models.radar_lidar_crossmodal_v1.train_radar_self_autoencoder \
    --raw-root "$CACHE_OUT/fixed_frames" --cache-root "$OUT/radar_voxel_unused" \
    --stage2-radar-root "$CACHE_OUT/radar_filtered_cache" \
    --output-root "$OUT/radar_voxel" --epochs "$SHARED_EPOCHS" --batch-size 8 \
    --num-workers "$WORKERS" --seed "$SEED" \
    --early-stop-patience "$EARLY_STOP_PATIENCE" \
    "${SHARED_LIMITS[@]}" "${resume[@]}" \
    2>&1 | tee -a "$OUT/radar_voxel.log"
  [[ -s "$OUT/radar_voxel/best.ckpt" ]] || exit 1
}

train_faulty_lidar() {
  local variant=$1
  local name=$2
  "$PY" -u -m scripts.train_lidar_encoder_ablation \
    --phase train --variant "$variant" --vod-root "$VOD" \
    --cache-root "$OUT/clean_voxels" \
    --source-fault-root "$CACHE_OUT/partial_loss_faults" \
    --decoder-checkpoint "$OUT/target_ae/last.ckpt" \
    --output-root "$OUT/$name" --epochs "$SHARED_EPOCHS" --width 128 \
    --workers "$WORKERS" --distill-weight 0.05 --seed "$SEED" \
    --early-stop-patience "$EARLY_STOP_PATIENCE" \
    "${SHARED_LIMITS[@]}" \
    2>&1 | tee -a "$OUT/$name.log"
  [[ -s "$OUT/$name/best.ckpt" ]] || exit 1
}

cache_point_features() {
  for split in train val test; do
    limit_args=()
    if [[ "$MODE" == smoke ]]; then
      case "$split" in
        train) limit_args=(--limit 32) ;;
        val) limit_args=(--limit 8) ;;
        test) limit_args=(--limit 1) ;;
      esac
    fi
    "$PY" -u -m scripts.cache_pointnetpp_stage2_features \
      --radar-cache-root "$CACHE_OUT/radar_filtered_cache" \
      --radar-checkpoint "$OUT/radar_pointnet2/best_iou.ckpt" \
      --output-root "$OUT/radar_features" --split "$split" \
      "${limit_args[@]}" --device cuda \
      2>&1 | tee -a "$OUT/radar_features.log"
  done
}

lock_shared() {
  "$PY" -m scripts.write_stage2_architecture_shared \
    --cache-out "$CACHE_OUT" --output-root "$OUT" --seed "$SEED" \
    --early-stop-patience "$EARLY_STOP_PATIENCE"
  if [[ -s "$OUT/shared_assets.json" ]]; then
    "$PY" -m scripts.stage2_architecture_matrix --shared "$OUT/shared.json" \
      --output-root "$OUT" --verify
  else
    "$PY" -m scripts.stage2_architecture_matrix --shared "$OUT/shared.json" \
      --output-root "$OUT"
  fi
}

run_matrix() {
  local mode=$1
  local id architecture radar lidar radar_ckpt lidar_ckpt width
  for letter in A B C D E; do
    case "$letter" in
      A) architecture=minkowski_unet ;;
      B) architecture=spconv_unet ;;
      C) architecture=trellis_transformer ;;
      D) architecture=voxel_mamba ;;
      E) architecture=tfdm_mamba ;;
    esac
    for number in 1 2 3 4; do
      id="$letter$number"
      case "$number" in
        1) radar=voxel; lidar=voxel ;;
        2) radar=pointnet2; lidar=voxel ;;
        3) radar=voxel; lidar=pointnet2 ;;
        4) radar=pointnet2; lidar=pointnet2 ;;
      esac
      radar_ckpt="$OUT/radar_${radar}/best.ckpt"
      [[ "$radar" != pointnet2 ]] || radar_ckpt="$OUT/radar_pointnet2/best_iou.ckpt"
      lidar_ckpt="$OUT/faulty_lidar_${lidar}/best.ckpt"
      width=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]]["width"] or "")' \
        "$OUT/capacity.json" "$architecture")
      width_args=()
      [[ -z "$width" ]] || width_args=(--backbone-width "$width")
      if [[ "$MODE" == all ]]; then
        "$PY" -m scripts.stage2_architecture_matrix --shared "$OUT/shared.json" \
          --output-root "$OUT" --verify
      fi
      common=(--vod-root "$VOD" --data-cache-root "$CACHE_OUT/fixed_frames"
        --support-cache-root "$CACHE_OUT/radar_support12vox_1p6m"
        --faulty-root "$CACHE_OUT/partial_loss_faults"
        --fault-region-root "$CACHE_OUT/fault_regions"
        --radar-cache-root "$CACHE_OUT/radar_filtered_cache"
        --radar-feature-root "$OUT/radar_features"
        --radar-checkpoint "$radar_ckpt"
        --lidar-checkpoint "$OUT/target_ae/last.ckpt"
        --faulty-lidar-checkpoint "$lidar_ckpt"
        --architecture "$architecture" --radar-encoder "$radar"
        "${width_args[@]}"
        --faulty-lidar-encoder "$lidar" --configuration-id "$id"
        --batch-size "$STAGE2_BATCH" --workers "$WORKERS"
        --bce-weight 0 --latent-scale 4 --lr 0.0002 --seed "$SEED"
        --validation-steps 64 --reconstruction-val-every 5)
      if [[ "$mode" == smoke ]]; then
        if [[ ! -s "$OUT/$id/smoke/last.ckpt" ]]; then
          "$PY" -u -m scripts.train_stage2_minkowski_completion \
            "${common[@]}" --output-root "$OUT/$id/smoke" \
            --epochs 1 --train-limit 8 --val-limit 4 --validation-steps 4 \
            --calibration-frames 2 --skip-final-evaluation \
            2>&1 | tee "$OUT/$id-smoke.log"
        fi
      else
        if [[ -s "$OUT/$id/selected_val_test.json" &&
              -s "$OUT/$id/last.ckpt" ]] &&
           "$PY" -c 'import torch,sys; s=torch.load(sys.argv[1],map_location="cpu",weights_only=False); e=s.get("early_stop",{}); assert s["epoch"]==100 or (e.get("stopped") and e.get("patience")==int(sys.argv[2]))' \
             "$OUT/$id/last.ckpt" "$EARLY_STOP_PATIENCE"; then
          echo "$id already completed training and final evaluation"
          continue
        fi
        resume=()
        [[ ! -s "$OUT/$id/last.ckpt" ]] || resume=(--resume "$OUT/$id/last.ckpt")
        "$PY" -u -m scripts.train_stage2_minkowski_completion \
          "${common[@]}" --output-root "$OUT/$id" --epochs 100 \
          --early-stop-patience "$EARLY_STOP_PATIENCE" \
          "${resume[@]}" 2>&1 | tee -a "$OUT/$id.log"
      fi
    done
  done
}

require_existing_cache
source_revision_args=()
[[ -z "${SOURCE_REV:-}" ]] || source_revision_args=(--source-revision "$SOURCE_REV")
"$PY" -m scripts.record_stage2_architecture_environment \
  --output "$OUT/environment.json" --repository "$REPO" --pointops "$UPSTREAM" \
  "${source_revision_args[@]}"
train_target
train_radar_pointnet2
train_radar_voxel
train_faulty_lidar voxelnet faulty_lidar_voxel
train_faulty_lidar pointnetpp faulty_lidar_pointnet2
for name in target_ae radar_pointnet2 radar_voxel faulty_lidar_voxel faulty_lidar_pointnet2; do
  "$PY" -c 'import torch,sys; p=sys.argv[1]; expected=int(sys.argv[2]); patience=int(sys.argv[3]); s=torch.load(p,map_location="cpu",weights_only=False); e=s.get("early_stop",{}); assert s["epoch"]==expected or (e.get("stopped") and e.get("patience")==patience), f"{p}: checkpoint stopped before epoch {expected} without meeting patience {patience}"' \
    "$OUT/$name/last.ckpt" "$SHARED_EPOCHS" "$EARLY_STOP_PATIENCE"
done
cache_point_features
if [[ "$MODE" == all ]]; then
  lock_shared
fi
"$PY" -m scripts.stage2_architecture_capacity --output "$OUT/capacity.json"
run_matrix smoke
if [[ "$MODE" == all ]]; then
  run_matrix train
else
  echo "Smoke-only run complete: five shared checkpoints and 20 Stage-II smoke checkpoints in $OUT"
fi
