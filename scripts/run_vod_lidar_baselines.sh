#!/usr/bin/env bash
# Runs inside the existing detector environment on the Ubuntu workstation.
# Usage: bash scripts/run_vod_lidar_baselines.sh ACTION TARGET
#   download   Check or fetch the two VoD releases under OUT/weights.
#   prepare    Download, check splits and local assets, stage SAFDNet. No training.
#   smoke      Check a backward pass and inference on clean training frames.
#   train      Smoke-test first, then train or resume each requested detector.
# Target defaults to both (pp and safd). Use all to include sve and rel.
#   pp    PointPillars, 80 epochs, PP_BATCH=8. Reuses compatible native runs.
#   safd  Single-frame SAFDNet adapted to VoD, 50 epochs, SAFD_BATCH=4.
#   sve   SVEFusion, 80 epochs, SVE_BATCH=8. Skipped if a clean run is verified.
#   rel   Independent thesis REL, 100 epochs, REL_BATCH=4, clean five-sweep fusion.
# The released MMDetection3D PointPillars and SVEFusion files are reference
# artifacts only. Neither initializes these runs. No L4DR detector is run.
# Reuse the same OUT and settings for resume. Each model gets metrics.json,
# latest.pth at epoch boundaries, and best_map.pth by clean validation 3D
# Moderate mAP_R40 every VALIDATE_EVERY epochs (default 5) and at completion.
# For a fixed schedule comparison, freeze the final epoch before evaluating
# paired foggy and reconstructed scans. Never select by reconstruction gains.
set -euo pipefail
action=${1:-prepare}
case "$action" in prepare|download|smoke|train) ;; *) echo "Use prepare, download, smoke or train"; exit 2 ;; esac
case "${2:-both}" in
  both) names=(PP_lidar SAFDNet) ;;
  all) names=(PP_lidar SAFDNet SVEFusion REL_independent) ;;
  pp) names=(PP_lidar) ;;
  safd) names=(SAFDNet) ;;
  sve) names=(SVEFusion) ;;
  rel) names=(REL_independent) ;;
  *) echo "Use both, all, pp, safd, sve or rel"; exit 2 ;;
esac
SSD1=${SSD1:-/mnt/3D10B36523559581}
mountpoint -q "$SSD1" || { echo "SSD1 is not mounted"; exit 1; }
BASE=${BASE:-"$SSD1/Gianluca"}
export ROOT=${ROOT:-"$BASE/VoD_Fog_Official_L4DR"}
export OUT=${OUT:-"$ROOT/clean_lidar_baselines_v1"}
export VOD=${VOD:-"$SSD1/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC"}
export DETECTOR=${DETECTOR:-"$BASE/Object_Detection/SVEFusion"}
export SVE_CKPT=${SVE_CKPT:-"$HOME/SVEFusion-training-fp32-b8w4.iyPDXP/outputs/clean/epoch_080.pth"}
SRC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
ORIGINAL="$ROOT/tools/model-e07530fd24d7d844a7da7d1377b7fbe2bdd7be22/Object_Detection/SVEFusion"
D="$DETECTOR/upstream"
PY="$DETECTOR/env/bin/python"
[[ -x "$PY" ]] || { echo "Missing detector Python $PY"; exit 1; }
[[ "$(realpath -m "$OUT")" == "$(realpath "$SSD1")/"* ]] || { echo "OUT must be on SSD1"; exit 1; }
mkdir -p "$OUT"/{weights,runtime/{cuda,torch,numba}}
exec 8>>"$OUT/job.lock"
flock -n 8 || { echo "A detector job is already active"; exit 1; }
trap 'echo "Detector job stopped at line $LINENO. Inspect the error above." >&2' ERR
export TMPDIR=/dev/shm TEMP=/dev/shm TMP=/dev/shm
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export XDG_CACHE_HOME="$OUT/runtime" TORCH_HOME="$OUT/runtime/torch"
export CUDA_CACHE_PATH="$OUT/runtime/cuda" NUMBA_CACHE_DIR="$OUT/runtime/numba"
export DETECTOR_WORKERS=${DETECTOR_WORKERS:-4}
export PYTHONPATH="$D:$D/tools:$ORIGINAL:$SRC"
cd "$SRC"
echo "VoD clean detectors | $action | ${names[*]} | $(date -Is)"
df -hP "$OUT" /dev/shm
space=$(df -Pk "$OUT" | awk 'END {print $4}')
need=1048576
if [[ "$action" == train ]]; then need=5242880; fi
(( space >= need )) || { echo "Insufficient SSD1 space, need $need KiB"; exit 1; }
"$PY" --version
if [[ "$action" == prepare || "$action" == download ]]; then
  "$PY" -u -m vod_wide.detector_download "$OUT/weights"
  if [[ "$action" == download ]]; then exit; fi
fi
for f in "$ORIGINAL"/{experiment,common,detector,metrics}.py "$D"/tools/cfgs/VoD_models/{PP_lidar,SVEFusion}.yaml \
         "$D/tools/cfgs/dataset_configs/LiDAR_VoD.yaml" "$VOD/lidar/ImageSets/"{train,val}.txt; do
  [[ -s "$f" ]] || { echo "Missing $f"; exit 1; }
done
if [[ " ${names[*]} " == *" REL_independent "* ]]; then
  # Only the existing anchor specification is read. No L4DR weights or model.
  [[ -s "$D/tools/cfgs/VoD_models/L4DR.yaml" ]] || { echo "Missing local anchor configuration"; exit 1; }
fi
if [[ " ${names[*]} " == *" REL_independent "* || " ${names[*]} " == *" SVEFusion "* ]]; then
  [[ -s "$D/tools/cfgs/dataset_configs/Vod_fusion.yaml" ]] || { echo "Missing fusion dataset config"; exit 1; }
fi
cd "$D/tools"
"$PY" -u -m vod_wide.clean_lidar inventory both
if [[ " ${names[*]} " == *" SAFDNet "* ]]; then
  rev=$("$PY" -c 'from vod_wide.safd_adapter import REV; print(REV)')
  bundle="$OUT/runtime/HEDNet-$rev.tar.gz"
  if [[ ! -s "$bundle" && ! -d "$OUT/safd_runtime" ]]; then
    curl -fsSL --retry 3 "https://codeload.github.com/zhanggang001/HEDNet/tar.gz/$rev" -o "$bundle.part"
    mv "$bundle.part" "$bundle"
  fi
  "$PY" -u -m vod_wide.safd_adapter "$D" "$bundle" "$OUT/safd_runtime"
fi
if [[ "$action" == prepare ]]; then
  echo "Files prepared. No GPU training or updates requested."
  exit
fi
exec 9>>"$ROOT/experiment-A.lock"
flock -n 9 || { echo "Waiting for VoD GPU lock"; flock 9; }
for lock in snapshots/evaluation.lock detection/run.lock; do
  path="$ROOT/experiment_A_l4dr_L4_future16_v1/$lock"
  if [[ -d "$(dirname "$path")" ]]; then
    if [[ "$lock" == snapshots/* ]]; then exec 7>>"$path"; flock 7
    else exec 6>>"$path"; flock 6; fi
  fi
done
nvidia-smi --query-gpu=name,memory.free --format=csv
invoke() {
  local modules=$PYTHONPATH
  if [[ "$2" == SAFDNet ]]; then modules="$OUT/safd_runtime:$modules"; fi
  PYTHONPATH="$modules" "$PY" -u -m vod_wide.clean_lidar "$1" "$2"
}
for model in "${names[@]}"; do invoke smoke "$model"; done
if [[ "$action" == train ]]; then
  for model in "${names[@]}"; do invoke train "$model"; done
fi
echo "Finished $action at $(date -Is)"
