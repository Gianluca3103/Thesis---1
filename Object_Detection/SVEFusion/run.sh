#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
THESIS="$(cd "$HERE/../.." && pwd)"
ROOT="${DETECTOR_ROOT:-$HERE}"
RESULTS="${DETECTOR_OUTPUT:-$ROOT}"
SVE="${SVE_ROOT:-$ROOT/upstream}"
SVE_PY="${SVE_PY:-${SVE_ENV:-$ROOT/env}/bin/python}"
DEVICE="${GPU:-0}"
export CUDA_VISIBLE_DEVICES="$DEVICE"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS=1

run_detector() (
  # OpenPCDet reads the checkout revision from its current working directory.
  cd "$SVE"
  export PYTHONPATH="$SVE:$SVE/tools" PYTHONNOUSERSITE=1
  export PYTHONPYCACHEPREFIX="$ROOT/__pycache__"
  local vod_warnings='ignore::DeprecationWarning:pcdet.datasets.vod_evaluation.rotate_iou_cpu'
  vod_warnings+=',ignore::DeprecationWarning:pcdet.datasets.vod_evaluation.kitti_official_evaluate'
  export PYTHONWARNINGS="${PYTHONWARNINGS:-$vod_warnings}"
  "$SVE_PY" -u "$@"
)

prepare_infos() {
  run_detector "$HERE/detector.py" --sve "$SVE" --data "$ROOT/data" "$@"
}

phase="${1:-help}"
if (( $# )); then shift; fi
case "$phase" in
  export|prepare)
    : "${BASE:?Set BASE to the Ubuntu thesis data folder}"
    : "${VOD:?Set VOD to the official View-of-Delft public dataset folder}"
    CACHE="${CACHE:-$BASE/Cache}"
    if [[ "$phase" == export ]]; then
      source "$BASE/stage2-clean/env.sh"
      : "${RADAR_CHECKPOINT:?Set RADAR_CHECKPOINT to the validation-selected reconstruction checkpoint}"
      : "${GROUND_CHECKPOINT:?Set GROUND_CHECKPOINT to the validation-selected LiDAR ground checkpoint}"
      : "${GROUND_SRC:?Set GROUND_SRC to the pinned LiDAR reconstruction source checkout}"
      AUTOENCODERS="${AUTOENCODERS:-$BASE/sensor_fusion_outputs/stage2_fine_grid_256/autoencoders}"
      GROUND_CACHE="${GROUND_CACHE:-$CACHE/lidar_ground_completion_estimated_centroids}"
      for split in train val test; do
        PYTHONPATH="$GROUND_SRC" "$STAGE2_PY" -u "$GROUND_SRC/scripts/export_lidar_ground_additions.py" \
          --split "$split" --cache "$GROUND_CACHE" --stage2-cache "$CACHE" \
          --checkpoint "$GROUND_CHECKPOINT" --inference-cache "$ROOT/reconstruction/ground_inputs" \
          --output "$ROOT/reconstruction/ground/$split" "${@}"
      done
      PYTHONPATH="$THESIS${PYTHONPATH:+:$PYTHONPATH}" "$STAGE2_PY" -u "$HERE/export_radar.py" \
        --vod-root "$VOD" --cache "$CACHE" --checkpoint "$RADAR_CHECKPOINT" \
        --autoencoders "$AUTOENCODERS" --output "$ROOT/reconstruction/radar"
    else
      (
        source "$BASE/stage2-clean/env.sh"
        PYTHONPATH="$THESIS${PYTHONPATH:+:$PYTHONPATH}" "$STAGE2_PY" -u "$HERE/prepare.py" \
          --vod-root "$VOD" --cache "$CACHE" --data "$ROOT/data" \
          --ground-additions "${GROUND_ADDITIONS:-$ROOT/reconstruction/ground}" \
          --radar-additions "${RADAR_ADDITIONS:-$ROOT/reconstruction/radar}"
      )
      prepare_infos "$@"
    fi
    ;;
  smoke|train|matrix)
    if [[ "$phase" == smoke ]]; then
      run_detector "$THESIS/scripts/check_svefusion_detector_env.py" --sve-root "$SVE"
    fi
    run_detector "$HERE/experiment.py" "$phase" --data "$ROOT/data" --output "$RESULTS" "$@"
    ;;
  benchmark|report|visualize)
    run_detector "$HERE/$phase.py" --data "$ROOT/data" --output "$RESULTS" "$@"
    ;;
  infos)
    prepare_infos "$@"
    ;;
  verify)
    "$SVE_PY" -u "$HERE/verify.py" --data "$ROOT/data" "$@"
    ;;
  *) echo "Usage: bash $0 {export|prepare|infos|verify|smoke|train|benchmark|matrix|report|visualize}" >&2; exit 2 ;;
esac
