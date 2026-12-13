#!/usr/bin/env bash
# Run a separate direct ground experiment on the existing Stage II cache.
set -euo pipefail
BASE="${BASE:-/mnt/3D10B36523559581/Gianluca}"
CACHE="${CACHE:-$BASE/Cache}"
CODE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
OUTPUT="$BASE/sensor_fusion_outputs/stage2_ground_plane_direct_3level"
source "$BASE/stage2-clean/env.sh"
cd "$CODE"
export PYTHONPATH="$CODE${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$OUTPUT"
paths=(--cache "$CACHE" --output "$OUTPUT")
show_plane() {
  "$STAGE2_PY" -u -m scripts.view_ground_plane "${paths[@]}" --objective "$1" --examples "${EXAMPLES:-20}"
  if [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]] && command -v xdg-open >/dev/null; then
    xdg-open "$OUTPUT/plane_$1.html" >/dev/null 2>&1 &
  fi
}
train_plane() {
  "$STAGE2_PY" -u -m scripts.train_ground_plane "${paths[@]}" --epochs "${EPOCHS:-75}" \
    --batch-size "${BATCH_SIZE:-2}" --workers "${WORKERS:-4}" "$@" 2>&1 | tee -a "$OUTPUT/train.log"
}
case "${1:-run}" in
  run) show_plane preview; train_plane; show_plane ground ;;
  train) train_plane ;;
  smoke) train_plane --smoke ;;
  preview|ground|full_scene) show_plane "$1" ;;
  *) echo "Usage: $0 [run|preview|train|smoke|ground|full_scene]" >&2; exit 2 ;;
esac
