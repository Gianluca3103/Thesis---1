#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
THESIS="$(cd "$HERE/../.." && pwd)"
ROOT="${DETECTOR_ROOT:-$HERE}"
SVE="${SVE_ROOT:-$ROOT/upstream}"
ENV="${SVE_ENV:-$ROOT/env}"
UPSTREAM=258549625410c6358cbf3f134398d2928beb11ba
INTEGRATION=72a105693599c1b7492e5da643249eadc2471394
if [[ $(uname -s) != Linux ]]; then
  echo 'The pinned CUDA detector environment is built on Linux.' >&2
  exit 1
fi
nvidia-smi --query-gpu=index,name,memory.total,memory.free,compute_cap --format=csv
cap=$(nvidia-smi -i "${GPU:-0}" --query-gpu=compute_cap --format=csv,noheader,nounits)
case "$cap" in
  8.0|8.6|8.9) ;;
  *) echo "This CUDA 11.8 install is unavailable for compute capability $cap. Supply a separately verified environment." >&2; exit 1 ;;
esac
if [[ ! -e "$SVE/.git" ]]; then
  git clone https://github.com/Gianluca3103/SVEFusion.git "$SVE"
  git -C "$SVE" checkout --detach "$INTEGRATION"
fi
[[ "$(git -C "$SVE" rev-parse HEAD)" == "$INTEGRATION" ]] || {
  echo "Use a dedicated SVEFusion checkout at $INTEGRATION." >&2; exit 1;
}
git -C "$SVE" merge-base --is-ancestor "$UPSTREAM" HEAD
if ! git -C "$SVE" diff --quiet "$INTEGRATION" -- pcdet tools ':(exclude)pcdet/version.py' \
    ':(exclude,glob)**/__pycache__/*.pyc' \
    ':(exclude)pcdet/ops/iou3d_nms/iou3d_nms_cuda.cpython-38-x86_64-linux-gnu.so'; then
  echo 'The pinned SVEFusion sources have local changes. Use a clean checkout.' >&2; exit 1
fi
version=$(cat "$SVE/pcdet/version.py")
if [[ "$version" != "$(git -C "$SVE" show HEAD:pcdet/version.py)" &&
      "$version" != "__version__ = \"0.6.0+${INTEGRATION:0:7}\"" ]]; then
  echo 'SVEFusion pcdet/version.py does not match the pinned build.' >&2
  exit 1
fi
cd "$SVE"
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="${GPU:-0}" TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-$cap}" \
  SVE_BASE="$ROOT" bash "$THESIS/scripts/setup_svefusion_detector_env.sh" "$SVE" "$ENV"
