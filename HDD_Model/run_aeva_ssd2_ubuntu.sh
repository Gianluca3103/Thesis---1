#!/usr/bin/env bash
set -euo pipefail

SSD2=${AURA_DRIVE:-/media/arrubuntu20/SSD_2}
mountpoint -q "$SSD2" || { echo "SSD2 is not mounted at $SSD2" >&2; exit 1; }
WORK="$SSD2/FZI_AURA_AEVA_Stage2"
DATA="$SSD2/FZI_AURA_15000keyframes_OS2_AEVA_radar"
CODE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
export BASE=${BASE:-/mnt/3D10B36523559581/Gianluca}
if [[ -r "$SSD2/stage2-clean/env.sh" ]]; then
  export BASE="$SSD2"
fi
mkdir -p "$WORK/tmp" "$WORK/runtime/cuda"
export PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME="$WORK/runtime"
export TMPDIR="$WORK/tmp" TMP="$WORK/tmp" TEMP="$WORK/tmp"
if [[ $(ulimit -Sn) != unlimited ]] && (( $(ulimit -Sn) < 8192 )); then
  ulimit -Sn 8192 2>/dev/null || true
fi
exec 8>"$WORK/.ssd-training.lock"
flock -n 8 || { echo "An AURA training job already uses $WORK" >&2; exit 1; }
if [[ ! -s "$WORK/cache/manifest.json" ]]; then
  echo "Completing the Aeva 20-sweep cache from existing scene records"
  STAGE2_CODE="$CODE" flock --shared "$DATA/.download.lock" \
    bash "$CODE/HDD_Model/run_ubuntu.sh" cache "$DATA" "$WORK" --lidar-family aeva --min-free-gib 5
fi
exec 9>"$WORK/.pipeline.lock"
flock -n 9 || { echo "Another cache or training job is using $WORK" >&2; exit 1; }
source "$BASE/stage2-clean/env.sh"
cd "$CODE"
export STAGE2_CODE="$CODE" PYTHONPATH="$CODE${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export XDG_CACHE_HOME="$WORK/runtime" TORCH_HOME="$WORK/runtime/torch"
export CUDA_CACHE_PATH="$WORK/runtime/cuda" NUMBA_CACHE_DIR="$WORK/runtime/numba"
export TMPDIR="$WORK/tmp" TMP="$WORK/tmp" TEMP="$WORK/tmp"
export CUDA_VISIBLE_DEVICES="${AURA_GPU:-0}"
export PYTHONWARNINGS='ignore:`torch.cuda.amp.custom_fwd:FutureWarning:spconv.pytorch.functional,ignore:`torch.cuda.amp.custom_bwd:FutureWarning:spconv.pytorch.functional'
df -hP "$WORK"
GPU_NAME=$("$STAGE2_PY" -c '
import torch, MinkowskiEngine, spconv.pytorch
from HDD_Model import encoders
from scripts.train_stage2_minkowski_completion import _epoch, _evaluate
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable in the Stage II environment")
print(torch.cuda.get_device_name(0))' | tail -n 1)
[[ "$GPU_NAME" == *4090* ]] || { echo "Expected RTX 4090, got $GPU_NAME. Set AURA_GPU to the 4090 device index." >&2; exit 1; }
echo "SSD2 training on $GPU_NAME | $WORK | Python $STAGE2_PY"
"$STAGE2_PY" -u -m HDD_Model.ssd_pipeline --work "$WORK" --gpu-name "$GPU_NAME" \
  --spconv-epochs "${AURA_SPCONV_EPOCHS:-100}"
