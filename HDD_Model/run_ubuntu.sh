#!/usr/bin/env bash
set -euo pipefail

if (( $# < 3 )); then
  printf 'Usage: %s <cache|encoders|spconv|run> <AURA dataset directory> <HDD work directory> [options]\n' "$0" >&2
  exit 2
fi
MODE=$1
DATA=$(realpath -e -- "$2")
WORK=$(realpath -m -- "$3")
shift 3
case "$MODE" in cache|encoders|spconv|run) ;; *) echo "Unknown mode: $MODE" >&2; exit 2 ;; esac
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
BASE=${BASE:-/mnt/3D10B36523559581/Gianluca}
CODE=${STAGE2_CODE:-$HERE/stage2_source}
if [[ ! -d "$CODE" && -d "$HERE/../tmp/hercules-compact-src" ]]; then
  CODE="$HERE/../tmp/hercules-compact-src"
fi
test -r "$CODE/scripts/train_stage2_minkowski_completion.py" || {
  echo "Stage II source missing at $CODE. Extract the complete HDD_Model bundle." >&2
  exit 1
}
test -s "$DATA/dataset.json" && test -s "$DATA/available_data.json" || {
  echo "FZI-AURA download is incomplete at $DATA" >&2
  exit 1
}
mkdir -p "$WORK/tmp"
exec 9>"$WORK/.pipeline.lock"
flock -n 9 || { echo "Another HDD_Model job uses $WORK" >&2; exit 1; }
df -hP "$DATA" "$WORK"

source "$BASE/stage2-clean/env.sh"
CODE=$(realpath -e -- "$CODE")
cd "$CODE"
export PYTHONPATH="$CODE:$HERE/..:$WORK/python:$WORK/python-deps${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="$WORK/tmp" TMP="$WORK/tmp" TEMP="$WORK/tmp" PIP_NO_CACHE_DIR=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
SPCONV_WARNINGS='ignore:`torch.cuda.amp.custom_fwd:FutureWarning:spconv.pytorch.functional,ignore:`torch.cuda.amp.custom_bwd:FutureWarning:spconv.pytorch.functional'
export PYTHONWARNINGS="${PYTHONWARNINGS:+$PYTHONWARNINGS,}$SPCONV_WARNINGS"

if [[ "$MODE" == cache || "$MODE" == run ]]; then
  if ! "$STAGE2_PY" -c 'import fzi_aura, pandas, pyarrow, PIL' 2>/dev/null; then
    "$STAGE2_PY" -m pip install --no-deps --target "$WORK/python" 'fzi-aura==1.0.1'
    if ! "$STAGE2_PY" -c 'import fzi_aura, pandas, pyarrow, PIL' 2>/dev/null; then
      "$STAGE2_PY" -c 'import numpy; print("numpy==" + numpy.__version__)' > "$WORK/numpy-constraint.txt"
      # The Stage II environment uses NumPy 1.26. PyArrow 27 requires NumPy 2.
      "$STAGE2_PY" -m pip install --upgrade --target "$WORK/python-deps" \
        --constraint "$WORK/numpy-constraint.txt" 'fzi-aura==1.0.1' 'pyarrow<27'
      "$STAGE2_PY" -c 'import fzi_aura, pandas, pyarrow, PIL'
    fi
  fi
  cache_options=()
  if [[ "$MODE" == cache ]]; then cache_options=("$@"); fi
  "$STAGE2_PY" -u -m HDD_Model.build_cache --data "$DATA" --cache "$WORK/cache" "${cache_options[@]}" \
    2>&1 | tee -a "$WORK/cache.log"
fi

if [[ "$MODE" != cache ]]; then
  phase=$MODE
  if [[ "$MODE" == run ]]; then phase=all; fi
  worker_tmp=$(mktemp -d /dev/shm/aura-hdd.XXXXXXXX)
  trap 'rmdir -- "$worker_tmp" 2>/dev/null || true' EXIT
  export TMPDIR="$worker_tmp" TMP="$worker_tmp" TEMP="$worker_tmp"
  "$STAGE2_PY" -u -m HDD_Model.train "$phase" --cache "$WORK/cache" --output "$WORK/models" "$@" \
    2>&1 | tee -a "$WORK/train.log"
fi
