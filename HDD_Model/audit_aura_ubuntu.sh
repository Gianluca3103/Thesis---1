#!/usr/bin/env bash
# Read trained AURA models and existing data. Write diagnostics to a new directory.
set -euo pipefail
SSD2=${AURA_DRIVE:-/media/arrubuntu20/SSD_2}
mountpoint -q "$SSD2" || { echo "SSD2 is not mounted at $SSD2"; exit 1; }
WORK="$SSD2/FZI_AURA_AEVA_Stage2"
DATA="$SSD2/FZI_AURA_15000keyframes_OS2_AEVA_radar"
SRC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
test -s "$WORK/cache/manifest.json" || { echo "Missing cache manifest in $WORK"; exit 1; }
mkdir -p "$WORK/tmp" "$WORK/runtime/cuda" "$WORK/diagnostics"
export TMPDIR="$WORK/tmp" TMP="$WORK/tmp" TEMP="$WORK/tmp"
export BASE=/mnt/3D10B36523559581/Gianluca
if [[ -r "$SSD2/stage2-clean/env.sh" ]]; then export BASE="$SSD2"; fi
exec 9>>"$WORK/.pipeline.lock"
if ! flock -n 9; then
  echo "Waiting for the current AURA job to finish"
  flock 9
fi
source "$BASE/stage2-clean/env.sh"
cd "$SRC"
export TMPDIR="$WORK/tmp" TMP="$WORK/tmp" TEMP="$WORK/tmp"
export PYTHONPATH="$SRC${PYTHONPATH:+:$PYTHONPATH}" STAGE2_CODE="$SRC" PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$WORK/runtime" CUDA_CACHE_PATH="$WORK/runtime/cuda" TORCH_HOME="$WORK/runtime/torch"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="${AURA_GPU:-0}"
ulimit -Sn 8192 2>/dev/null || true
df -hP "$WORK"
if [[ "${1:-}" == --context-e ]]; then
  shift
  exec "$STAGE2_PY" -u -m HDD_Model.audit_context_e --work "$WORK" --data "$DATA" "$@"
fi
"$STAGE2_PY" -u -m HDD_Model.audit_aura --work "$WORK" --data "$DATA" "$@"
