#!/usr/bin/env bash
# Evaluate the original synthetic partial-loss views on SSD2.
set -euo pipefail
SSD2=${SSD2:-/media/arrubuntu20/SSD_2}
mountpoint -q "$SSD2" || { echo "SSD2 is not mounted at $SSD2"; exit 1; }
SRC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
WORK=${AURA_STAGE:-"$SSD2/FZI_AURA_AEVA_Stage2"}
DATA=${AURA_DATA:-"$SSD2/FZI_AURA_15000keyframes_OS2_AEVA_radar"}
REV=e07530fd24d7d844a7da7d1377b7fbe2bdd7be22
MODEL="$SSD2/tools/r2-fov-model-$REV"
R2="$WORK/aeva20_5_5_100_x0_Context_R2/models/spconv"
DEP="$WORK/runtime/fov-python"
for path in "$WORK/cache/manifest.json" "$DATA/dataset.json" "$DATA/available_data.json" \
            "$R2/threshold_results.json"; do
    test -s "$path" || { echo "Missing input $path"; exit 1; }
done
if [[ ! -s "$R2/best_in_gate_iou.ckpt" && ! -s "$WORK/../Gianluca/Context_R2.ckpt" ]]; then
    echo "Missing R2 best checkpoint in $R2 or $WORK/../Gianluca"
    exit 1
fi
mkdir -p "$WORK/tmp" "$WORK/runtime/cuda" "$WORK/diagnostics" "$SSD2/tools" "$DEP"
exec 9>>"$WORK/.pipeline.lock"
flock -n 9 || { echo "Another AURA GPU job is active"; exit 1; }
if [[ ! -s "$MODEL/.ready" ]]; then
    echo "Fetching the pinned R2 model source on SSD2"
    mkdir -p "$MODEL"
    curl -fsSL --retry 3 "https://codeload.github.com/Gianluca3103/Thesis---1/tar.gz/$REV" |
        tar -xz --strip-components=1 -C "$MODEL"
    test -s "$MODEL/HDD_Model/view_context_samples.py"
    printf '%s\n' "$REV" > "$MODEL/.ready"
fi
export TMPDIR="$WORK/tmp" TMP="$WORK/tmp" TEMP="$WORK/tmp"
export BASE=/mnt/3D10B36523559581/Gianluca
if [[ -r "$SSD2/stage2-clean/env.sh" ]]; then export BASE="$SSD2"; fi
source "$BASE/stage2-clean/env.sh"
cd "$MODEL"
export TMPDIR="$WORK/tmp" TMP="$WORK/tmp" TEMP="$WORK/tmp"
export PYTHONPATH="$MODEL:$SRC:$DEP:$SSD2/FZI_AURA_AEVA_Localization/python:$WORK/python:$WORK/python-deps${PYTHONPATH:+:$PYTHONPATH}"
export STAGE2_CODE="$MODEL" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export XDG_CACHE_HOME="$WORK/runtime" CUDA_CACHE_PATH="$WORK/runtime/cuda" TORCH_HOME="$WORK/runtime/torch"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="${AURA_GPU:-0}"
df -hP "$WORK"
if ! "$STAGE2_PY" -c 'import xgboost as x; assert x.__version__ == "3.1.3"' 2>/dev/null; then
    echo "Installing the XGBoost CPU wheel in $DEP"
    "$STAGE2_PY" -m pip install --no-cache-dir --disable-pip-version-check --only-binary=:all: \
        --upgrade --target "$DEP" --no-deps xgboost-cpu==3.1.3
fi
"$STAGE2_PY" -u -m aura_fog.r2_fov --data "$DATA" --work "$WORK" "$@" \
    2>&1 | tee -a "$WORK/diagnostics/r2-fov.log"
