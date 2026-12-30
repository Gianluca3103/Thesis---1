#!/usr/bin/env bash
# AEVA L4, matched five and twenty sweeps. No VoD dataset or detector jobs.
set -euo pipefail
SSD2=${SSD2:-/media/arrubuntu20/SSD_2}
mountpoint -q "$SSD2" || { echo "SSD2 is not mounted at $SSD2"; exit 1; }
SRC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
WORK=${AURA_STAGE:-"$SSD2/FZI_AURA_AEVA_Stage2"}
DATA=${AURA_DATA:-"$SSD2/FZI_AURA_15000keyframes_OS2_AEVA_radar"}
REV=e07530fd24d7d844a7da7d1377b7fbe2bdd7be22
MODEL="$SSD2/tools/r2-fov-model-$REV"
OUT="$WORK/fog-L4-R2-0p8"
DEP="$WORK/runtime/fog-l4-python"
ENC="$WORK/aeva20_5_5_100_x0_t999/models/autoencoders"
FOG=${AURA_FOG_WORK:-"$SSD2/FZI_AURA_AEVA_Fog"}
inputs=("$WORK/cache/manifest.json" "$ENC/clean_lidar/best.ckpt"
        "$ENC/radar_voxel/best.ckpt")
inputs+=("$DATA/dataset.json" "$DATA/available_data.json" "$FOG/cache/complete.json"
         "$FOG/cache/views.csv" "$FOG/cache/config.json")
for path in "${inputs[@]}"; do
    test -s "$path" || { echo "Missing input $path"; exit 1; }
done
mkdir -p "$OUT"
mkdir -p "$WORK/tmp" "$WORK/runtime/cuda" "$WORK/diagnostics" "$SSD2/tools" "$DEP"
exec 7>>"$OUT/.experiment.lock"
flock -n 7 || { echo "AEVA L4 0.8 m already active"; exit 1; }
exec 8>>"$FOG/build.lock"
flock -ns 8 || { echo "Fog cache is being written"; exit 1; }
exec 6>>"$SSD2/tools/r2-fov-model.lock"
flock 6
if [[ ! -s "$MODEL/.ready" ]]; then
    echo "Fetching the pinned R2 model source on SSD2"
    mkdir -p "$MODEL"
    curl -fsSL --retry 3 "https://codeload.github.com/Gianluca3103/Thesis---1/tar.gz/$REV" |
        tar -xz --strip-components=1 -C "$MODEL"
    test -s "$MODEL/HDD_Model/view_context_samples.py"
    printf '%s\n' "$REV" > "$MODEL/.ready"
fi
flock -u 6
export TMPDIR="$WORK/tmp" TMP="$WORK/tmp" TEMP="$WORK/tmp"
export BASE=/mnt/3D10B36523559581/Gianluca
if [[ -r "$SSD2/stage2-clean/env.sh" ]]; then export BASE="$SSD2"; fi
source "$BASE/stage2-clean/env.sh"
set -euo pipefail
ulimit -Sn 8192 2>/dev/null || true
cd "$MODEL"
export TMPDIR="$WORK/tmp" TMP="$WORK/tmp" TEMP="$WORK/tmp"
export PYTHONPATH="$MODEL:$SRC:$DEP:$WORK/runtime/fog-b-python:$WORK/runtime/fov-python:$SSD2/FZI_AURA_AEVA_Localization/python:$WORK/python:$WORK/python-deps${PYTHONPATH:+:$PYTHONPATH}"
export STAGE2_CODE="$MODEL" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export XDG_CACHE_HOME="$WORK/runtime" CUDA_CACHE_PATH="$WORK/runtime/cuda" TORCH_HOME="$WORK/runtime/torch"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="${AURA_GPU:-0}"
df -hP "$WORK"
if ! "$STAGE2_PY" -c 'import xgboost as x; assert x.__version__ == "3.1.3"' 2>/dev/null; then
    echo "Installing the XGBoost CPU wheel in $DEP"
    "$STAGE2_PY" -m pip install --no-cache-dir --disable-pip-version-check --only-binary=:all: \
        --upgrade --target "$DEP" --no-deps xgboost-cpu==3.1.3
fi
echo "[1/5] Paired AURA AEVA L4 | reusing the existing fog cache | 6 voxels within 0.8 m"
"$STAGE2_PY" -u -m aura_fog.l4_pairs --work "$WORK" --data "$DATA" --fog "$FOG/cache" \
    --out "$OUT" --workers "${GATE_WORKERS:-5}"
"$STAGE2_PY" -u -m aura_fog.l4_report "$OUT" "$FOG/cache"
exec 9>>"$WORK/.pipeline.lock"
if ! flock -n 9; then
    echo "Waiting for the current AURA GPU job to finish"
    flock 9
fi
"$STAGE2_PY" -u -c 'import torch, spconv.pytorch, MinkowskiEngine, xgboost; print("GPU",torch.cuda.get_device_name(0),"XGBoost",xgboost.__version__)'
echo "[2/5] L4 LiDAR and matched radar encoders"
"$STAGE2_PY" -u -m aura_fog.l4_encoders "$WORK" "$OUT" "${TRAIN_WORKERS:-2}"
for n in 5 20; do
    if [[ "$n" == 5 ]]; then step=3; else step=4; fi
    echo "[$step/5] AEVA L4 | $n sweeps | fresh R2 or resume own checkpoint | $(date -Is)"
    "$STAGE2_PY" -u -m aura_fog.l4_train "$OUT" "$FOG/cache" "$n" \
        "${TRAIN_WORKERS:-2}" "${SITE_BUDGET:-220000}"
done
echo "[5/5] Compare paired test views"
"$STAGE2_PY" -u -m aura_fog.l4_report "$OUT"
