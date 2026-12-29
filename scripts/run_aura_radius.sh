#!/usr/bin/env bash
# Paired FOV training on SSD2. Use only-1.6 to leave the wider gate paused.
set -euo pipefail
MODE=${1:-both}
[[ "$MODE" == both || "$MODE" == only-1.6 ]] || { echo "Expected both or only-1.6"; exit 1; }
SSD2=${SSD2:-/media/arrubuntu20/SSD_2}
mountpoint -q "$SSD2" || { echo "SSD2 is not mounted at $SSD2"; exit 1; }
SRC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
WORK=${AURA_STAGE:-"$SSD2/FZI_AURA_AEVA_Stage2"}
DATA=${AURA_DATA:-"$SSD2/FZI_AURA_15000keyframes_OS2_AEVA_radar"}
REV=e07530fd24d7d844a7da7d1377b7fbe2bdd7be22
MODEL="$SSD2/tools/r2-fov-model-$REV"
OUT="$WORK/r2-xgb-radius"
DEP="$WORK/runtime/fov-python"
ENC="$WORK/aeva20_5_5_100_x0_t999/models/autoencoders"
LOC="$WORK/diagnostics/r2-fov-b8b872cbadae"
inputs=("$WORK/cache/manifest.json" "$ENC/clean_lidar/best.ckpt" "$ENC/faulty_lidar_voxel/best.ckpt"
        "$ENC/radar_voxel/best.ckpt" "$WORK/aeva20_5_5_100_x0_scene_encoder/best.ckpt")
if [[ "$MODE" == only-1.6 ]]; then
    inputs+=("$OUT/initial.ckpt" "$OUT/radius-1.6/last.ckpt" "$OUT/radius-1.6/history.json"
             "$OUT/gates/ready.json" "$OUT/gates/plan.json")
    for split in train val test; do inputs+=("$OUT/gates/$split.npy"); done
else
    inputs+=("$DATA/dataset.json" "$DATA/available_data.json" "$LOC/validation.json"
             "$LOC/fov_xgb.ubj" "$LOC/test-602d52728bed/settings.json")
fi
for path in "${inputs[@]}"; do
    test -s "$path" || { echo "Missing input $path"; exit 1; }
done
mkdir -p "$OUT"
mkdir -p "$WORK/tmp" "$WORK/runtime/cuda" "$WORK/diagnostics" "$SSD2/tools" "$DEP"
exec 9>>"$WORK/.pipeline.lock"
if [[ "$MODE" == only-1.6 ]]; then
    exec 8>>"$OUT/.resume-1.6.lock"
    flock -n 8 || { echo "1.6 m resume already active"; exit 1; }
    test -s "$MODEL/.ready" || { echo "Missing original R2 source $MODEL"; exit 1; }
    cmp -s "$OUT/gates/ready.json" "$OUT/gates/plan.json" || { echo "Incomplete gate cache"; exit 1; }
else
    flock -n 9 || { echo "Another AURA GPU job is active"; exit 1; }
fi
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
set -euo pipefail
ulimit -Sn 8192 2>/dev/null || true
cd "$MODEL"
export TMPDIR="$WORK/tmp" TMP="$WORK/tmp" TEMP="$WORK/tmp"
export PYTHONPATH="$MODEL:$SRC:$DEP:$SSD2/FZI_AURA_AEVA_Localization/python:$WORK/python:$WORK/python-deps${PYTHONPATH:+:$PYTHONPATH}"
export STAGE2_CODE="$MODEL" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export XDG_CACHE_HOME="$WORK/runtime" CUDA_CACHE_PATH="$WORK/runtime/cuda" TORCH_HOME="$WORK/runtime/torch"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="${AURA_GPU:-0}"
df -hP "$WORK"
if [[ "$MODE" == only-1.6 ]]; then
    echo "Resuming 1.6 m only with the saved XGBoost masks on SSD2"
    if ! flock -n 9; then
        "$STAGE2_PY" -u -m aura_fog.resume_radius --work "$WORK" --handoff
        flock -w 120 9 || { echo "GPU lock still busy. Rerun after release."; exit 1; }
    fi
    "$STAGE2_PY" -u -m aura_fog.resume_radius --work "$WORK" \
        --workers "${TRAIN_WORKERS:-2}" --sites "${SITE_BUDGET:-220000}"
    exit 0
fi
if ! "$STAGE2_PY" -c 'import xgboost as x; assert x.__version__ == "3.1.3"' 2>/dev/null; then
    echo "Installing the XGBoost CPU wheel in $DEP"
    "$STAGE2_PY" -m pip install --no-cache-dir --disable-pip-version-check --only-binary=:all: \
        --upgrade --target "$DEP" --no-deps xgboost-cpu==3.1.3
fi
"$STAGE2_PY" -u -c 'import torch, spconv.pytorch, MinkowskiEngine, xgboost; print("GPU",torch.cuda.get_device_name(0),"XGBoost",xgboost.__version__)'
"$STAGE2_PY" -u -m aura_fog.radius_data --work "$WORK" --data "$DATA" \
    --out "$OUT/gates" --workers "${GATE_WORKERS:-6}"
"$STAGE2_PY" -u -m aura_fog.run_radius --work "$WORK" --cache "$OUT/gates" \
    --out "$OUT" --workers "${TRAIN_WORKERS:-2}" --sites "${SITE_BUDGET:-220000}"
