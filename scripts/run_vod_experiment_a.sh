#!/usr/bin/env bash
# Experiment A on SSD1. Keep the two incompatible CUDA/Python environments isolated.
set -euo pipefail
SSD1=${SSD1:-/mnt/3D10B36523559581}
SSD2=${SSD2:-/media/arrubuntu20/SSD_2}
mountpoint -q "$SSD1" || { echo "SSD1 is not mounted at $SSD1"; exit 1; }
export BASE=${BASE:-"$SSD1/Gianluca"}
export ROOT=${ROOT:-"$BASE/VoD_Fog_Official_L4DR"}
export OUT=${OUT:-"$ROOT/experiment_A_r2_5f"}
export VOD=${VOD:-"$SSD1/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC"}
export DETECTOR=${DETECTOR:-"$BASE/Object_Detection/SVEFusion"}
export FROZEN="$ROOT/frozen"
SRC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
AURA=${AURA_STAGE:-"$SSD2/FZI_AURA_AEVA_Stage2"}
REV=e07530fd24d7d844a7da7d1377b7fbe2bdd7be22
MODEL="$ROOT/tools/model-$REV"
RUNTIME="$ROOT/runtime"
mkdir -p "$OUT" "$MODEL" "$RUNTIME" "$RUNTIME/cuda" "$RUNTIME/deps"
exec 9>>"$ROOT/experiment-A.lock"
flock -n 9 || { echo "Another VoD Experiment A is running"; exit 1; }
trap 'echo "Experiment A stopped at line $LINENO. Fix the reported error and rerun the same command." >&2' ERR
ulimit -Sn 8192 2>/dev/null || true
export TMPDIR=/dev/shm TEMP=/dev/shm TMP=/dev/shm
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export XDG_CACHE_HOME="$RUNTIME" CUDA_CACHE_PATH="$RUNTIME/cuda" TORCH_HOME="$RUNTIME/torch"
export NUMBA_CACHE_DIR="$RUNTIME/numba"
export PYTHONUNBUFFERED=1
D="$DETECTOR/upstream"
for file in "$BASE/stage2-clean/env.sh" "$DETECTOR/env/bin/python" "$VOD/lidar/ImageSets/val.txt" \
            "$D"/tools/cfgs/VoD_models/{SVEFusion,PP_lidar,L4DR}.yaml; do
    test -s "$file" || { echo "Missing required file $file"; exit 1; }
done
df -hP "$ROOT" /dev/shm
echo "[1/6] Staging frozen feature encoders and pinned R2 source on SSD1"
for rel in cache/manifest.json aeva20_5_5_100_x0_scene_encoder/best.ckpt \
    aeva20_5_5_100_x0_t999/models/autoencoders/{clean_lidar,faulty_lidar_voxel,radar_voxel}/best.ckpt; do
    if [[ ! -s "$FROZEN/$rel" ]]; then
        test -s "$AURA/$rel" || { echo "Missing frozen input $AURA/$rel"; exit 1; }
        mkdir -p "$FROZEN/$(dirname "$rel")"
        cp -- "$AURA/$rel" "$FROZEN/$rel.part"
        cmp "$AURA/$rel" "$FROZEN/$rel.part"
        mv -- "$FROZEN/$rel.part" "$FROZEN/$rel"
    fi
done
if [[ ! -s "$MODEL/.ready" ]]; then
    curl -fsSL --retry 4 "https://codeload.github.com/Gianluca3103/Thesis---1/tar.gz/$REV" |
        tar -xz --strip-components=1 -C "$MODEL"
    test -s "$MODEL/HDD_Model/view_context_samples.py"
    test -s "$MODEL/Object_Detection/SVEFusion/experiment.py"
    printf '%s\n' "$REV" > "$MODEL/.ready"
fi
stage() (
    source "$BASE/stage2-clean/env.sh"
    set -euo pipefail
    cd "$MODEL"
    export STAGE2_CODE="$MODEL"
    export PYTHONPATH="$MODEL:$SRC:$RUNTIME/deps:$AURA/runtime/fog-b-python:$AURA/runtime/fov-python:$SSD2/FZI_AURA_AEVA_Localization/python:$AURA/python:$AURA/python-deps${PYTHONPATH:+:$PYTHONPATH}"
    export TMPDIR=/dev/shm TMP=/dev/shm TEMP=/dev/shm PYTHONNOUSERSITE=1
    "$STAGE2_PY" -u "$@"
)
detect() (
    cd "$D/tools"
    export PYTHONPATH="$D:$D/tools:$MODEL/Object_Detection/SVEFusion:$SRC"
    "$DETECTOR/env/bin/python" -u -m vod_a.detectors "$@"
)
if ! stage -c 'import xgboost; assert xgboost.__version__=="3.1.3"' 2>/dev/null; then
    stage -m pip install --no-cache-dir --disable-pip-version-check --only-binary=:all: \
        --upgrade --target "$RUNTIME/deps" --no-deps xgboost-cpu==3.1.3
fi
stage -c 'import torch, spconv.pytorch, MinkowskiEngine, xgboost, vod_a.train; print("R2 CUDA",torch.cuda.get_device_name(0))'
echo "[2/6] Download or reuse L4DR archives and checkpoint. Verify every release file"
stage -m vod_a.release
if [[ -f "$AURA/.pipeline.lock" ]]; then
    exec 7<"$AURA/.pipeline.lock"
    flock -n 7 || { echo "Waiting for existing AURA GPU job"; flock 7; }
fi
echo "[3/6] Test all detector paths on training frames before training"
for name in L4DR PP_lidar SVEFusion; do detect smoke "$name"; done
echo "[4/6] Five-fold XGBoost, 1.6 m radar support and R2 from scratch"
stage -m vod_a.inputs
stage -m vod_a.train --work "$FROZEN" --cache "$OUT/prepared" --out "$OUT/r2" \
      --workers "${TRAIN_WORKERS:-2}" --sites "${SITE_BUDGET:-180000}"
echo "[5/6] Repair all official validation frames once per level"
stage -m vod_a.repair
echo "[6/6] Score released L4DR and train or resume two clean VoD detectors. Freeze for evaluation."
for name in L4DR PP_lidar SVEFusion; do detect score "$name"; done
detect report
echo "Experiment A finished $(date -Is)"
