#!/usr/bin/env bash
# Expand the existing AURA selection once. Build clean views and five fog levels.
set -euo pipefail
SSD=/media/arrubuntu20/SSD_2
mountpoint -q "$SSD" || { echo "SSD2 is not mounted"; exit 1; }
SRC=$(cd "$(dirname "$0")/.." && pwd -P)
NAME=FZI_AURA_15000keyframes_OS2_AEVA_radar
ROOT=$SSD
if [[ -f "$SSD/Gianluca/$NAME/dataset.json" ]]; then ROOT="$SSD/Gianluca"; fi
DATA="$ROOT/$NAME"
STAGE="$ROOT/FZI_AURA_AEVA_Stage2"
FOG="$ROOT/FZI_AURA_AEVA_Fog"
LOC="$ROOT/FZI_AURA_AEVA_Localization"
RUN="$ROOT/aura-25000"
REV=e07530fd24d7d844a7da7d1377b7fbe2bdd7be22
MODEL="$RUN/model-$REV"
mode=${1:-plan}
[[ $mode == plan || $mode == rebuild ]] || exit 2
for path in "$ROOT" "$DATA" "$STAGE" "$LOC" "$FOG" "$RUN"; do
    [[ $(realpath -m "$path") == "$path" ]] || { echo "Linked path $path"; exit 1; }
done
test -s "$DATA/dataset.json" && test -d "$DATA/scenes" && test -d "$STAGE" ||
    { echo "Cannot locate original data and Stage2 under $ROOT"; exit 1; }
mkdir -p "$RUN/tmp" "$FOG"
exec 9>>"$STAGE/.pipeline.lock"
exec 8>>"$FOG/build.lock"
flock -n 9 && flock -n 8 || { echo "AURA job already running"; exit 1; }
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export TMPDIR="$RUN/tmp" TEMP="$RUN/tmp" TMP="$RUN/tmp" CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_CACHE="$RUN/hf"
PY=/mnt/3D10B36523559581/Gianluca/stage2-clean/env/bin/python
for p in "$ROOT/stage2-clean/env/bin/python" "$SSD/stage2-clean/env/bin/python"; do
    if [[ -x "$p" ]]; then PY="$p"; break; fi
done
cd "$SRC"
DL=""
for p in "$ROOT/.fzi-aura-download/env/bin/python" "$SSD/.fzi-aura-download/env/bin/python" "$RUN/env/bin/python"; do
    if [[ -x "$p" ]] && "$p" -c 'import aura_fog.extend25' 2>/dev/null; then DL=$p; break; fi
done
if [[ -z "$DL" ]]; then
    "$PY" -m venv --copies "$RUN/env"
    DL="$RUN/env/bin/python"
    "$DL" -m pip install --no-cache-dir 'fzi-aura==1.0.1' huggingface_hub pandas pyarrow
fi
if [[ ! -s "$MODEL/.ready" ]]; then
    mkdir -p "$MODEL"
    curl -fsSL --retry 3 "https://codeload.github.com/Gianluca3103/Thesis---1/tar.gz/$REV" |
        tar -xz --strip-components=1 -C "$MODEL"
    echo "$REV" > "$MODEL/.ready"
fi
stage() {
    PYTHONPATH="$SRC:$MODEL:$STAGE/python:$STAGE/python-deps" "$PY" -u "$@"
}
stage -c 'from aura_fog import clean_base as c, build
from pyarrow import CompressedInputStream
if tuple(c.GRID.maximum_xyz)!=(32.,16.,2.) or c.SWEEPS!=20: raise ValueError("Wrong AURA grid or history")'
"$DL" -m aura_fog.extend25 "$DATA" --plan
df -h "$SSD"
if [[ ! -f "$RUN/cleaned-v1" ]]; then
    caches=()
    for path in "$STAGE/cache" "$STAGE/ssd_index" "$STAGE/aeva5_FOV_R2/cache" \
        "$STAGE/aeva5_FOV_R2/ssd_index" "$STAGE/r2-xgb-radius/gates" \
        "$STAGE/fog-B-fixed-1p6/prepared" "$STAGE/fog-L4-R2-0p8/frames" \
        "$STAGE/fog-L4-R2-0p8/radar5/prepared" "$STAGE/fog-L4-R2-0p8/radar20/prepared" \
        "$LOC/scene-split-2m/features" "$FOG/cache"; do
        [[ -d "$path" ]] || continue
        [[ $(realpath "$path") == "$path" ]] && ! mountpoint -q "$path" ||
            { echo "Refusing linked or mounted cache $path"; exit 1; }
        if find "$path" -type f \( -name '*.ckpt' -o -name '*.pth' \) -print -quit | grep -q .; then
            echo "Weights in $path, stopping"; exit 1
        fi
        caches+=("$path")
        du -sh "$path"
    done
    if [[ $mode == rebuild ]]; then
        for path in "${caches[@]}"; do
            echo "Deleting old AURA cache $path"
            rm -rf --one-file-system -- "$path"
        done
        touch "$RUN/cleaned-v1"
    fi
fi
if [[ $mode == plan ]]; then echo "Plan only. No caches removed."; exit 0; fi
df -h "$SSD"
"$DL" -m aura_fog.extend25 "$DATA"
stage -m aura_fog.clean_base --data "$DATA" --cache "$STAGE/cache" --min-free-gib 15
stage -m aura_fog.build --data "$DATA" --cache "$STAGE/cache" --out "$FOG/cache" \
    --workers "${WORKERS:-4}" --reserve-gib 12
cat "$FOG/cache/complete.json"
echo "AEVA L0-L4 cache complete at $FOG/cache"
