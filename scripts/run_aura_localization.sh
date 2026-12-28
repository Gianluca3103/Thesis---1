#!/usr/bin/env bash
# CPU-only AURA AEVA fault localization. All products stay separate from Stage II.
set -euo pipefail
SSD2=${SSD2:-/media/arrubuntu20/SSD_2}
mountpoint -q "$SSD2" || { echo "SSD2 is not mounted at $SSD2"; exit 1; }
SRC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
STAGE=${AURA_STAGE:-"$SSD2/FZI_AURA_AEVA_Stage2"}
FOG=${AURA_FOG_WORK:-"$SSD2/FZI_AURA_AEVA_Fog"}
OUT=${LOCALIZATION_OUT:-"$SSD2/FZI_AURA_AEVA_Localization"}
PY=${STAGE2_PY:-"$SSD2/stage2-clean/env/bin/python"}
if [[ ! -x "$PY" ]]; then PY=/mnt/3D10B36523559581/Gianluca/stage2-clean/env/bin/python; fi
[[ -x "$PY" ]] || { echo "Set STAGE2_PY to the Stage II Python"; exit 1; }
cd "$SRC"
mkdir -p "$OUT/tmp"
export TMPDIR="$OUT/tmp" TEMP="$OUT/tmp" TMP="$OUT/tmp" XDG_CACHE_HOME="$OUT/tmp"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$SRC:$OUT/python:$STAGE/python:$STAGE/python-deps"
export WORKERS=${WORKERS:-2} RESERVE_GIB=${RESERVE_GIB:-20}

run_localization() {
    df -h "$OUT"
    "$PY" -c 'from aura_fog.localization import Grid; print("AEVA localization | CPU only")'
    if ! "$PY" -c 'import xgboost as x; assert x.__version__ == "3.1.3"' 2>/dev/null; then
        echo "Installing just the XGBoost CPU wheel under $OUT/python"
        "$PY" -m pip install --no-cache-dir --disable-pip-version-check --only-binary=:all: \
            --upgrade --target "$OUT/python" --no-deps xgboost-cpu==3.1.3
    fi
    "$PY" -c 'import xgboost as x; print("XGBoost", x.__version__)'
    mkdir -p "$FOG"
    exec 8>>"$FOG/build.lock"
    echo "Waiting for any current AEVA fog build to finish"
    flock -s 8
    if [[ ! -s "$FOG/cache/complete.json" ]]; then
        exec 8>&-
        echo "Completing the AEVA fog cache first"
        # The builder takes its own lock on descriptor 9. Keep our lock in this shell.
        SSD2="$SSD2" AURA_FOG_WORK="$FOG" AURA_STAGE="$STAGE" STAGE2_PY="$PY" \
            bash "$SRC/scripts/run_aura_fog_cache.sh" run
        exec 8>>"$FOG/build.lock"
        flock -s 8
    fi
    local options=()
    if [[ "${XGBOOST_ALL:-0}" == 1 ]]; then
        options+=(--xgboost-all)
        TILE_METRES=2
    fi
    for metres in ${TILE_METRES:-2}; do
        "$PY" -u -m aura_fog.evaluate_localization --cache "$FOG/cache" --out "$OUT" \
            --metres "$metres" --workers "$WORKERS" --reserve-gib "$RESERVE_GIB" "${options[@]}"
    done
}

case "${1:-run}" in
    start)
        priority=(nice -n 15)
        if command -v ionice >/dev/null; then priority+=(ionice -t -c 3); fi
        printf '\nAEVA localization | %s\n' "$(date -Is)" >>"$OUT/run.log"
        nohup "${priority[@]}" bash "$SRC/scripts/run_aura_localization.sh" run \
            >>"$OUT/run.log" 2>&1 </dev/null &
        pid=$!
        printf 'Job PID %s\nLog %s/run.log\nCtrl+C detaches the log viewer.\n' "$pid" "$OUT"
        tail --pid="$pid" -n 8 -f "$OUT/run.log"
        wait "$pid" ;;
    run)
        exec 9>>"$OUT/run.lock"
        flock -n 9 || { echo "AEVA localization already running. Check $OUT/run.log"; exit 1; }
        run_localization ;;
    *) echo "Use start for a background job or run for foreground"; exit 2 ;;
esac
