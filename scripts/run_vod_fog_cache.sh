#!/usr/bin/env bash
# Bash on Ubuntu. All generated files go to SSD2 unless overridden.
set -euo pipefail
SSD2=${SSD2:-/media/arrubuntu20/SSD_2}
DATA=${DATA:-/mnt/3D10B36523559581}
VOD=${VOD:-"$DATA/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC"}
PY=${STAGE2_PY:-"$DATA/Gianluca/stage2-clean/env/bin/python"}
WORK=${FOG_WORK:-"$SSD2/VoD_Fog_Benchmark"}
SRC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
mode=${1:-run}
mountpoint -q "$SSD2" || { echo "SSD2 is not mounted at $SSD2"; exit 1; }
[[ -x "$PY" ]] || { echo "Set STAGE2_PY to Python with NumPy. Missing $PY"; exit 1; }
[[ -s "$VOD/lidar/ImageSets/val.txt" ]] || { echo "Set VOD to the public root. Check $VOD"; exit 1; }
mkdir -p "$WORK/tmp"
export TMPDIR="$WORK/tmp" TMP="$WORK/tmp" TEMP="$WORK/tmp"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$SRC"
exec 9>>"$WORK/build.lock"
flock -n 9 || { echo "A build already holds $WORK/build.lock. Check $WORK/build.log"; exit 1; }
"$PY" -c 'import numpy, vod_fog.cache; print("NumPy", numpy.__version__)'
df -h "$WORK"
cmd=("$PY" -u -m vod_fog.cache --vod-root "$VOD" --out "$WORK/cache"
     --splits val train test --seed 42 --workers "${WORKERS:-6}" --reserve-gib "${RESERVE_GIB:-5}")
if [[ "$mode" == start ]]; then
    printf '\nVoD fog cache | %s | %s\n' "$(date -Is)" "$WORK/cache" >>"$WORK/build.log"
    # Inherit descriptor 9 so the lock survives a disconnected terminal.
    nohup "${cmd[@]}" >>"$WORK/build.log" 2>&1 </dev/null &
    pid=$!
    printf 'Cache job PID %s\nLog %s/build.log\nCtrl+C stops the log view only.\n' "$pid" "$WORK"
    exec 9>&-
    tail --pid="$pid" -n 12 -f "$WORK/build.log"
    wait "$pid"
elif [[ "$mode" == run ]]; then
    exec "${cmd[@]}"
else
    echo "Use start for a background job or run for foreground"
    exit 2
fi
