#!/usr/bin/env bash
# CPU-only synthetic fog generation. The original Stage II tree is read-only here.
set -euo pipefail
SSD2=${SSD2:-/media/arrubuntu20/SSD_2}
mountpoint -q "$SSD2" || { echo "SSD2 is not mounted at $SSD2"; exit 1; }
DATA=${AURA_DATA:-"$SSD2/FZI_AURA_15000keyframes_OS2_AEVA_radar"}
STAGE=${AURA_STAGE:-"$SSD2/FZI_AURA_AEVA_Stage2"}
WORK=${AURA_FOG_WORK:-"$SSD2/FZI_AURA_AEVA_Fog"}
SRC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
PY=${STAGE2_PY:-"$SSD2/stage2-clean/env/bin/python"}
if [[ ! -x "$PY" ]]; then PY=/mnt/3D10B36523559581/Gianluca/stage2-clean/env/bin/python; fi
[[ -x "$PY" ]] || { echo "Set STAGE2_PY to your existing Stage II Python"; exit 1; }
for f in "$DATA/dataset.json" "$DATA/available_data.json" "$STAGE/cache/manifest.json"; do
    [[ -s "$f" ]] || { echo "Required AURA file missing at $f"; exit 1; }
done
mkdir -p "$WORK/tmp"
exec 9>>"$WORK/build.lock"
flock -n 9 || { echo "Fog cache already running. See $WORK/build.log"; exit 1; }
cd "$SRC"
export PYTHONPATH="$SRC:$STAGE/python:$STAGE/python-deps"
export TMPDIR="$WORK/tmp" TMP="$WORK/tmp" TEMP="$WORK/tmp" XDG_CACHE_HOME="$WORK/tmp"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
"$PY" -c 'import numpy, aura_fog.build, json, sys
if json.load(open(sys.argv[1]))["config"].get("lidar_storage") == "zstd-pcd-v1":
    from pyarrow import CompressedInputStream
print("AURA fog | CPU only | NumPy", numpy.__version__)' "$STAGE/cache/manifest.json"
df -h "$WORK"
cmd=(nice -n 15)
if command -v ionice >/dev/null; then cmd+=(ionice -t -c 3); fi
cmd+=("$PY" -u -m aura_fog.build --data "$DATA" --cache "$STAGE/cache" --out "$WORK/cache"
      --workers "${WORKERS:-2}" --reserve-gib "${RESERVE_GIB:-20}")
case "${1:-run}" in
    start)
        printf '\nFZI-AURA fog build | %s\n' "$(date -Is)" >>"$WORK/build.log"
        nohup "${cmd[@]}" >>"$WORK/build.log" 2>&1 </dev/null &
        pid=$!
        exec 9>&-
        printf 'Cache job PID %s\nLog %s/build.log\nCtrl+C detaches the log viewer.\n' "$pid" "$WORK"
        tail --pid="$pid" -n 10 -f "$WORK/build.log"
        wait "$pid" ;;
    run) exec "${cmd[@]}" ;;
    *) echo "Use start for a background job or run for foreground"; exit 2 ;;
esac
