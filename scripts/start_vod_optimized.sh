#!/usr/bin/env bash
# Run in a foreground terminal. Only the monitor is tied to the terminal.
set -euo pipefail
ssd=/mnt/3D10B36523559581
mountpoint -q "$ssd" || { echo "SSD1 is not mounted"; exit 1; }
base="$ssd/Gianluca"
out="$base/VoD_Fog_Official_L4DR/geometric_benchmarks_v1"
src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
mkdir -p "$out/logs"
export TMPDIR=/dev/shm TEMP=/dev/shm TMP=/dev/shm
export CUDA_VISIBLE_DEVICES=0 PYTHONUTF8=1 LC_ALL=C.UTF-8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
unset BENCH_PY
df -h "$ssd" /dev/shm
log=$(mktemp "$out/logs/optimized_$(date +%Y%m%d_%H%M%S)_XXXXXX.log")
nohup bash "$src/scripts/run_vod_geometry.sh" optimize --switch-serial >> "$log" 2>&1 < /dev/null &
pid=$!
echo "Launcher PID $pid"
echo "Log $log"
echo "Reports $out/radar5/reports/optimized_v1"
echo "Checking tests, saved results and active job. This can take several minutes."
while ! grep -q '^Reports .*optimized_v1' "$log"; do
    if ! kill -0 "$pid" 2>/dev/null; then
        tail -n 55 "$log"
        wait "$pid"
        exit 0
    fi
    sleep 3
done
source "$base/stage2-clean/env.sh"
exec "$STAGE2_PY" -X utf8 "$src/scripts/watch_vod_geometry.py" --optimized --pid "$pid" --log "$log"
