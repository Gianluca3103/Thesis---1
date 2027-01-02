#!/usr/bin/env bash
# Launch on SSD1 with a single persistent log. The optional detector only scores.
set -euo pipefail
ssd=/mnt/3D10B36523559581
mountpoint -q "$ssd" || { echo "SSD1 is not mounted"; exit 1; }
scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
out="$ssd/Gianluca/VoD_Fog_Official_L4DR/unified_L4_radar5_intensity_v1"
mkdir -p "$out"
if [[ ${1:-} == worker ]]; then
    echo "Starting intensity experiments | $(date -Is)"
    bash "$scripts/run_vod_unified_r5.sh" --intensity-suite
    if [[ ${2:-} == --pp ]]; then
        echo "Frozen PointPillars | zero vs learned intensity | $(date -Is)"
        bash "$scripts/run_vod_ap_calibration.sh" pp-intensity
    fi
    echo "Finished | $(date -Is)"
    exit 0
fi
[[ $# == 0 || ${1:-} == --pp ]] || exit 2
log="$out/overnight.log"
nohup bash "$scripts/run_vod_intensity.sh" worker "$@" >> "$log" 2>&1 < /dev/null &
pid=$!
echo "Job PID $pid | $log"
tail --pid="$pid" -n 16 -F "$log"
wait "$pid"
