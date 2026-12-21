#!/usr/bin/env bash
set -euo pipefail

HDD=${AURA_DRIVE:-/media/arrubuntu20/HDD}
DATA="$HDD/FZI_AURA_all_no_OS128"
WORK="$HDD/HDD_Model_30k"
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

mountpoint -q "$HDD" || { echo "HDD is not mounted at $HDD"; exit 1; }
mkdir -p "$WORK"
exec 8>"$WORK/.queue.lock"
flock -n 8 || { echo "An AURA cache queue is already running"; exit 1; }

echo "Waiting for the FZI-AURA download to finish in $DATA"
until [[ -s "$DATA/retained_sensors.json" && -s "$DATA/dataset.json" && -s "$DATA/available_data.json" ]]; do
  mountpoint -q "$HDD" || { echo "HDD was disconnected"; exit 1; }
  sleep 60
done

# Hold a shared lock while reading. The downloader takes this same lock exclusively.
exec 7<"$DATA/.download.lock"
flock -s 7
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for family in aeva os64; do
  echo "Starting $family cache"
  bash "$HERE/run_ubuntu.sh" cache "$DATA" "$WORK/$family" \
    --lidar-family "$family" --max-examples 30000 --min-free-gib "${AURA_MIN_FREE_GIB:-2}"
done
echo "Both 30,000-example caches are ready in $WORK"
