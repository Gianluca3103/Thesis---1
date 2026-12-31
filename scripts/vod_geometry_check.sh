#!/usr/bin/env bash
# First visit. CPU geometry and asset checks only. Keep independent failures visible.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
run_geometry() { bash "$here/run_vod_geometry.sh" "$@"; }
failed=()
run_geometry test || failed+=(tests)
run_geometry pilot --limit 3 --run pilot || failed+=(pilot)
run_geometry assets || failed+=(assets)
if (( ${#failed[@]} )); then
    echo "Failed: ${failed[*]}"
    exit 1
fi
echo "CPU pilot and assets complete. No GPU jobs started."
