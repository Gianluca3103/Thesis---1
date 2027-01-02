#!/usr/bin/env bash
# Run only inside a dedicated Ubuntu 24.04 pod. setup uses synthetic data only.
set -euo pipefail
umask 077
JOB=/workspace/vod-r2
SRC=$(cd "$(dirname "$0")/.." && pwd -P)
SSD=/mnt/3D10B36523559581
export ROOT="$SSD/Gianluca/VoD_Fog_Official_L4DR"
export VOD="$SSD/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC"
export OUT="$JOB/unified_L4_radar5_v1"
REV=e07530fd24d7d844a7da7d1377b7fbe2bdd7be22
STAGE="$JOB/stage-$(basename "$SRC")"
unset VOD_LOSS_TRIAL VOD_POD_R1
if [[ ${1:-setup} == r1 ]]; then
    export OUT="$JOB/unified_L4_radar5_wbce_R1_v1"
    export VOD_LOSS_TRIAL=wbce VOD_POD_R1=1
    STAGE="$STAGE-r1"
fi
MODEL="$STAGE/wide"
OVERLAY="$STAGE/overlay"
ENV="$JOB/py312"
PY="$ENV/bin/python"
mkdir -p "$JOB" "$OUT" "$STAGE" "$JOB/tmp"
cd "$JOB"
unset PYTHONHOME PYTHONPATH
export TMPDIR="$JOB/tmp" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0 CUDA_CACHE_PATH="$JOB/cuda" TORCH_HOME="$JOB/torch"
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
ulimit -Sn 16384 2>/dev/null || true
if [[ ${1:-setup} != worker ]]; then
    exec 8>>"$JOB/job.lock"
else
    [[ /dev/fd/8 -ef "$JOB/job.lock" ]] || exit 1
fi
flock -n 8 || { echo "A pod setup or training process already holds the lock"; exit 1; }

setup() {
    [[ $EUID -eq 0 && $(uname -m) == x86_64 ]] || { echo "Use a dedicated x86_64 RunPod as root"; exit 1; }
    grep -q '^VERSION_ID="24.04"' /etc/os-release || { echo "Use Ubuntu 24.04 for the sm_120 wheels"; exit 1; }
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
    df -hP /workspace /dev/shm
    if ! dpkg-query -W -f='${Status}\n' python3.12-venv libopenblas0 rsync curl 2>/dev/null |
        awk '/^install ok installed$/{n++} END {exit n!=4}'; then
        export DEBIAN_FRONTEND=noninteractive
        apt-get update
        apt-get install -y --no-install-recommends python3.12-venv libopenblas0 rsync curl ca-certificates
    fi
    if [[ ! -x "$PY" ]]; then /usr/bin/python3.12 -m venv "$ENV"; fi
    if [[ ! -s "$ENV/installed" ]] || ! cmp -s "$SRC/vod_pod/requirements.txt" "$ENV/installed" ||
        ! "$PY" -c 'import torch, spconv, MinkowskiEngine, xgboost' >/dev/null 2>&1; then
        echo "Installing the pinned Python 3.12 / CUDA 12.8 environment"
        "$PY" -m pip install --retries 5 --timeout 120 --only-binary=:all: torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
        "$PY" -m pip install --retries 5 --timeout 120 --only-binary=:all: -r "$SRC/vod_pod/requirements.txt"
        "$PY" -m pip check
        "$PY" -m pip freeze > "$JOB/environment.txt"
        cp "$SRC/vod_pod/requirements.txt" "$ENV/installed"
    fi
    if [[ ! -d "$MODEL" ]]; then
        echo "Preparing the pinned model source for the VoD grid"
        local temp
        temp=$(mktemp -d "$STAGE/src.XXXXXX")
        curl -fsSL --retry 4 "https://codeload.github.com/Gianluca3103/Thesis---1/tar.gz/$REV" |
            tar -xz --no-same-owner --no-same-permissions --strip-components=1 -C "$temp"
        printf '%s\n' "$REV" > "$temp/.ready"
        PYTHONPATH="$SRC" "$PY" -m vod_wide.stage "$temp" "$MODEL" --l4
    fi
    if [[ ! -d "$OVERLAY" ]]; then
        local work
        work=$(mktemp -d "$STAGE/code.XXXXXX")
        "$PY" "$SRC/vod_wide/vod_only.py" "$MODEL" "$work"
        if [[ ${VOD_POD_R1:-} == 1 ]]; then
            PYTHONPATH="$SRC" "$PY" -m vod_pod.context "$work"
        fi
        mv -T "$work" "$OVERLAY"
    fi
}

runtime() {
    export STAGE2_CODE="$MODEL"
    export PYTHONPATH="$OVERLAY:$MODEL:$SRC"
    export PATH="$ENV/bin:$PATH"
    local packages="$ENV/lib/python3.12/site-packages"
    for d in "$packages"/nvidia/*/lib "$packages/torch/lib"; do
        export LD_LIBRARY_PATH="$d${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    done
    cd "$OVERLAY"
}

link_inputs() {
    # Keep the original absolute paths in the frozen encoder and gate metadata.
    if [[ ! -e "$SSD" && ! -L "$SSD" ]]; then ln -sT "$JOB/ssd1" "$SSD"; fi
    [[ -L "$SSD" && $(readlink "$SSD") == "$JOB/ssd1" ]] || { echo "Existing SSD path conflict"; exit 1; }
}

case "${1:-setup}" in
  r1)
    trap 'echo "VoD WBCE R1 exited with status $? at $(date -Is)"' EXIT
    echo "VoD WBCE R1 | no direct 2 x 64 radar or presence bit | 1.6 m + XGBoost | $(date -Is)"
    [[ -s "$JOB/ssd1/Gianluca/VoD_Fog_Official_L4DR/experiment_A_l4dr_L4_only_v1/radar5/prepared/ready.json" ]] ||
        { echo "Missing prepared radar5 transfer under $JOB/ssd1. Attach the original volume."; exit 1; }
    link_inputs
    setup
    runtime
    echo "Testing CUDA, MinkowskiEngine and SpConv"
    "$PY" -m vod_pod.check
    if [[ -s "$JOB/manifest.json" ]]; then
        echo "Verifying private VoD transfer"
        "$PY" -m vod_pod.files verify "$JOB/manifest.json"
    else
        echo "Transfer has no source manifest. Checking required paths and sizes only."
        "$PY" -m vod_pod.files inventory
    fi
    "$PY" -m vod_pod.files fog
    "$PY" -m vod_pod.benchmark benchmark
    "$PY" -m vod_pod.benchmark train
    "$PY" -m vod_wide.unified evaluate
    echo "WBCE R1 results | $OUT/comparison.csv"
    ;;
  setup)
    setup
    runtime
    "$PY" -m vod_pod.check
    echo "Environment ready. No VoD data transferred by setup."
    ;;
  start)
    # A private copy of the exact SSD1 path keeps the hashed input manifests
    # and baseline identity intact. Never replace an existing mount or link.
    test -s "$JOB/manifest.json"
    test -x "$PY"
    link_inputs
    log="$JOB/training.log"
    # The background subshell inherits fd 8, including after SSH disconnects.
    nohup bash "$SRC/vod_pod/pod.sh" worker >> "$log" 2>&1 < /dev/null &
    echo "$!" > "$JOB/training.pid"
    echo "Pod PID $! | $log"
    ;;
  worker)
    runtime
    trap 'echo "VoD process exited with status $? at $(date -Is)"' EXIT
    echo "Unified R2 on GPU 0 | $(date -Is) | $SRC"
    "$PY" -m vod_pod.files verify "$JOB/manifest.json"
    "$PY" -m vod_pod.files fog
    "$PY" -m vod_pod.benchmark benchmark
    "$PY" -m vod_pod.benchmark train
    "$PY" -m vod_wide.unified evaluate
    echo "Finished | $(date -Is) | $OUT/comparison.csv"
    ;;
  *) exit 2;;
esac
