#!/usr/bin/env bash
# Explicit opt-in setup only. Never install into Stage II or SVEFusion.
set -euo pipefail
ssd=/mnt/3D10B36523559581
mountpoint -q "$ssd" || exit 1
out="$ssd/Gianluca/VoD_Fog_Official_L4DR/geometric_benchmarks_v1"
export TMPDIR=/dev/shm TEMP=/dev/shm TMP=/dev/shm
export PIP_CACHE_DIR="$out/runtime/pip" CONDA_PKGS_DIRS="$out/runtime/conda"
export PYTHONNOUSERSITE=1 XDG_CACHE_HOME="$out/runtime" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$out"/{envs,runtime}
df -h "$ssd" /dev/shm
model=${1:?Use radar_diffusion, patchscene or a2cflow}
case "$model" in
    radar_diffusion) version=3.10 ;;
    patchscene) version=3.9 ;;
    a2cflow) version=3.10 ;;
    *) echo "LiDiff requires a separately built MinkowskiEngine and PyTorch3D environment. See protocol."; exit 2 ;;
esac
prefix="$out/envs/$model"
py="$prefix/bin/python"
if [[ ! -x "$py" ]]; then
    conda create -y -p "$prefix" "python=$version" pip=23.3.1
fi
deps() { "$py" -m pip install "$@"; }
case "$model" in
    radar_diffusion)
        deps torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
        deps numpy==1.26.4 scipy==1.13.1 tqdm==4.66.5 einops==0.8.1 lion-pytorch==0.2.3
        ;;
    patchscene)
        deps torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
        deps numpy==1.24.3 scipy==1.11.4 setuptools==75.1.0 ipdb rich einops==0.8.1 tqdm \
             open3d==0.19.0 torchmetrics==1.5.2 pyDeprecate==0.3.2 PyYAML tensorboard==2.14.0 \
             fsspec packaging typing-extensions
        deps --no-deps pytorch-lightning==1.6.1
        ;;
    a2cflow)
        deps torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
        deps natten==0.21.5+torch290cu128 -f https://whl.natten.org
        deps accelerate==0.31.0 einops==0.6.1 ema-pytorch==0.7.7 numpy==1.24.4 \
             POT==0.9.6.post1 scipy==1.11.1 torchdiffeq==0.2.4 tqdm==4.66.1
        ;;
esac
"$py" -m pip freeze > "$out/envs/$model.freeze.txt"
echo "BENCH_PY=$py"
