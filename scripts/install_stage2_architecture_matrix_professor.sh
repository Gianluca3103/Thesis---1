#!/usr/bin/env bash
# Install isolated benchmark packages and build the PointNet++ CUDA operator.
set -euo pipefail

BASE=${BASE:-/mnt/3D10B36523559581/Gianluca}
REPO=${REPO:-$BASE/sensor_fusion_outputs/Thesis-1-stage2-architecture-matrix}
PY=${PY:-$BASE/Sensor-Fusion/.venv_model_v2/bin/python}
DEPS=${DEPS:-$BASE/stage2-architecture-deps}
UPSTREAM=$DEPS/D-PCC
CAUSAL_SOURCE=$DEPS/causal-conv1d
MAMBA_SOURCE=$DEPS/mamba
CUDA_HOME=${CUDA_HOME:-$BASE/cuda-12.1}
REV=d738f59284e505166d26127dbe21cc71e2fa62c9
CAUSAL_REV=69e6dadc28b169a4c49cb86b586f64ee90242c70
MAMBA_REV=e0761ece1db07e0949dd88b4f4cd440420a19fd9

[[ -x "$PY" && -s "$REPO/scripts/patch_official_dpcc_radar.py" ]] || {
  echo 'Missing professor Python or pinned benchmark source' >&2; exit 1;
}
[[ -x "$CUDA_HOME/bin/nvcc" ]] || {
  echo "CUDA 12.1 compiler missing: $CUDA_HOME/bin/nvcc" >&2; exit 1;
}
mkdir -p "$DEPS/python" "$BASE/rtmp"
TORCH_LIB=$("$PY" -c 'import torch; from pathlib import Path; print(Path(torch.__file__).parent / "lib")')
export CUDA_HOME PATH="$DEPS/python/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$TORCH_LIB:$CUDA_HOME/lib64:$BASE/stage2-openblas-runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$REPO:$DEPS/python:$UPSTREAM/models:$UPSTREAM/models/pointops${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="$BASE/rtmp" MAX_JOBS=4 TORCH_CUDA_ARCH_LIST=8.9
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1

"$PY" -c 'import torch, MinkowskiEngine; assert torch.version.cuda.startswith("12."); print("PyTorch", torch.__version__, "CUDA", torch.version.cuda)'
"$PY" -m pip install --target "$DEPS/python" \
  'spconv-cu120==2.3.6' 'einops==0.8.1' 'numpy==1.26.4'
# SpConv 2.3.6 can raise SIGFPE with NumPy 2. The benchmark dependency folder
# is isolated from the professor environment, so pin its imported NumPy here.
if ! "$PY" -c 'import numpy; assert numpy.__version__ == "1.26.4"' >/dev/null 2>&1; then
  "$PY" -m pip install --target "$DEPS/python" --upgrade --no-deps 'numpy==1.26.4'
fi
"$PY" -c 'import numpy; assert numpy.__version__ == "1.26.4"; print("Benchmark NumPy", numpy.__version__)'
# Mamba 2.2.5 imports the Transformers generation API at package import time.
# Pin its small Python stack without installing another Torch or NumPy over the
# professor environment's working CUDA/SciPy builds.
"$PY" -m pip install --target "$DEPS/python" --no-deps \
  'transformers==4.44.2' 'tokenizers==0.19.1' \
  'huggingface-hub==0.24.7' 'safetensors==0.4.5' \
  'PyYAML==6.0.2' 'regex==2024.7.24' 'ninja==1.11.1.1'
NINJA_BIN=$("$PY" -c 'import ninja; print(ninja.BIN_DIR)')
export PATH="$NINJA_BIN:$PATH"
command -v ninja >/dev/null || {
  echo "Ninja executable missing after installation: $NINJA_BIN" >&2; exit 1;
}
# Mamba 2.2.5 needs cpp_functions, which causal-conv1d 1.5.0.post8 lacks.
if ! "$PY" -c 'from causal_conv1d.cpp_functions import causal_conv1d_fwd_function; import causal_conv1d_cuda' >/dev/null 2>&1; then
  if [[ ! -d "$CAUSAL_SOURCE/.git" ]]; then
    git clone https://github.com/Dao-AILab/causal-conv1d.git "$CAUSAL_SOURCE"
  fi
  git -C "$CAUSAL_SOURCE" fetch origin "$CAUSAL_REV"
  git -C "$CAUSAL_SOURCE" checkout --detach "$CAUSAL_REV"
  [[ $(git -C "$CAUSAL_SOURCE" rev-parse HEAD) == "$CAUSAL_REV" &&
     -s "$CAUSAL_SOURCE/csrc/causal_conv1d.cpp" &&
     -s "$CAUSAL_SOURCE/causal_conv1d/cpp_functions.py" ]] || {
    echo 'Pinned causal-conv1d C++ source is incomplete' >&2; exit 1;
  }
  CAUSAL_CONV1D_FORCE_BUILD=TRUE "$PY" -m pip install --target "$DEPS/python" \
    --upgrade --no-build-isolation --no-deps "$CAUSAL_SOURCE"
fi
"$PY" -c 'from causal_conv1d.cpp_functions import causal_conv1d_fwd_function; import causal_conv1d_cuda; print("Mamba causal-conv1d CUDA API ready")'
if ! "$PY" -c 'from mamba_ssm import Mamba' >/dev/null 2>&1; then
  if [[ ! -d "$MAMBA_SOURCE/.git" ]]; then
    git clone https://github.com/state-spaces/mamba.git "$MAMBA_SOURCE"
  fi
  git -C "$MAMBA_SOURCE" fetch origin "$MAMBA_REV"
  git -C "$MAMBA_SOURCE" checkout --detach "$MAMBA_REV"
  [[ $(git -C "$MAMBA_SOURCE" rev-parse HEAD) == "$MAMBA_REV" &&
     -s "$MAMBA_SOURCE/csrc/selective_scan/selective_scan.cpp" ]] || {
    echo 'Pinned Mamba C++ source is incomplete' >&2; exit 1;
  }
  MAMBA_FORCE_BUILD=TRUE "$PY" -m pip install --target "$DEPS/python" \
    --upgrade --no-build-isolation --no-deps "$MAMBA_SOURCE"
fi

if [[ ! -d "$UPSTREAM/.git" ]]; then
  git clone https://github.com/yunhe20/D-PCC.git "$UPSTREAM"
fi
git -C "$UPSTREAM" fetch origin "$REV"
git -C "$UPSTREAM" checkout --detach "$REV"
[[ $(git -C "$UPSTREAM" rev-parse HEAD) == "$REV" ]] || exit 1
"$PY" "$REPO/scripts/patch_official_dpcc_radar.py" "$UPSTREAM" \
  --manifest "$DEPS/pointops_source_patch.json"
if ! compgen -G "$UPSTREAM/models/pointops/pointops_cuda*.so" >/dev/null; then
  (cd "$UPSTREAM/models/pointops" && "$PY" setup.py build_ext --inplace)
fi

"$PY" -c 'import torch, MinkowskiEngine, pointops_cuda, spconv.pytorch, causal_conv1d; from mamba_ssm import Mamba; from mamba_ssm.ops.selective_scan_interface import causal_conv1d_fwd_function; assert causal_conv1d_fwd_function is not None; print("Benchmark CUDA dependencies ready:", torch.cuda.get_device_name())'
"$PY" -u -m scripts.smoke_stage2_conditioning_encoders
"$PY" -m scripts.stage2_architecture_capacity --output "$DEPS/capacity_preflight.json"
"$PY" -X faulthandler -u -m scripts.smoke_stage2_architecture_backbones \
  --capacity "$DEPS/capacity_preflight.json"
