#!/usr/bin/env bash
# Ubuntu RTX 4090, clean VoD. Commands are separate so nothing starts on checkout.
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
SSD=${SSD:-/media/arrubuntu20/SSD_2}
VOD=${VOD:-/mnt/3D10B36523559581/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC}
cmd=${1:-help}
which_model=${2:-both}
case "$cmd" in
  download|setup|prepare|smoke|train|start|status) ;;
  *) echo "Use bash run.sh download|setup|prepare|smoke|train|start|status [pointpillars|safdnet|both]"
     [[ "$cmd" == help || "$cmd" == --help ]] && exit 0 || exit 2 ;;
esac
case "$which_model" in
  both) models=(pointpillars safdnet) ;;
  pointpillars|safdnet) models=("$which_model") ;;
  *) echo "Choose pointpillars, safdnet or both" >&2; exit 2 ;;
esac
if [[ -z ${WORK:-} ]] && ! mountpoint -q "$SSD"; then
  echo "Mount $SSD or set WORK to a directory on your training disk." >&2; exit 1
fi
WORK=$(realpath -m "${WORK:-$SSD/VoD_detectors}")
export WORK
mkdir -p "$WORK"
if [[ "$cmd" == status ]]; then
  if [[ -f "$WORK/run.pid" ]]; then ps -p "$(cat "$WORK/run.pid")" -o pid,etime,cmd || true; fi
  if [[ -f "$WORK/run.log" ]]; then tail -n 16 "$WORK/run.log"; fi
  if [[ -d "$WORK/runs" ]]; then find "$WORK/runs" -name 'checkpoint_epoch_*.pth'; fi
  exit
fi
if [[ "$cmd" == start ]]; then
  exec 8>>"$WORK/start.lock"
  flock -n 8 || { echo "A background run is already active"; exit 1; }
  nohup bash "$HERE/run.sh" train "$which_model" >>"$WORK/run.log" 2>&1 </dev/null &
  echo "$!" > "$WORK/run.pid"
  echo "Launched PID $!; check $WORK/run.log for progress."
  exit
fi
exec 9>>"$WORK/job.lock"
flock -n 9 || { echo "VoD job already running in $WORK"; exit 1; }
if [[ "$cmd" == download ]]; then
  exec python3 "$HERE/download.py" "$WORK/weights"
fi
REV=8694e7f07e860416bd99dbf46f952b3e6b6c0c6f
SRC="$WORK/HEDNet-${REV:0:8}"
ENV="$WORK/env"
PY="$ENV/bin/python"
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export MAX_JOBS=${MAX_JOBS:-3} TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-8.9}
unset PYTHONPATH
if [[ -z ${CUDA_HOME:-} ]]; then
  for candidate in /mnt/3D10B36523559581/Gianluca/stage2-clean/cuda-12.1 /mnt/3D10B36523559581/Gianluca/cuda-12.1 /usr/local/cuda-12.1 /usr/local/cuda; do
    if [[ -x "$candidate/bin/nvcc" ]]; then export CUDA_HOME="$candidate"; break; fi
  done
fi
if [[ ! -x "${CUDA_HOME:-/nonexistent}/bin/nvcc" ]]; then
  echo "Set CUDA_HOME to the CUDA 12 toolkit directory with bin/nvcc." >&2; exit 1
fi
export CUDA_HOME
export PATH="$ENV/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$ENV/lib/python3.11/site-packages/torch/lib:$ENV/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export TMPDIR="$WORK/tmp"
mkdir -p "$TMPDIR"
if [[ "$cmd" == setup ]]; then
  for tool in curl tar g++ nvidia-smi; do command -v "$tool" >/dev/null || { echo "Missing $tool"; exit 1; }; done
  nvidia-smi --query-gpu=name,memory.free --format=csv
  "$CUDA_HOME/bin/nvcc" --version
  if [[ ! -x "$PY" ]]; then
    CONDA=${CONDA_EXE:-$(command -v conda || true)}
    for binary in "$HOME/anaconda3/bin/conda" "$HOME/miniconda3/bin/conda" /mnt/3D10B36523559581/Gianluca/.miniforge_sve/bin/conda; do
      if [[ ! -x "$CONDA" && -x "$binary" ]]; then CONDA=$binary; fi
    done
    [[ -x "$CONDA" ]] || { echo "Set CONDA_EXE to the conda executable"; exit 1; }
    "$CONDA" create -y -p "$ENV" --override-channels -c conda-forge python=3.11 pip
  fi
  "$PY" -m pip install 'setuptools==69.5.1' wheel 'numpy==1.26.4' ninja packaging
  "$PY" -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
  "$PY" -m pip install numpy==1.26.4 scipy==1.13.1 spconv-cu120==2.3.6 easydict pyyaml \
    numba==0.60.0 scikit-image==0.24.0 opencv-python-headless==4.10.0.84 tqdm tensorboardX
  "$PY" -m pip install --no-build-isolation SharedArray==3.2.4
  "$PY" -m pip install --no-index --only-binary=:all: torch-scatter -f https://data.pyg.org/whl/torch-2.5.0+cu121.html
  "$PY" -c 'import torch, torch_scatter, spconv.pytorch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
  if [[ ! -f "$SRC/.configured" ]]; then
    staging=$(mktemp -d "$TMPDIR/hednet.XXXXXXXX")
    curl -fsSL --retry 3 "https://codeload.github.com/zhanggang001/HEDNet/tar.gz/$REV" -o "$staging/src.tar.gz"
    mkdir "$staging/code"
    tar -xzf "$staging/src.tar.gz" --strip-components=1 -C "$staging/code"
    "$PY" "$HERE/configure.py" "$staging/code" "$WORK"
    echo "$REV" > "$staging/code/.configured"
    mv -T "$staging/code" "$SRC"
  fi
  cd "$SRC"
  "$PY" build_vod.py build_ext --inplace
  "$PY" -c 'import pcdet.models, pcdet.datasets; print("Detector imports passed")'
  "$PY" -m pip freeze > "$WORK/environment.txt"
  echo "Setup complete in $WORK"
  exit
fi
[[ -x "$PY" && -f "$SRC/tools/train_clean.py" ]] || { echo "Run setup first"; exit 1; }
export PYTHONPATH="$SRC:$SRC/tools"
cd "$SRC/tools"
if [[ "$cmd" == prepare ]]; then
  exec "$PY" -u "$HERE/prepare.py" "$VOD" "$WORK"
fi
[[ -s "$WORK/data/vod/ready.json" ]] || { echo "Run prepare first"; exit 1; }
for model in "${models[@]}"; do
  if [[ "$model" == pointpillars ]]; then batch=${PP_BATCH:-8}; else batch=${SAFD_BATCH:-4}; fi
  "$PY" -u "$HERE/smoke.py" "$model.yaml" "$batch"
done
if [[ "$cmd" == smoke ]]; then exit 0; fi
for model in "${models[@]}"; do
  if [[ "$model" == pointpillars ]]; then batch=${PP_BATCH:-8}; epochs=${PP_EPOCHS:-80}
  else batch=${SAFD_BATCH:-4}; epochs=${SAFD_EPOCHS:-50}; fi
  out="$WORK/runs/${model}_clean_bs${batch}_ep${epochs}"
  echo "Starting $model on clean VoD at $(date -Is)"
  "$PY" -u train_clean.py --cfg_file "$model.yaml" --dataset vod --root_dir "$WORK" \
      --output_dir "$out" --batch_size "$batch" --epochs "$epochs" --workers "${WORKERS:-4}" \
      --fix_random_seed --wo_gpu_stat --max_ckpt_save_num 3 --logger_iter_interval 25
  test -s "$out/ckpt/checkpoint_epoch_${epochs}.pth"
  echo "Finished $model at $(date -Is)"
done
