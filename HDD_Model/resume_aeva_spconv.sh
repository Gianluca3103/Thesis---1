#!/usr/bin/env bash
set -euo pipefail
SSD2=/media/arrubuntu20/SSD_2
mountpoint -q "$SSD2" || exit 1
WORK="$SSD2/FZI_AURA_AEVA_Stage2"
OLD="$WORK/aeva20_5_5_100_x0_t999"
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
K_ACTION=""
if [[ "${1:-}" == "--benchmark-k" || "${1:-}" == "--fast-k" ]]; then
  K_ACTION=$1
  set -- --ablation-k
fi
exec 9>"$WORK/.pipeline.lock"
if ! flock -n 9; then
  if [[ ( "${1:-}" == --ablation-[fghijk] || "${1:-}" == "--overnight-ij" || "${1:-}" == "--compare-thresholds" ) && "${AURA_WAIT:-0}" == 1 ]]; then
    echo "$(date -Is) | Waiting for the current AURA job to finish before starting $1"
    flock 9
  else
    echo "An AURA job is running"
    exit 1
  fi
fi
if pgrep -u "$USER" -f '[H]DD_Model.train spconv|[H]DD_Model.train as trainer|[t]rainer.main\(\).*spconv' >/dev/null; then
  echo "Stop the current SpConv training process before resuming"
  exit 1
fi
export BASE=/mnt/3D10B36523559581/Gianluca
if [[ -r "$SSD2/stage2-clean/env.sh" ]]; then export BASE="$SSD2"; fi
source "$BASE/stage2-clean/env.sh"
cd "$CODE"
export PYTHONPATH="$CODE${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$WORK/tmp" TMP="$WORK/tmp" TEMP="$WORK/tmp"
export XDG_CACHE_HOME="$WORK/runtime" CUDA_CACHE_PATH="$WORK/runtime/cuda"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0
ulimit -Sn 8192 2>/dev/null || true
if [[ "${1:-}" == "--gradients" ]]; then
  shift
  "$STAGE2_PY" -u -m HDD_Model.gradient_probe --work "$WORK" "$@"
  exit 0
fi
if [[ "${1:-}" == "--high-noise" || "${1:-}" == "--overnight-bc" || "${1:-}" == "--diagnose-bc" ||
      "${1:-}" == "--compare-thresholds" ||
      "${1:-}" == "--weighted-c" || "${1:-}" == "--overnight-ij" || "${1:-}" == --ablation-[fghijk] ]]; then
  mkdir -p "$TMPDIR" "$SSD2/Gianluca"
  HASH=$(sha256sum "$WORK/cache/manifest.json" | cut -d' ' -f1)
  MODE=$("$STAGE2_PY" -c '
import json, sys
from pathlib import Path
reports = Path(sys.argv[1]).glob("speed-*/hardware.json")
for path in sorted(reports, key=lambda p: p.stat().st_mtime, reverse=True):
    report = json.loads(path.read_text())
    if report.get("fastest_tested"):
        print(report["implementation"])
        break
else:
    print("original")
' "$WORK/aeva20_5_5_100_x0_cosine/benchmarks")
  if [[ "${1:-}" == "--diagnose-bc" ]]; then
    "$STAGE2_PY" -u -m HDD_Model.occupancy_diagnostics --work "$WORK" --inputs "$MODE"
    exit 0
  fi
  if [[ "${1:-}" == "--compare-thresholds" ]]; then
    "$STAGE2_PY" -u -m HDD_Model.compare_thresholds --work "$WORK" --inputs "$MODE"
    exit 0
  fi
  CHECKPOINTING=off
  if [[ "$1" == --ablation-[hijk] || "$1" == "--overnight-ij" ]]; then CHECKPOINTING=on; fi
  echo "Batch 4 | workers 2 | activation checkpointing $CHECKPOINTING | inputs $MODE"
fi
if [[ "${1:-}" == "--overnight-ij" || "${1:-}" == --ablation-[ij] ]]; then
  for EXP in i j; do
    if [[ "$1" != "--overnight-ij" && "$1" != "--ablation-$EXP" ]]; then continue; fi
    if [[ "$EXP" == i ]]; then
      TAG=I_epsilon4_ema_pos3p5
    else
      TAG=J_velocity4_ema_pos3p5
    fi
    RUN="$WORK/aeva20_5_5_100_x0_$TAG"
    BEST="$SSD2/Gianluca/$TAG.ckpt"
    mkdir -p "$RUN"
    echo "$(date -Is) | Starting $TAG | 40 epochs maximum | EMA validation WBCE patience 10"
    "$STAGE2_PY" -u -m HDD_Model.train spconv --cache "$WORK/cache" \
      --ssd-index "$WORK/ssd_index/$HASH" --encoders "$OLD/models/autoencoders" \
      --output "$RUN/models" --batch-size 4 --workers 2 --spconv-speed "$MODE" \
      --epochs 40 --seed 3103 --lr 0.0001 --ema-decay 0.999 "--ablation-$EXP" \
      --equal-loss-weights --activation-checkpoint --occupied-weight 3.5 \
      --report-thresholds --best-copy "$BEST" 2>&1 | tee -a "$RUN/training.log"
    echo "$(date -Is) | Finished $TAG | best in-gate checkpoint $BEST"
  done
  exit 0
fi
if [[ "${1:-}" == "--weighted-c" || "${1:-}" == --ablation-[fghk] ]]; then
  if [[ "$1" == "--ablation-f" ]]; then
    TAG=F_zero_wbce_ema_pos3p5
    EXTRA=(--ablation-f)
  elif [[ "$1" == "--ablation-g" ]]; then
    TAG=G_noise_wbce_ema_pos3p5
    EXTRA=(--ablation-g)
  elif [[ "$1" == "--ablation-h" ]]; then
    TAG=H_connected4_ema_pos3p5
    EXTRA=(--ablation-h --equal-loss-weights --activation-checkpoint)
  elif [[ "$1" == "--ablation-k" ]]; then
    TAG=K_radar128_ema_pos3p5
    EXTRA=(--ablation-k --equal-loss-weights --activation-checkpoint)
  else
    TAG=t999_C_ema_pos3p5
    EXTRA=(--forward-timestep 999 --equal-loss-weights)
  fi
  RUN="$WORK/aeva20_5_5_100_x0_$TAG"
  BEST="$SSD2/Gianluca/$TAG.ckpt"
  mkdir -p "$RUN"
  echo "$(date -Is) | Experiment $TAG | EMA | occupied weight 3.5 | best -> $BEST"
  RUNNER=()
  LOG="$RUN/training.log"
  if [[ -n "$K_ACTION" ]]; then
    RUNNER=("$STAGE2_PY" -u -m HDD_Model.k_speed "$K_ACTION" --)
    if [[ "$K_ACTION" == "--benchmark-k" ]]; then LOG="$RUN/benchmark.log"; fi
  fi
  "${RUNNER[@]}" "$STAGE2_PY" -u -m HDD_Model.train spconv --cache "$WORK/cache" \
    --ssd-index "$WORK/ssd_index/$HASH" --encoders "$OLD/models/autoencoders" \
    --output "$RUN/models" --batch-size 4 --workers 2 --spconv-speed "$MODE" \
    --epochs 60 --seed 3103 --lr 0.0001 --ema-decay 0.999 "${EXTRA[@]}" \
    --occupied-weight 3.5 --report-thresholds --best-copy "$BEST" \
    2>&1 | tee -a "$LOG"
  if [[ "$K_ACTION" == "--benchmark-k" ]]; then exit 0; fi
  if [[ "$1" == "--ablation-k" ]]; then
    "$STAGE2_PY" -u -m HDD_Model.compare_thresholds --work "$WORK" --inputs "$MODE" --hk-only
  fi
  exit 0
fi
if [[ "${1:-}" == "--overnight-bc" ]]; then
  EPOCHS=${EPOCHS:-40}
  [[ "$EPOCHS" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid epoch count"; exit 2; }
  for EXP in B C; do
    EXTRA=()
    if [[ "$EXP" == B ]]; then
      LR=0.0002
      TAG=t999_B_equal
    else
      LR=0.0001
      TAG=t999_C_equal_ema
      EXTRA+=(--ema-decay 0.999)
    fi
    RUN="$WORK/aeva20_5_5_100_x0_$TAG"
    BEST="$SSD2/Gianluca/$TAG.ckpt"
    mkdir -p "$RUN"
    echo "$(date -Is) | Experiment $EXP | $EPOCHS epochs | lr $LR | best -> $BEST"
    "$STAGE2_PY" -u -m HDD_Model.train spconv --cache "$WORK/cache" \
      --ssd-index "$WORK/ssd_index/$HASH" --encoders "$OLD/models/autoencoders" \
      --output "$RUN/models" --batch-size 4 --workers 2 --spconv-speed "$MODE" \
      --epochs "$EPOCHS" --seed 3103 --lr "$LR" --forward-timestep 999 \
      --equal-loss-weights --best-copy "$BEST" "${EXTRA[@]}" 2>&1 | tee -a "$RUN/training.log"
    echo "$(date -Is) | Experiment $EXP finished"
  done
  "$STAGE2_PY" -c '
import json, statistics, sys
from pathlib import Path
for label, tag, key in [("B", "t999_B_equal", "validation"),
                        ("C raw", "t999_C_equal_ema", "raw_validation"),
                        ("C EMA", "t999_C_equal_ema", "validation")]:
    path = Path(sys.argv[1]) / ("aeva20_5_5_100_x0_" + tag) / "models/spconv/history.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    scores = {r["epoch"]: r[key]["missing_cell_additions"]["iou"] for r in records}
    if scores:
        best = max(scores, key=scores.get)
        tail = list(scores.values())[-10:]
        print(f"{label} | best validation IoU {scores[best]:.2%} at epoch {best} | "
              f"last {len(tail)} mean {statistics.mean(tail):.2%}, SD {100*statistics.pstdev(tail):.2f} pp")
' "$WORK"
  exit 0
fi
if [[ "${1:-}" == "--high-noise" ]]; then
  shift
  TAG=cosine_t700_999
  if [[ $# == 1 && "$1" == "--equal-loss-weights" ]]; then
    TAG=${TAG}_equal
  elif [[ $# != 0 ]]; then
    echo "Usage: --high-noise [--equal-loss-weights]" >&2
    exit 2
  fi
  RUN="$WORK/aeva20_5_5_100_x0_$TAG"
  BEST="$SSD2/Gianluca/$TAG.ckpt"
  mkdir -p "$RUN"
  echo "Best exact in-gate IoU checkpoint at threshold 0.5 -> $BEST"
  "$STAGE2_PY" -u -m HDD_Model.train spconv --cache "$WORK/cache" \
    --ssd-index "$WORK/ssd_index/$HASH" --encoders "$OLD/models/autoencoders" \
    --output "$RUN/models" --batch-size 4 --workers 2 --spconv-speed "$MODE" \
    --epochs 100 --lr 0.0002 --forward-min-timestep 700 --best-copy "$BEST" "$@" \
    2>&1 | tee -a "$RUN/training.log"
  exit 0
fi
if [[ "${1:-}" == "--speed-cosine" ]]; then
  shift
  RUN="$WORK/aeva20_5_5_100_x0_cosine"
  test -s "$RUN/models/spconv/last.ckpt" || { echo "No saved cosine epoch yet"; exit 1; }
  "$STAGE2_PY" -u -m HDD_Model.speed_run --work "$WORK" "$@" 2>&1 | tee -a "$RUN/training.log"
  exit 0
fi
RUN="$WORK/aeva20_5_5_100_x0_cosine"
if [[ "$OLD/models/spconv/last.ckpt" -nt "$RUN/models/spconv/last.ckpt" ]]; then RUN="$OLD"; fi
LAST="$RUN/models/spconv/last.ckpt"
test -s "$LAST" || { echo "No AURA checkpoint found"; exit 1; }
echo "Reading $LAST"
SETTINGS=$("$STAGE2_PY" -c '
import json,sys,torch
c=torch.load(sys.argv[1],map_location="meta",weights_only=False)
t=c["identity"]["training"]
w=json.load(open(sys.argv[2]))["selected"]["workers"]
print(c["epoch"],t["batch_size"],w,int(t["activation_checkpoint"]),t["forward_timestep"],c["identity"]["dataset"])
' "$LAST" "$OLD/benchmarks/spconv/results.json")
read -r EPOCH BATCH WORKERS CHECKPOINT STEP HASH <<< "$SETTINGS"
EXTRA=()
if [[ "$STEP" != None ]]; then EXTRA+=(--forward-timestep "$STEP"); fi
if [[ "$CHECKPOINT" == 1 ]]; then EXTRA+=(--activation-checkpoint); fi
echo "Completed epoch $EPOCH | batch $BATCH | workers $WORKERS | fixed timestep $STEP"
"$STAGE2_PY" -u -m HDD_Model.train spconv --cache "$WORK/cache" \
  --ssd-index "$WORK/ssd_index/$HASH" --encoders "$OLD/models/autoencoders" \
  --output "$RUN/models" --batch-size "$BATCH" --workers "$WORKERS" \
  --epochs 100 --lr 0.0002 "${EXTRA[@]}" 2>&1 | tee -a "$RUN/training.log"
