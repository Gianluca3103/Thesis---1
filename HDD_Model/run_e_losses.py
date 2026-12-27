"""Queue matched, resumable Context E trials, with one CUDA process at a time."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys

from .context_e_losses import VARIANTS
from .scene_context import RADAR_CONTEXTS
from .train import sha256

PREFIX = "aeva20_5_5_100_x0_"
EPOCHS, PATIENCE = 60, 5


def command(work, index, name, models):
    settings = (["--scene-context", name] if name in RADAR_CONTEXTS else
                ["--scene-context", "E", "--loss-trial", name])
    return [sys.executable, "-u", "-m", "HDD_Model.train", "spconv",
            "--cache", str(work / "cache"), "--ssd-index", str(index),
            "--encoders", str(work / (PREFIX + "t999") / "models/autoencoders"),
            "--output", str(models), *settings,
            "--epochs", str(EPOCHS), "--iou-patience", str(PATIENCE),
            "--batch-size", "4", "--workers", "2", "--activation-checkpoint",
            "--k-reuse", "--spconv-speed", "batched", "--seed", "3103",
            "--lr", "0.0001", "--ema-decay", "0.999", "--occupied-weight", "3.5",
            "--report-thresholds"]


def result_row(folder, name):
    report = json.loads((folder / "threshold_results.json").read_text())
    key = "scene_context" if name in RADAR_CONTEXTS else "loss_trial"
    if (report["training"][key] != name or report["selection"]["weights"] != "ema"
            or report["selection"]["epoch"] != report["checkpoint_epoch"]
            or not (folder / "best_in_gate_iou.ckpt").is_file()):
        raise ValueError(f"Missing or mismatched best EMA in {folder}")
    val, test = report["validation"], report["test"]
    at_val = test["validation_selected"]
    if at_val["threshold"] != val["best_grid"]["threshold"]:
        raise ValueError(f"Inconsistent test threshold for {name}")
    return dict(trial=name, epoch=report["checkpoint_epoch"], val_iou_05=val["fixed"]["iou"],
                val_cutoff=val["best_grid"]["threshold"], val_iou_tuned=val["best_grid"]["iou"],
                test_iou_05=test["fixed"]["iou"], test_iou_at_val=at_val["iou"],
                precision=at_val["precision"], recall=at_val["recall"], val_pr_auc=val["pr_auc"])


def run(work, *, radar_context=False):
    trials = RADAR_CONTEXTS if radar_context else VARIANTS
    index = work / "ssd_index" / sha256(work / "cache/manifest.json")
    for split in ("train", "val", "test"):
        if not (index / split).is_dir():
            raise FileNotFoundError(index / split)
    for name in ("clean_lidar", "faulty_lidar_voxel", "radar_voxel", "scene_encoder"):
        root = (work / (PREFIX + name) if name == "scene_encoder" else
                work / (PREFIX + "t999") / "models/autoencoders" / name)
        if not (root / "best.ckpt").is_file():
            raise FileNotFoundError(root / "best.ckpt")
    summary = work / ("radar_context_trials" if radar_context else "context_e_loss_trials") / "summary.csv"
    summary.parent.mkdir(exist_ok=True)
    results, failed = [], []
    for i, name in enumerate(trials, 1):
        print(f"\n[{i}/{len(trials)}] {name} | {datetime.now().isoformat(timespec='seconds')}", flush=True)
        tag = "Context_" + name if radar_context else "Context_E_" + name
        models = work / (PREFIX + tag) / "models"
        folder = models / "spconv"
        done = folder / "queue_completed.json"
        args = command(work, index, name, models)
        signature = dict(index=index.name, args=args[1:])
        if (done.is_file() and json.loads(done.read_text()) == signature
                and all((folder / file).is_file() for file in ("threshold_results.json",
                                                              "last.ckpt", "best_in_gate_iou.ckpt"))):
            print("Already completed. Reusing the saved scores.")
        else:
            status = subprocess.run(args).returncode
            if status < 0:
                raise SystemExit(f"{name} stopped by signal {-status}. Rerun the queue to resume.")
            if status:
                print(f"{name} failed with status {status}. Continuing to the next independent trial.")
                failed.append(name)
                continue
        row = result_row(folder, name)
        tmp = done.with_suffix(".part")
        tmp.write_text(json.dumps(signature))
        tmp.replace(done)
        results.append(row)
        print(f"{name} best EMA epoch {row['epoch']} | val @0.5 {row['val_iou_05']:.2%} | "
              f"test @0.5 {row['test_iou_05']:.2%} | test @{row['val_cutoff']:.3f} "
              f"{row['test_iou_at_val']:.2%}")
        tmp = summary.with_suffix(".part")
        with tmp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=row.keys())
            writer.writeheader()
            writer.writerows(results)
        tmp.replace(summary)
        print(f"Comparison {summary}", flush=True)
    if failed:
        raise SystemExit("Failed trials (rerun to retry) " + ", ".join(failed))
    print(f"All {len(trials)} trials finished.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--radar-context", action="store_true", help="Run R1 then R2 with Context E losses")
    args = p.parse_args()
    run(args.work, radar_context=args.radar_context)
