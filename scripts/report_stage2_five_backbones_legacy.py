"""Summarize completed five-backbone runs without inventing unfinished results."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from scripts.stage2_architecture_matrix import ARCHITECTURES


def rows(output_root: Path) -> list[dict]:
    result = []
    for _, architecture in ARCHITECTURES:
        path = output_root / architecture / "selected_val_test.json"
        if not path.is_file():
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        row = {"architecture": architecture,
               "epoch": report["checkpoint_epoch"],
               "threshold": report["threshold_sweep"]["threshold"]}
        history = output_root / architecture / "history.jsonl"
        if history.is_file():
            for line in history.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                if record["epoch"] == row["epoch"]:
                    row["train_noise_mse"] = record["train"]["noise_mse"]
                    row["val_noise_mse"] = record["val"]["noise_mse"]
                    row["train_generated_bce"] = record["train"]["generated_bce"]
                    if "train_lr" in record:
                        row["train_lr"] = record["train_lr"]
                        row["next_lr"] = record["next_lr"]
                    break
        for split in ("val", "test"):
            scene = report[split]["full_scene"]
            missing = report[split]["missing_cell_additions"]
            row[f"{split}_faulty_iou"] = scene["faulty"]["iou"]
            row[f"{split}_completed_iou"] = scene["completed"]["iou"]
            row[f"{split}_iou_gain_pp"] = 100 * (
                scene["completed"]["iou"] - scene["faulty"]["iou"])
            row[f"{split}_missing_iou"] = missing["iou"]
            row[f"{split}_missing_iou_0p2m"] = missing["iou_0p2m"]
        result.append(row)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    result = rows(args.output_root)
    if not result:
        print("No completed five-backbone reports yet.")
        return
    path = args.output_root / "five_backbone_results.csv"
    fieldnames = list(dict.fromkeys(key for row in result for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(result)
    for row in result:
        print(f"{row['architecture']}: epoch {row['epoch']}, "
              f"threshold={row['threshold']:.3f}, "
              f"val IoU {row['val_faulty_iou']:.2%} -> "
              f"{row['val_completed_iou']:.2%} "
              f"({row['val_iou_gain_pp']:+.2f} pp), "
              f"test IoU {row['test_faulty_iou']:.2%} -> "
              f"{row['test_completed_iou']:.2%} "
              f"({row['test_iou_gain_pp']:+.2f} pp)")
    print(f"Report: {path}")


if __name__ == "__main__":
    main()
