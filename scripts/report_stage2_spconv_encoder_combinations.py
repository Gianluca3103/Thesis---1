"""Summarize the four completed SpConv conditioning trials and prior reference."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from scripts.stage2_architecture_matrix import CONDITIONING


def _row(path: Path, radar: str, lidar: str) -> dict:
    report = json.loads(path.read_text(encoding="utf-8"))
    row = {"radar_encoder": radar, "faulty_lidar_encoder": lidar,
           "epoch": report["checkpoint_epoch"],
           "threshold": report["threshold_sweep"]["threshold"]}
    for split in ("val", "test"):
        scene = report[split]["full_scene"]
        missing = report[split]["missing_cell_additions"]
        for key in ("iou", "iou_0p2m"):
            row[f"{split}_faulty_{key}"] = scene["faulty"][key]
            row[f"{split}_completed_{key}"] = scene["completed"][key]
            row[f"{split}_gain_{key}_pp"] = 100 * (
                scene["completed"][key] - scene["faulty"][key])
            row[f"{split}_missing_{key}"] = missing[key]
    return row


def rows(output_root: Path, reference: Path) -> tuple[list[dict], list[str]]:
    completed = []
    pending = []
    if reference.is_file():
        row = _row(reference, "pointnet2", "minkowski")
        row["run"] = "completed SpConv reference"
        completed.append(row)
    for radar, lidar in CONDITIONING:
        name = f"{radar}_{lidar}"
        path = output_root / name / "selected_val_test.json"
        if path.is_file():
            row = _row(path, radar, lidar)
            row["run"] = name
            completed.append(row)
        else:
            pending.append(name)
    return completed, pending


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    completed, pending = rows(args.output_root, args.reference)
    if completed:
        path = args.output_root / "spconv_encoder_combinations.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(completed[0]))
            writer.writeheader()
            writer.writerows(completed)
        for row in completed:
            print(f"{row['run']}: epoch {row['epoch']}, threshold "
                  f"{row['threshold']:.3f}; validation exact IoU "
                  f"{row['val_completed_iou']:.2%} "
                  f"({row['val_gain_iou_pp']:+.2f} pp), test exact IoU "
                  f"{row['test_completed_iou']:.2%} "
                  f"({row['test_gain_iou_pp']:+.2f} pp), test IoU@0.2 m "
                  f"{row['test_completed_iou_0p2m']:.2%}")
        print(f"Report: {path}")
    if pending:
        print("Pending configurations: " + ", ".join(pending))


if __name__ == "__main__":
    main()
