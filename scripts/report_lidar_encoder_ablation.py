"""Compare clean-LiDAR reconstruction from PointNet++ and VoxelNet encoders."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _percent(value: float | None) -> str:
    return f"{100 * value:.2f}%" if value is not None else "n/a"


def _row(report: dict, split: str) -> dict:
    values = report[split]
    tolerant = values["tolerant_0p2m"]
    decoded = values["decoded"]
    return {
        "model": report["variant"], "split": split,
        "epoch": report["checkpoint_epoch"],
        "threshold": report["selected_threshold"],
        "parameters": report["trainable_parameters"],
        "frames": values["frames"],
        "input_cells": values["mean_input_cells"],
        "target_cells": values["mean_target_cells"],
        "exact_iou": decoded["iou"],
        "iou_0p2m": tolerant["iou_at_0_2m"],
        "exact_f1": decoded["f1"],
        "f1_0p2m": tolerant["f1_at_0_2m"],
        "chamfer_squared_m2": values["mean_chamfer_squared_m2"],
    }


def compare(root: Path) -> tuple[list[dict], str]:
    reports = []
    for variant in ("pointnetpp", "voxelnet"):
        path = root / variant / "evaluation.json"
        if not path.is_file():
            raise FileNotFoundError(f"Run both model evaluations first: {path}")
        reports.append(json.loads(path.read_text(encoding="utf-8")))
    if reports[0]["decoder_sha256"] != reports[1]["decoder_sha256"]:
        raise ValueError("Models used different frozen LiDAR decoders")
    rows = [_row(report, split) for report in reports
            for split in ("validation", "test")]
    for split in ("validation", "test"):
        left, right = (report[split] for report in reports)
        if any(abs(report[split]["mean_input_cells"] - report[split]["mean_target_cells"]) > 1e-9
               for report in reports):
            raise ValueError(f"Incomplete clean LiDAR input was used for {split}")
        if (left["frames"] != right["frames"] or
                left["decoded"]["target"] != right["decoded"]["target"]):
            raise ValueError(f"Models scored different clean LiDAR frames for {split}")
    lines = ["# Clean LiDAR encoder comparison", "",
             "The complete clean LiDAR voxel cloud is both input and target. "
             "Scores use decoder predictions alone. Both encoders use the same "
             "frozen Minkowski decoder; each threshold is selected on validation "
             "exact IoU and applied unchanged to test.", "",
             "| Model | Split | Epoch | Threshold | Exact IoU | IoU@0.2m | Exact F1 | F1@0.2m | Chamfer m² |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        chamfer = (f'{row["chamfer_squared_m2"]:.5f}'
                   if row["chamfer_squared_m2"] is not None else "n/a")
        lines.append(
            f'| {row["model"]} | {row["split"]} | {row["epoch"]} | '
            f'{row["threshold"]:.2f} | {_percent(row["exact_iou"])} | '
            f'{_percent(row["iou_0p2m"])} | {_percent(row["exact_f1"])} | '
            f'{_percent(row["f1_0p2m"])} | {chamfer} |')
    lines.append("")
    return rows, "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    rows, markdown = compare(args.output_root)
    (args.output_root / "comparison.json").write_text(
        json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    (args.output_root / "comparison.md").write_text(markdown, encoding="utf-8")
    print(markdown, flush=True)


if __name__ == "__main__":
    main()
