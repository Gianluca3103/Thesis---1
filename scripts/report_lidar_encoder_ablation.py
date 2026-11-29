"""Summarize the matched LiDAR encoder evaluation after both runs finish."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _percent(value: float | None) -> str:
    return f"{100 * value:.2f}%" if value is not None else "n/a"


def _row(report: dict, split: str) -> dict:
    values = report[split]
    tolerant = values["tolerant_0p2m"]
    measure = "completed" if split.startswith("masked") else "decoded"
    return {
        "model": report["variant"], "split": split.replace("_", " "),
        "epoch": report["checkpoint_epoch"],
        "threshold": report["selected_threshold"],
        "parameters": report["trainable_parameters"],
        "frames": values["frames"],
        "mask_fraction": values["effective_mask_fraction"],
        "baseline_iou": values["baseline"]["iou"],
        "reconstruction_iou": values[measure]["iou"],
        "reconstruction_iou_0p2m": tolerant[measure]["iou_at_0_2m"],
        "reconstruction_f1": values[measure]["f1"],
        "reconstruction_f1_0p2m": tolerant[measure]["f1_at_0_2m"],
        "missing_cell_iou": (values["additions"]["iou"]
                             if split.startswith("masked") else None),
        "candidate_recall_ceiling": values["candidate_recall_ceiling"],
        "chamfer_squared_m2": values[measure + "_mean_chamfer_squared_m2"],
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
            for split in ("masked_validation", "masked_test",
                          "clean_validation", "clean_test")]
    for split in ("masked_validation", "masked_test", "clean_validation", "clean_test"):
        selected = [report[split] for report in reports]
        if selected[0]["frames"] != selected[1]["frames"]:
            raise ValueError(f"Models scored different frame counts for {split}")
        if selected[0]["baseline"] != selected[1]["baseline"]:
            raise ValueError(f"Models used different observed LiDAR input for {split}")
    header = ("| Model | Split | Epoch | Threshold | Exact IoU | IoU@0.2m | "
              "Exact F1 | F1@0.2m | Missing-cell IoU | Chamfer m² |")
    divider = "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = ["# LiDAR encoder comparison", "",
             "Both encoders used the same frozen Minkowski decoder and VoD split. "
             "Thresholds were selected on validation completed exact IoU. "
             "Masked rows score observed input union decoded predictions. Clean rows "
             "score decoded predictions alone. Masked tests retain at least one "
             "observed voxel per stride-2 block; they measure within-block "
             "recovery, not whole-block completion.", "",
             header, divider]
    for row in rows:
        lines.append("| {model} | {split} | {epoch} | {threshold:.2f} | {iou} | "
                     "{iou2} | {f1} | {f12} | {missing} | {chamfer} |".format(
            **row, iou=_percent(row["reconstruction_iou"]),
            iou2=_percent(row["reconstruction_iou_0p2m"]),
            f1=_percent(row["reconstruction_f1"]),
            f12=_percent(row["reconstruction_f1_0p2m"]),
            missing=_percent(row["missing_cell_iou"]),
            chamfer=(f'{row["chamfer_squared_m2"]:.5f}'
                     if row["chamfer_squared_m2"] is not None else "n/a")))
    lines += ["", "The masked baseline exact IoU is " +
              _percent(rows[0]["baseline_iou"]) +
              " on validation and " + _percent(rows[1]["baseline_iou"]) +
              " on test. The clean-input rows test decoder reconstruction fidelity; "
              "the masked scores test recovery from observed LiDAR alone.", ""]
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
