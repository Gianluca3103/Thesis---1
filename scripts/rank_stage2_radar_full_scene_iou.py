"""Rank cached radar thresholds by exact full-scene validation IoU."""

import argparse
from fractions import Fraction
import json
from pathlib import Path


def baseline_counts(report: dict, *, allow_other_epochs: bool = False) -> tuple[int, int]:
    counts = set()
    for model in report["models"].values():
        if "comparison" not in model:
            continue
        history_path = Path(model["checkpoint"]).with_name("history.jsonl")
        if not history_path.is_file():
            continue
        expected_targets = model["comparison"]["exact_sweep"][0]["eligible_target"]
        lines = history_path.read_text(encoding="utf-8").splitlines()
        for index, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                if index == len(lines) - 1:
                    break  # Training can be interrupted while writing its final line.
                raise
            if not allow_other_epochs and record["epoch"] != model["epoch"]:
                continue
            scored = record["reconstruction"]
            if scored is None or scored["split"] != "val":
                continue
            faulty = scored["full_scene"]["faulty"]
            if (faulty["frames"] != report["frames"] or
                    scored["missing_cell_additions"]["eligible_target"] != expected_targets):
                continue
            tp = faulty["exact_tp"]
            counts.add((tp, faulty["eligible_target"] + faulty["predicted"] - tp))
    if not counts:
        raise ValueError("No matching validation counts in the compared runs' history.jsonl files")
    if len(counts) != 1:
        raise ValueError("The reported runs disagree on the faulty-LiDAR validation baseline")
    tp, union = counts.pop()
    if not 0 <= tp <= union or not union:
        raise ValueError("Invalid faulty-LiDAR intersection or union")
    return tp, union


def best_threshold(rows: list[dict], baseline_tp: int, baseline_union: int) -> tuple[dict, Fraction]:
    def iou(row):
        # A true addition is already in the clean reference's side of the
        # union. Only false additions make that union larger.
        return Fraction(baseline_tp + row["exact_tp"], baseline_union + row["false_positive"])

    no_additions = {"threshold": None, "exact_tp": 0, "false_positive": 0}
    best = max([no_additions, *rows], key=lambda row: (iou(row), -row["false_positive"]))
    return best, iou(best)


def make_table(report: dict) -> str:
    tp, union = baseline_counts(report)
    baseline = Fraction(tp, union)
    lines = [
        f'# Best full-scene exact IoU ({report["frames"]:,} validation frames)',
        "",
        f'Faulty-LiDAR baseline **{float(baseline):.2%}** ({tp:,} intersection / {union:,} union). '
        "Thresholds come from the saved radar sweeps, with additions confined to the radar gate.",
        "",
        "| Model | Epoch | Steps | Best threshold | Full-scene IoU | Gain (pp) | Added TP | Added FP |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    scored = []
    missing = []
    for name, run in report["models"].items():
        if "comparison" not in run:
            missing.append(f'| {name} | — | — | {run.get("status", "Sweep missing")} | — | — | — | — |')
            continue
        row, completed_iou = best_threshold(run["comparison"]["exact_sweep"], tp, union)
        threshold = "No additions" if row["threshold"] is None else f'{row["threshold"]:g}'
        gain = float(completed_iou - baseline) * 100
        scored.append((completed_iou,
                       f'| {name} | {run["epoch"]} | {run["steps"]} | {threshold} | '
                       f'{float(completed_iou):.2%} | {gain:+.2f} | '
                       f'{row["exact_tp"]:,} | {row["false_positive"]:,} |'))
    lines.extend(line for _, line in sorted(scored, key=lambda score: score[0], reverse=True))
    lines.extend(missing)
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Cached threshold_comparison.json")
    args = parser.parse_args()
    try:
        table = make_table(json.loads(args.report.read_text(encoding="utf-8")))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    output = args.report.with_name("best_full_scene_iou.md")
    output.write_text(table, encoding="utf-8")
    print(table)
    print(f"Table: {output}")


if __name__ == "__main__":
    main()
