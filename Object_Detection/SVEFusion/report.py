"""Compare matched detector conditions from the 3×3 evaluation matrix."""

import argparse
import csv
from pathlib import Path

from common import MODES, json_file, read_json


def gain(clean, faulty, reconstructed):
    lost = clean - faulty
    recovered = reconstructed - faulty
    return {"clean_map": clean, "faulty_map": faulty, "reconstructed_map": reconstructed,
            "lost_map_pp": lost, "recovered_map_pp": recovered,
            "relative_improvement_pct": 100 * recovered / faulty if faulty else None,
            "lost_performance_recovered_pct": 100 * recovered / lost if lost > 0 else None}


def comparison(rows):
    values = {(r["trained"], r["input"]): r["scores"] for r in rows}
    pairs = [(mode, [(mode, condition) for condition in MODES]) for mode in MODES]
    pairs.append(("matched_training", [(mode, mode) for mode in MODES]))
    results = []
    for training, keys in pairs:
        samples = [values[key] for key in keys]
        for scope in samples[0]:
            c, f, r = (sample[scope]["3d_map"] for sample in samples)
            if None not in (c, f, r):
                results.append({"trained": training, "scope": scope, **gain(c, f, r)})
    return results


def markdown(rows, results, figures):
    def pct(value):
        return "—" if value is None else f"{value:.2f}"

    matrix = {(row["trained"], row["input"]): row for row in rows}
    lines = ["# SVEFusion matched-input evaluation", "",
             "## Entire-area 3D mAP (%)", "",
             "| Detector training input | Clean | Faulty | Reconstructed |",
             "| --- | ---: | ---: | ---: |"]
    for mode in MODES:
        scores = [matrix[mode, condition]["scores"].get("entire_area", {}).get("3d_map")
                  for condition in MODES]
        lines.append("| " + " | ".join([mode, *map(pct, scores)]) + " |")
    if not results:
        lines.extend(["", "Public test labels are unavailable locally. Each matrix cell has a benchmark prediction export."])
    else:
        lines.extend(["", "## Per-class 3D AP (%)", "",
                      "| Trained on | Evaluated on | Scope | Car | Pedestrian | Cyclist |",
                      "| --- | --- | --- | ---: | ---: | ---: |"])
        for trained in MODES:
            for condition in MODES:
                for scope in ("entire_area", "driving_corridor", "fault_region"):
                    ap = matrix[trained, condition]["scores"][scope]["3d_ap"]
                    lines.append("| " + " | ".join([trained, condition, scope, *map(pct, ap.values())]) + " |")
        lines.extend(["", "## Detection recovery", "",
                      "| Detector training input | Scope | Gain (pp) | Relative gain (%) | Lost mAP recovered (%) |",
                      "| --- | --- | ---: | ---: | ---: |"])
        for row in results:
            if not row["scope"].startswith(("distance/", "fault_type/")):
                values = [row[key] for key in ("recovered_map_pp", "relative_improvement_pct",
                                               "lost_performance_recovered_pct")]
                lines.append("| " + " | ".join([row["trained"], row["scope"], *map(pct, values)]) + " |")
    lines.extend(["", "[Full metrics CSV](matrix.csv) · [Full metrics JSON](matrix.json)"])
    if results:
        lines.append("[Recovery CSV](comparison.csv) · [Recovery JSON](comparison.json)")
    if figures:
        lines.extend(["", "## Qualitative examples", ""])
        lines.extend(f"- [{file.parent.name} · frame {file.stem}](../../figures/{file.as_posix()})"
                     for file in figures)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    args = parser.parse_args()
    root = args.output / "matrix" / args.split
    matrix = read_json(root / "matrix.json")
    results = comparison(matrix)
    json_file(root / "comparison.json", {"scores_available": bool(results), "rows": results})
    if results:
        with (root / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        for row in results:
            if row["scope"] in ("entire_area", "driving_corridor", "fault_region"):
                print(row)
    else:
        print("No labels for this split. The nine result folders contain benchmark-format predictions.")
    images = args.output / "figures"
    figures = [image.relative_to(images) for image in sorted((images / args.split).glob("*/*.png"))]
    (root / "report.md").write_text(markdown(matrix, results, figures), encoding="utf-8")
