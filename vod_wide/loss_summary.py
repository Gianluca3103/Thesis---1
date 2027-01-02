"""Join the official single-scan metrics after serial training."""
import csv
import json
from pathlib import Path
import sys


def report(suite, arms=("wbce", "bce", "wbce_offset")):
    rows = []
    for arm in arms:
        root = suite/arm
        if not (root/"comparison.csv").is_file():
            print("No final comparison for", arm)
            continue
        epoch = json.loads((root/"r2/results.json").read_text())["epoch"]
        with (root/"comparison.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row["policy"].startswith("unified_"):
                    rows.append(dict(arm=arm, epoch=epoch, **row))
    if not rows:
        raise RuntimeError("No experiment completed")
    with (suite/"comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Official L4 fault area | best EMA | inner validation thresholds")
    for row in rows:
        if row["region"] == "fault":
            print("{arm:12s} ep{epoch:02d} {policy:20s}".format(**row),
                  f"@{float(row['threshold']):.3f} | IoU {float(row['iou']):.2%}",
                  f"| F@0.2 {float(row['fscore_0p2']):.2%} | Chamfer {row['chamfer_m']} m")


if __name__ == "__main__":
    report(Path(sys.argv[1]))
