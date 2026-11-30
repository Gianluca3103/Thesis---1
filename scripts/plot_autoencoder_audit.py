"""Plot the held-out radar latent-feature corruption sweep from audit JSONs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in args.reports]
    keys = [(r["checkpoint_sha256"], tuple(r["frame_ids"])) for r in reports]
    if len(set(keys)) != 1:
        raise ValueError("Compare only the same checkpoint and held-out frames")
    percentages = [0, 10, 25, 50, 75, 100]
    curves = np.asarray([[r["scenarios"]["trained" if p == 0 else
                              f"corrupt_{p}pct"]["iou"] * 100 for p in percentages]
                         for r in reports])
    fig, axis = plt.subplots(figsize=(7, 4))
    for r, curve in zip(reports, curves):
        axis.plot(percentages, curve, alpha=0.4, linewidth=1.2,
                  label=f"seed {r['seed']}")
    axis.plot(percentages, curves.mean(0), color="black", linewidth=2,
              marker="o", label="mean")
    axis.set(xlabel="Learned feature values replaced with matched Gaussian noise (%)",
             ylabel="Independent exact voxel IoU (%)",
             title=f"Radar PointNet++ latent ablation ({len(keys[0][1])} validation frames)")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    print(args.output)


if __name__ == "__main__":
    main()
