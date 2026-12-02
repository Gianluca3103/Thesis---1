"""Choose transformer/SSM widths closest to the fixed Minkowski capacity."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

from models.radar_lidar_stage2.benchmark_backbones import (
    ARCHITECTURES, build_backbone,
)


WIDTHS = (64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 240,
          256, 288, 320, 384, 448, 512)


def count(model) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline = count(build_backbone("minkowski_unet"))
    report = {}
    for architecture in ARCHITECTURES:
        if architecture in ("minkowski_unet", "spconv_unet"):
            candidates = [(None, count(build_backbone(architecture)))]
        else:
            candidates = []
            for width in WIDTHS:
                model = build_backbone(architecture, width=width)
                candidates.append((width, count(model)))
                del model
                gc.collect()
        width, parameters = min(candidates, key=lambda item: abs(item[1] - baseline))
        report[architecture] = {
            "width": width, "parameters": parameters,
            "baseline_parameters": baseline,
            "capacity_difference_fraction": (parameters - baseline) / baseline,
            "within_ten_percent": abs(parameters - baseline) <= baseline * 0.1,
        }
    outside = [name for name, row in report.items()
               if not row["within_ten_percent"]]
    if outside:
        raise ValueError(f"Architectures outside 10% capacity tolerance: {outside}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() and json.loads(args.output.read_text(encoding="utf-8")) != report:
        raise ValueError("Capacity choices changed after benchmark preparation")
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
