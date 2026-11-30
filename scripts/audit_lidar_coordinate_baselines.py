"""Checkpoint-free clean-LiDAR coordinate-support baselines on official VoD splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from models.lidar_minkowski_ae_data import CleanVoxelFrames
from models.radar_lidar_stage2.sparse_geometry import GRID
from scripts.audit_autoencoder_reference import aggregate, counts


OFFSETS = np.asarray([[x, y, z] for x in range(2) for y in range(2)
                      for z in range(2)], dtype=np.int32)


def evaluate(vod_root: Path, cache_root: Path, *, split: str,
             limit: int, seed: int) -> dict:
    data = CleanVoxelFrames(vod_root, split, cache_root=cache_root)
    rng = np.random.default_rng(seed)
    names = ("input_voxels", "all_children_of_clean_parents",
             "drop_30pct_parents_all_children", "shift_parents_all_children")
    results = {name: [] for name in names}
    details = []
    for i in range(min(limit or len(data), len(data))):
        record = data[i]
        target = record["cells"]
        parents = np.unique((target // 2) * 2, axis=0)
        children = (parents[:, None, :] + OFFSETS[None]).reshape(-1, 3)
        keep = rng.random(len(parents)) >= 0.3
        dropped_children = (parents[keep, None, :] + OFFSETS[None]).reshape(-1, 3)
        shifted = parents.copy()
        shifted[:, 0] = (shifted[:, 0] + 2) % GRID.shape_zyx[2]
        shifted_children = (shifted[:, None, :] + OFFSETS[None]).reshape(-1, 3)
        for name, predicted in zip(names, (target, children,
                                           dropped_children, shifted_children)):
            results[name].append(counts(predicted, target))
        details.append({"frame_id": record["frame_id"],
                        "target_voxels": len(target), "parent_sites": len(parents),
                        "all_children": len(children)})
    return {"split": split, "seed": seed, "frames": len(details),
            "grid_minimum_xyz": GRID.minimum_xyz, "grid_voxel_xyz": GRID.voxel_xyz,
            "frame_stats": details,
            "scenarios": {name: aggregate(rows) for name, rows in results.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vod-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--seed", type=int, default=3103)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.vod_root, args.cache_root, split=args.split,
                      limit=args.limit, seed=args.seed)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name, row in result["scenarios"].items():
        print(f"{name}: IoU={row['iou']:.4f}, TP={row['tp']}, FP={row['fp']}, FN={row['fn']}")
    print(f"Report: {args.output_json}")


if __name__ == "__main__":
    main()
