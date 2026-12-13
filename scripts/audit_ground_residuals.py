"""Measure clean minus RANSAC range before diffusion, using the ground trainer's cache."""

import argparse
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

from scripts.train_ground_lidar_completion import GroundFrames, RangeView


class ResidualFrames(GroundFrames):
    def __getitem__(self, index):
        audit = {}
        row = self.load_frame(index, audit=audit)
        if not row["labelled"]:
            return None
        positive = row["residual"][row["positive"]]
        return {**audit, "reference": len(row["reference"]),
                "positive_m": positive * self.view.residual_scale,
                "candidates": int(row["candidate"].sum())}


def describe(name, values):
    print(f"\n{name}  n={len(values):,}")
    if not len(values):
        return
    r = np.asarray(values, dtype=np.float64)
    if not np.isfinite(r).all():
        raise ValueError(f"Nonfinite range residuals in {name}")
    absolute = np.abs(r)
    median, p90, p95, p99 = np.percentile(absolute, [50, 90, 95, 99])
    print(f"  Signed mean {r.mean():+.5f} m | MAE {absolute.mean():.5f} m | "
          f"RMSE {np.sqrt(np.mean(r**2)):.5f} m")
    print(f"  Absolute error in metres | median {median:.5f} | p90 {p90:.5f} | "
          f"p95 {p95:.5f} | p99 {p99:.5f} | max {absolute.max():.5f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=3103)
    args = parser.parse_args()
    args.data_cache_root = args.cache / "fixed_frames"
    args.faulty_root = args.cache / "partial_loss_faults"
    args.fault_region_root = args.cache / "fault_regions"
    view = RangeView()
    frames = ResidualFrames(args, args.split, view, limit=None)
    loader = DataLoader(frames, batch_size=None, num_workers=args.workers)
    rows = [r for r in tqdm(loader, desc=f"RANSAC {args.split}", unit="frame") if r is not None]
    if not rows:
        raise SystemExit("No frames with a clean ground plane")
    raw = np.concatenate([r["raw_m"] for r in rows])
    pos = np.concatenate([r["positive_m"] for r in rows])
    matched = sum(r["matched_voxels"] for r in rows)
    reference = sum(r["reference"] for r in rows)
    candidates = sum(r["candidates"] for r in rows)
    reachable = sum(r["reachable"] for r in rows)
    print(f"Labelled frames {len(rows):,}/{len(frames):,}")
    print(f"Missing ground voxels {reference:,} | matched by ray {matched:,} | "
          f"trainable {len(pos):,}")
    print(f"Candidate rays {candidates:,} | matched {len(raw):,} | "
          f"within range and offset limits {reachable:,}")
    describe("Raw matched rays before limits and voxel deduplication", raw)
    print(f"  Outside +/-{view.residual_scale:g} m: "
          f"{np.count_nonzero(np.abs(raw) > view.residual_scale):,} rays")
    describe("Positive targets before adding noise", pos)
    if len(pos):
        normalized = pos.astype(np.float64) / view.residual_scale
        print(f"  Normalized mean absolute residual {np.abs(normalized).mean():.6f} "
              f"(positive targets) | {np.abs(normalized).sum()/candidates:.6f} "
              "(all candidate rays including zero targets)")


if __name__ == "__main__":
    main()
