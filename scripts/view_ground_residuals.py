"""Build a self-contained, offline viewer from the saved ground residual audit."""

import argparse
import base64
import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import torch

from models.radar_lidar_stage2.ground_range_diffusion import alpha_schedule
from models.radar_lidar_stage2.ground_range_geometry import added_points
from scripts.train_ground_lidar_completion import GroundFrames, RangeView


def parse_report(text):
    """Read the exact sections printed by audit_ground_residuals."""
    def fields(pattern, count=False):
        rows = re.findall(pattern, text)
        if len(rows) != 1:
            raise ValueError(f"Expected one complete audit. Missing or repeated section {pattern[:24]!r}")
        return [int(x.replace(",", "")) if count else float(x) for x in rows[0]]

    frames = fields(r"Labelled frames ([\d,]+)/([\d,]+)", True)
    voxels = fields(r"Missing ground voxels ([\d,]+) \| matched by ray ([\d,]+) \| trainable ([\d,]+)", True)
    rays = fields(r"Candidate rays ([\d,]+) \| matched ([\d,]+) \| within range and offset limits ([\d,]+)", True)
    summaries = re.findall(
        r"n=([\d,]+)\s+Signed mean ([+\-.\d]+) m \| MAE ([.\d]+) m \| RMSE ([.\d]+) m\s+"
        r"Absolute error in metres \| median ([.\d]+) \| p90 ([.\d]+) \| p95 ([.\d]+) "
        r"\| p99 ([.\d]+) \| max ([.\d]+)", text)
    if len(summaries) != 2 or [int(row[0].replace(",", "")) for row in summaries] != [rays[1], voxels[2]]:
        raise ValueError("Expected complete raw and positive statistics with nonzero matches")
    limit = re.search(r"Outside \+/-([\d.]+) m: ([\d,]+) rays", text)
    if limit is None:
        raise ValueError("Missing range limit")
    normalized = fields(r"Normalized mean absolute residual ([.\d]+) \(positive targets\) \| ([.\d]+) ")
    return dict(frames=frames, voxels=voxels, rays=rays, normalized=normalized,
                scale=float(limit[1]), outside=int(limit[2].replace(",", "")),
                stats=[[float(x) for x in row[1:]] for row in summaries])


def schedule():
    # The forward distribution evaluated at the 16 inference indices.
    alpha = alpha_schedule(torch.device("cpu"))
    indices = torch.linspace(len(alpha) - 1, 0, 16).round().long()
    return [[int(i), float(alpha[i].sqrt()), float((1 - alpha[i]).sqrt())] for i in indices]


def pack_xyz(xyz):
    """Keep the original point precision without serializing millions of decimal strings."""
    return base64.b64encode(np.ascontiguousarray(xyz, dtype="<f4").tobytes()).decode("ascii")


def examples(cache, view, count, expected):
    config = SimpleNamespace(data_cache_root=cache / "fixed_frames",
                             faulty_root=cache / "partial_loss_faults",
                             fault_region_root=cache / "fault_regions", seed=3103)
    dataset = GroundFrames(config, "val", view, limit=None)
    if len(dataset) != expected:
        raise ValueError("Validation frame count differs from the report")
    result = []
    for index in np.linspace(0, len(dataset) - 1, min(len(dataset), count), dtype=int):
        row = dataset[index]
        mask = row["positive"]
        if not mask.any():
            continue
        prior = row["prior"][mask].astype(np.float64)
        residual = row["residual"][mask].astype(np.float64) * view.residual_scale
        rays = dataset.directions[mask]
        # The clean range is the projection onto the ray. The 3-D point also includes an offset.
        clean_xyz = rays * (prior + residual)[:, None] + row["offset"][:, mask].T
        values = np.column_stack((prior, residual, rays * prior[:, None], clean_xyz))
        # Match the evaluation baseline, including its fault margins and voxel deduplication.
        additions = added_points(row["prior"], np.zeros_like(dataset.directions), row["prior"],
                                 row["candidate"], dataset.directions, row["faulty"], row["region"])
        candidates = dataset.directions[row["candidate"]] * row["prior"][row["candidate"], None]
        payload = torch.load(dataset.fixed / f"{row['frame_id']}.pt",
                             map_location="cpu", weights_only=True)
        clean = payload["points"][:, :3].float().numpy()
        result.append(dict(id=row["frame_id"], points=values.round(6).tolist(),
                           clean=pack_xyz(clean), faulty=pack_xyz(row["faulty"]),
                           ransac=pack_xyz(additions),
                           candidates=pack_xyz(candidates)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--examples", type=int, default=12)
    args = parser.parse_args()
    path = args.base / "ransac_residual_audit.txt"
    if not path.is_file():
        parser.error(f"Cannot find {path}. Run the validation residual audit first.")
    try:
        data = parse_report(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        parser.error(f"{path}: {exc}")
    data.update(schedule=schedule(), examples=[])
    if args.examples > 0:
        try:
            view = RangeView()
            if view.residual_scale != data["scale"]:
                raise ValueError("Range scale differs from the audit")
            data["examples"] = examples(args.base / "Cache", view, args.examples, data["frames"][1])
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            print(f"Skipping individual validation frames. {exc}")
    template = Path(__file__).with_name("ground_residual_viewer.html").read_text(encoding="utf-8")
    script = Path(__file__).with_name("ground_point_cloud.js").read_text(encoding="utf-8")
    template = template.replace("__POINT_CLOUD_SCRIPT__", script)
    page = template.replace("__REPORT__", json.dumps(data, allow_nan=False, separators=(",", ":")))
    out = path.with_suffix(".html")
    out.write_text(page, encoding="utf-8")
    print(f"Raw MAE {data['stats'][0][1]:.5f} m | Positive MAE {data['stats'][1][1]:.5f} m")
    print(f"{len(data['examples'])} example frames. Open {out.as_uri()}")


if __name__ == "__main__":
    main()
