"""Convert the ROS HDL-64E S3 beam angles to a TULIP reference grid."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import yaml


def convert(raw, source, columns):
    calibration = yaml.safe_load(raw)
    if not isinstance(calibration, dict) or calibration.get("num_lasers") != 64:
        raise ValueError("Expected an HDL-64E S3 calibration with 64 beams")
    lasers = calibration["lasers"]
    ids = [laser["laser_id"] for laser in lasers]
    if any(type(beam) is not int for beam in ids) or sorted(ids) != list(range(64)):
        raise ValueError("Expected one calibration entry per laser ID from 0 to 63")
    rows = sorted((float(laser["vert_correction"]), float(laser["rot_correction"]), laser["laser_id"])
                  for laser in lasers)
    elevations, corrections, beam_ids = map(list, zip(*rows))
    if (any(not math.isfinite(angle) or abs(angle) >= math.pi / 2 for angle in elevations)
            or any(not math.isfinite(angle) or abs(angle) >= math.pi for angle in corrections)
            or any(a >= b for a, b in zip(elevations, elevations[1:]))):
        raise ValueError("Expected finite rot_correction angles and distinct vert_correction angles in radians")
    # ROS computes XY using raw_angle - correction, then outputs (y, -x).
    # In the output frame the yaw correction is therefore positive.
    return {
        "geometry_mode": "reference_sensor_approximate",
        "calibration_source": source,
        "calibration_sha256": hashlib.sha256(raw).hexdigest(),
        "beam_elevations_rad": elevations,
        "beam_azimuth_corrections_rad": corrections,
        "beam_laser_ids": beam_ids,
        "azimuth_bins": columns,
        "azimuth_sampling": "uniform_experiment_grid",
        "azimuth_span_rad": math.tau,
        "azimuth_offset_rad": -math.pi,
        "origin_xyz_m": [0.0, 0.0, 0.0],
        "min_range_m": 0.5,
        "max_range_m": 120.0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", required=True, help="Calibration URL recorded in the output")
    parser.add_argument("--azimuth-bins", type=int, default=2048)
    args = parser.parse_args()
    if args.azimuth_bins < 2:
        parser.error("--azimuth-bins must be at least 2")
    grid = convert(args.calibration.read_bytes(), args.source, args.azimuth_bins)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(grid, indent=2) + "\n", encoding="utf-8")
    print(f"ROS reference grid: 64 × {args.azimuth_bins} → {args.output}")


if __name__ == "__main__":
    main()
