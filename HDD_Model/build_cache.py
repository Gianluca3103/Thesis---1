"""Build the HDD training cache directly from a filtered FZI-AURA release."""

import argparse
import hashlib
import io
import json
import shutil
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from fzi_aura import FZIAURADataset, FZIAURAFrame
from fzi_aura.geometry import transform_points
from fzi_aura.pointcloud import _dtype_for, read_pcd_binary
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp
from tqdm import tqdm

from models.radar_lidar_crossmodal_v1.radar_pruner import SHAPE, unique_radar_voxel_centers
from models.radar_lidar_stage2.fault_only_gate import fault_only_coordinates
from models.radar_lidar_stage2.fault_region import partial_azimuth_region
from models.radar_lidar_stage2.ground_range_geometry import clean_ground_mask
from models.radar_lidar_stage2.mild_fault_data import PARTIAL_ONLY_TYPES, balanced_fault_assignment, frame_seed
from models.radar_lidar_stage2.sparse_geometry import GRID
from scripts.pointnetpp_stage2_radar_data import filter_and_crop

from .shards import SceneWriter, pack_record, write_json


LIDARS = ("top_left", "top_right", "aeva_front_center", "aeva_front_left", "aeva_front_right",
          "aeva_rear_center", "aeva_side_left", "aeva_side_right")
LIDAR_FAMILIES = {
    "aeva": LIDARS[2:],
    "os64": ("front_left", "front_right", "rear_left", "rear_right"),
}
RADARS = (("front_left", "front_right"), ("rear_center",))
SWEEPS, MIN_VOXELS, RADIUS = 20, 6, 1.6
SPLITS = ("train", "val", "test")
LOW, HIGH = np.array(GRID.minimum_xyz), np.array(GRID.maximum_xyz)
VOXEL = np.array(GRID.voxel_xyz)
FULL_GRID = np.ones(SHAPE, dtype=bool)
REAR = np.array([-1, -1, 1], dtype=np.float32)
ORIENTATIONS = (np.ones(3, dtype=np.float32), REAR)
# ARS 548 RDI output azimuth and the nominal elevation envelope below 100 m.
RADAR_COVERAGE = {"azimuth_deg": 50, "elevation_deg": 14, "near_m": 0.2, "far_m": 301}


def stamp(path):
    seconds, nanos = path.stem.split("_")
    return int(seconds) * 10**9 + int(nanos)


class RadarHistory:
    def __init__(self, scene, frames):
        poses = np.stack([frame.load_ego_pose() for frame in frames])
        stamps = np.array([frame.timestamp_ns for frame in frames], dtype=np.int64)
        relative = (stamps - stamps[0]) / 1e9
        interpolate = Slerp(relative, Rotation.from_matrix(poses[:, :3, :3]))
        calibration = frames[0].calibration()
        self.poses, self.stamps, self.streams = poses, stamps, {}
        for sensor in (*RADARS[0], *RADARS[1]):
            paths = sorted((scene.path / "radar" / sensor).glob("*.pcd"), key=stamp)
            paths = [path for path in paths if stamps[0] <= stamp(path) <= stamps[-1]]
            if not paths:
                raise FileNotFoundError(f"{scene.scene_id}: missing radar stream {sensor}")
            times = np.array([stamp(path) for path in paths], dtype=np.int64)
            offsets = (times - stamps[0]) / 1e9
            transform = np.repeat(np.eye(4)[None], len(times), axis=0)
            transform[:, :3, :3] = interpolate(offsets).as_matrix()
            transform[:, :3, 3] = np.column_stack([
                np.interp(offsets, relative, axis) for axis in poses[:, :3, 3].T
            ])
            odom_from_radar = transform @ calibration.base_from_sensor(f"radar/{sensor}")
            clouds = []
            for path, sweep_pose in zip(paths, odom_from_radar):
                points = read_pcd_binary(path, fields=("x", "y", "z", "rcs"))
                xyz = transform_points(points.xyz, sweep_pose)
                rcs = points.fields["rcs"].reshape(-1)
                valid = np.isfinite(xyz).all(axis=1) & np.isfinite(rcs)
                clouds.append((xyz[valid], rcs[valid]))
            self.streams[sensor] = times, clouds

    def at(self, frame_index, sensors, shift, orientation):
        target_from_odom = np.linalg.inv(self.poses[frame_index])
        parts = []
        for sensor in sensors:
            times, clouds = self.streams[sensor]
            stop = int(np.searchsorted(times, self.stamps[frame_index], side="right"))
            if stop < SWEEPS:
                return None
            for index in range(stop - SWEEPS, stop):
                odom, rcs = clouds[index]
                coords = (transform_points(odom, target_from_odom) - shift) * orientation
                rows = np.zeros((len(rcs), 7), dtype=np.float32)
                rows[:, :3], rows[:, 3], rows[:, 6] = coords, rcs, index - (stop - 1)
                # This release has no radial velocity field. Leave both Doppler channels zero.
                parts.append(rows)
        return np.concatenate(parts)


def kept_points(clean, fraction, seed):
    """The existing sector injector's retention mask, stored instead of duplicate XYZ."""
    count = len(clean)
    removed = min(int(np.floor(fraction * count + 0.5)), count // 2)
    order = np.argsort(np.arctan2(clean[:, 1], clean[:, 0]), kind="stable")
    start = int(np.random.default_rng(seed).integers(count))
    keep = np.ones(count, dtype=bool)
    keep[order[(start + np.arange(removed)) % count]] = False
    return keep


def gate_coordinates(radar, region, footprint=FULL_GRID):
    """Query exactly the sector-interior sites instead of scoring the whole grid."""
    candidates = fault_only_coordinates(footprint, region).numpy()
    centers = unique_radar_voxel_centers(radar[:, :3])
    if len(centers) < MIN_VOXELS:
        return candidates[:0]
    xyz = LOW + (candidates[:, ::-1] + .5) * VOXEL
    nearest = cKDTree(centers).query(xyz, k=[MIN_VOXELS], distance_upper_bound=RADIUS + 1e-9)
    return candidates[nearest[0][:, 0] <= RADIUS + 1e-9]


def protect_boxes(ground, clean_base, boxes):
    for box in boxes:
        indices = np.flatnonzero(ground)
        if not len(indices):
            break
        points = clean_base[indices] - box.center
        rotation = Rotation.from_quat(box.rotation_xyzw)
        inside = (np.abs(rotation.inv().apply(points)) <= box.size_lwh / 2).all(axis=1)
        ground[indices[inside]] = False


def keyframes(scene):
    return [(index, frame) for index, frame in enumerate(scene)
            if frame.is_keyframe and frame.has_boxes_3d]


def radar_coverage(points, sensor_from_base):
    """Keep points in the union of the calibrated radar frustums for this view."""
    azimuth = np.tan(np.deg2rad(RADAR_COVERAGE["azimuth_deg"]))
    elevation = np.tan(np.deg2rad(RADAR_COVERAGE["elevation_deg"]))
    included = np.zeros(len(points), dtype=bool)
    for matrix in sensor_from_base:
        x, y, z = transform_points(points, matrix).T
        horizontal = np.hypot(x, y)
        distance = np.hypot(horizontal, z)
        included |= ((x > 0) & (np.abs(y) <= azimuth * x)
                     & (np.abs(z) <= elevation * horizontal)
                     & (distance >= RADAR_COVERAGE["near_m"]) & (distance <= RADAR_COVERAGE["far_m"]))
    return included


def frame_id(scene_index, index, side):
    return str(10000 * scene_index + 2 * index + side)


def load_lidar_xyz(frame, sensor):
    original = frame.lidar_path(sensor)
    stored = original.with_suffix(original.suffix + ".zst")
    if not stored.is_file():
        return frame.lidar_points_in_frame(sensor)
    from pyarrow import CompressedInputStream

    with CompressedInputStream(str(stored), "zstd") as stream:
        raw = stream.read()
    header = io.BytesIO(raw)
    columns = {}
    for line in header:
        parts = line.decode("ascii", errors="replace").split()
        if not parts or parts[0].startswith("#"):
            continue
        columns[parts[0].upper()] = parts[1:]
        if "DATA" in columns:
            break
    names = columns.get("FIELDS", [])
    types = columns.get("TYPE", [])
    sizes = columns.get("SIZE", [])
    if (columns.get("DATA") != ["binary"] or columns.get("HEIGHT", ["1"]) != ["1"]
            or not len(names) == len(types) == len(sizes) or not {"x", "y", "z"}.issubset(names)
            or columns.get("COUNT", ["1"] * len(names)) != ["1"] * len(names)):
        raise ValueError(f"Unsupported PCD layout in {stored}")
    dtype = np.dtype([(name, _dtype_for(kind, int(size))) for name, kind, size in zip(names, types, sizes)])
    points = np.frombuffer(raw, dtype=dtype, count=int(columns["POINTS"][0]), offset=header.tell())
    xyz = np.column_stack([points[axis] for axis in ("x", "y", "z")])
    return transform_points(xyz, frame.calibration().base_from_sensor(f"lidar/{sensor}"))


def load_lidar_scene(frames, shift, lidar_ids, *, allow_partial):
    available = {index: set(frame.available_lidars()).intersection(lidar_ids)
                 for index, frame in enumerate(frames) if frame.is_keyframe and frame.has_boxes_3d}
    by_frame = {index: [] for index, sensors in available.items()
                if sensors and (allow_partial or len(sensors) == len(lidar_ids))}
    extent = np.array([HIGH[0], HIGH[1], max(abs(LOW[2]), abs(HIGH[2]))])
    for sensor in lidar_ids:
        for index in by_frame:
            if sensor not in available[index]:
                continue
            xyz = load_lidar_xyz(frames[index], sensor)
            # Keep both view boxes in memory with room for float32 boundary rounding.
            inside = (np.abs(xyz - shift) <= extent + 1e-4).all(axis=1)
            by_frame[index].append(xyz[inside])
    return by_frame


def build_scene(scene, index, split, faults, seed, writer, lidar_ids, *, allow_partial,
                radar_footprint=False, limit=None):
    if allow_partial and scene.metadata["counts"].get("radar_sensors", 0) != 3:
        return {"scene_missing_radar": 1}
    frames = [
        FZIAURAFrame.from_sample(sample, index=i, scene_id=scene.scene_id, scene_name=scene.name,
                                 scene_path=scene.path, scene_index=scene.index, scene=scene,
                                 availability=scene.availability)
        for i, sample in enumerate(scene.load_samples())
    ]
    calibration = frames[0].calibration()
    common = set(calibration.sensor_ids("lidar"))
    if not common.intersection(lidar_ids):
        return {"scene_missing_lidar": 1}
    history = RadarHistory(scene, frames)
    height_sensors = [name for name in LIDARS[:2] if name in common]
    if not height_sensors:
        height_sensors = [name for name in lidar_ids if name in common]
    if not height_sensors:
        return {"scene_missing_lidar": 1}
    shift = np.array([0, 0, np.mean([calibration.base_from_sensor(f"lidar/{name}")[2, 3]
                                   for name in height_sensors])])
    sensor_transforms = [
        [np.linalg.inv(calibration.base_from_sensor(f"radar/{name}")) for name in group]
        for group in RADARS
    ] if radar_footprint else None
    footprints = [FULL_GRID] * len(RADARS)
    if radar_footprint:
        centers = LOW + (np.indices(SHAPE).reshape(3, -1).T[:, ::-1] + .5) * VOXEL
        footprints = [
            radar_coverage(centers * orientation + shift, transforms).reshape(SHAPE)
            for orientation, transforms in zip(ORIENTATIONS, sensor_transforms)
        ]
    lidar_by_frame = load_lidar_scene(frames, shift, lidar_ids, allow_partial=allow_partial)
    counts = Counter()
    for time_index, frame in enumerate(frames):
        if not frame.is_keyframe or not frame.has_boxes_3d:
            continue
        if time_index not in lidar_by_frame:
            counts["missing_lidar"] += len(RADARS)
            continue
        xyz = np.concatenate(lidar_by_frame.pop(time_index))
        boxes = frame.load_boxes(frame="base_link", strict=True)
        records = []
        for side, sensors in enumerate(RADARS):
            orientation = ORIENTATIONS[side]
            radar = history.at(time_index, sensors, shift, orientation)
            if radar is None:
                counts["radar_history"] += 1
                continue
            local = ((xyz - shift) * orientation).astype(np.float32)
            inside = ((local >= LOW) & (local < HIGH)).all(axis=1)
            if radar_footprint:
                inside[inside] = radar_coverage(xyz[inside], sensor_transforms[side])
            clean = local[inside]
            if len(clean) < 2:
                counts["empty_lidar"] += 1
                continue
            fid = frame_id(index, time_index, side)
            fault_seed = frame_seed(seed, split, fid)
            fault = faults[fid] if faults is not None else PARTIAL_ONLY_TYPES[fault_seed % len(PARTIAL_ONLY_TYPES)]
            fraction = int(fault.rsplit("_", 1)[1]) / 100
            region = partial_azimuth_region(clean, fraction, fault_seed)
            gate = gate_coordinates(radar, region, footprints[side])
            if not len(gate):
                counts["empty_gate"] += 1
                continue
            filtered = filter_and_crop(torch.from_numpy(radar), min_radar_voxels=MIN_VOXELS).numpy()
            if not len(filtered):
                counts["empty_radar"] += 1
                continue
            ground = clean_ground_mask(clean, seed=seed + int(fid))
            if ground is None:
                counts["unsupported_ground"] += 1
                continue
            protect_boxes(ground, xyz[inside], boxes)
            keep = kept_points(clean, fraction, fault_seed)
            records.append((side, fid, pack_record(fid, clean, keep, ground, filtered, gate, fault,
                                                   compressed=radar_footprint)))
        if limit is not None and len(records) != len(RADARS):
            counts["incomplete_view_pair"] += 1
            continue
        for side, fid, record in records:
            writer.add(fid, record)
            counts[("front", "rear")[side]] += 1
        if limit is not None and counts["front"] + counts["rear"] >= limit:
            break
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--shard-mib", type=int, default=128)
    parser.add_argument("--max-scenes", type=int, help="Use a separate cache root for pilot runs")
    parser.add_argument("--max-examples", type=int, help="Exact total front and rear examples across splits (80/10/10)")
    parser.add_argument("--lidar-family", choices=LIDAR_FAMILIES,
                        help="Use only this family and crop LiDAR and gates to calibrated radar coverage")
    parser.add_argument("--min-free-gib", type=float, default=0,
                        help="Pause before starting another scene when space falls below this reserve")
    parser.add_argument("--seed", type=int, default=3103)
    args = parser.parse_args()
    if args.shard_mib < 1 or (args.max_scenes is not None and args.max_scenes < 1):
        parser.error("Shard size and optional scene limit must be positive")
    if args.max_examples is not None and (args.max_examples < 20 or args.max_examples % 2):
        parser.error("--max-examples must be an even number of at least 20 for paired views")
    if not np.isfinite(args.min_free_gib) or args.min_free_gib < 0:
        parser.error("--min-free-gib must be finite and nonnegative")
    quota = {}
    if args.max_examples is not None:
        held_out = args.max_examples // 20 * 2
        quota = dict(train=args.max_examples - 2 * held_out, val=held_out, test=held_out)
    torch.set_num_threads(1)
    sensors_path = args.data / "retained_sensors.json"
    sensors = json.loads(sensors_path.read_text(encoding="utf-8")) if sensors_path.is_file() else {}
    compressed_input = sensors.get("lidar_storage") == "zstd-pcd-v1"
    allow_partial = compressed_input or args.lidar_family is not None
    lidar_ids = tuple(sensors["lidar"]) if compressed_input else LIDARS
    if args.lidar_family:
        lidar_ids = tuple(sensor for sensor in LIDAR_FAMILIES[args.lidar_family]
                          if not sensors.get("lidar") or sensor in sensors["lidar"])
        if not lidar_ids:
            parser.error(f"The download has no {args.lidar_family} LiDAR files")
    config = {"format": 2, "source_index": hashlib.sha256((args.data / "dataset.json").read_bytes()).hexdigest(),
              "source_availability": hashlib.sha256((args.data / "available_data.json").read_bytes()).hexdigest(),
              "shard_mib": args.shard_mib, "max_scenes": args.max_scenes, "seed": args.seed,
              "lidars": list(lidar_ids), "radars": [list(group) for group in RADARS],
              "sweeps": SWEEPS, "min_voxels": MIN_VOXELS, "radius": RADIUS,
              "grid": json.loads(json.dumps(asdict(GRID))), "doppler": "unavailable_zero"}
    if compressed_input:
        config["lidar_storage"] = sensors["lidar_storage"]
    if args.lidar_family:
        config.update(lidar_family=args.lidar_family, radar_coverage=RADAR_COVERAGE, record_codec="deflate")
    if quota:
        config.update(split_quota=quota, complete_view_pairs=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    config_path = args.cache / "config.json"
    if config_path.is_file() and json.loads(config_path.read_text(encoding="utf-8")) != config:
        raise ValueError(f"Cache configuration differs at {args.cache}")
    write_json(config_path, config)
    manifest = {"config": config, "splits": {}, "counts": {}}
    for split in SPLITS:
        dataset = FZIAURADataset(args.data, split=split, cache_scenes=False)
        ids = sorted(range(len(dataset)), key=lambda i: (dataset.scene_ids[i].split('|')[0],
                                                         int(dataset.scene_ids[i].split('|')[1])))
        ids = ids[:args.max_scenes]
        if not ids:
            if split in quota:
                raise ValueError(f"No {split} scenes for the requested {quota[split]:,} examples")
            continue
        folder = args.cache / split
        folder.mkdir(exist_ok=True)
        faults = None
        if split not in quota:
            frame_ids = [frame_id(index, time, side) for index in ids
                         for time, _ in keyframes(dataset[index]) for side in range(len(RADARS))]
            faults = balanced_fault_assignment(frame_ids, split, args.seed, fault_types=PARTIAL_ONLY_TYPES)
        shards, counts = [], Counter()
        progress = tqdm(ids, desc=f"AURA {args.lidar_family or 'all'} {split}", unit="scene")
        for index in progress:
            count = counts["front"] + counts["rear"]
            if split in quota and count >= quota[split]:
                break
            name = f"scene-{index:04d}"
            commit = folder / f"{name}.json"
            if commit.is_file():
                result = json.loads(commit.read_text(encoding="utf-8"))
                if result["scene"] != dataset.scene_ids[index] or any(
                        not (folder / shard["file"]).exists() or
                        (folder / shard["file"]).stat().st_size != shard["bytes"] for shard in result["shards"]):
                    raise OSError(f"Previously committed scene changed: {commit}")
            else:
                if shutil.disk_usage(folder).free < args.min_free_gib * 2**30:
                    raise OSError(f"HDD free space fell below {args.min_free_gib:g} GiB at {folder}. "
                                  "Free space and rerun to resume at this scene.")
                with SceneWriter(folder, name, args.shard_mib * 2**20) as writer:
                    result = {"scene": dataset.scene_ids[index],
                              "counts": build_scene(dataset[index], index, split, faults, args.seed, writer,
                                                    lidar_ids, allow_partial=allow_partial,
                                                    radar_footprint=bool(args.lidar_family),
                                                    limit=quota[split] - count if split in quota else None)}
                result["shards"] = writer.files
                write_json(commit, result)
            shards.extend(result["shards"])
            counts.update(result["counts"])
            if split in quota:
                progress.set_postfix(examples=f"{counts['front'] + counts['rear']:,}/{quota[split]:,}")
        count = sum(s["count"] for s in shards)
        if split in quota and count != quota[split]:
            raise ValueError(f"{split} has {count:,} valid examples, expected {quota[split]:,}")
        manifest["splits"][split], manifest["counts"][split] = shards, dict(counts)
        print(f"{split}: {count:,} examples in {len(shards)} shards · {dict(counts)}", flush=True)
    if not any(manifest["splits"].values()):
        raise ValueError("No eligible AURA examples were written")
    write_json(args.cache / "manifest.json", manifest)


if __name__ == "__main__":
    main()
