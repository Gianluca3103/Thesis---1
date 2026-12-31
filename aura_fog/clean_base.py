"""Independent clean AEVA and 20-sweep radar input for the fog simulator."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import io
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from tqdm import tqdm
from HDD_Model.build_cache import (
    FZIAURADataset, FZIAURAFrame, LIDARS, LIDAR_FAMILIES, RADARS, RADAR_COVERAGE,
    LOW, HIGH, ORIENTATIONS, SWEEPS, MIN_VOXELS, RADIUS, GRID, SPLITS,
    RadarHistory, SceneWriter, write_json, load_lidar_scene, radar_coverage, frame_id,
    clean_ground_mask, protect_boxes, filter_and_crop,
)


def pack_clean(fid, clean, ground, radar):
    buf = io.BytesIO()
    np.savez_compressed(buf, frame_id=np.asarray(fid), clean=clean,
                        ground=np.packbits(ground), radar=radar)
    return buf.getvalue()


def build_scene(scene, index, split, seed, writer, lidar_ids, *, allow_partial,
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
            filtered = filter_and_crop(torch.from_numpy(radar), min_radar_voxels=MIN_VOXELS).numpy()
            if not len(filtered):
                counts["empty_radar"] += 1
                continue
            ground = clean_ground_mask(clean, seed=seed + int(fid))
            if ground is None:
                counts["unsupported_ground"] += 1
                continue
            protect_boxes(ground, xyz[inside], boxes)
            records.append((side, fid, pack_clean(fid, clean, ground, filtered)))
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
    parser.add_argument("--min-free-gib", type=float, default=0,
                        help="Pause before starting another scene when space falls below this reserve")
    parser.add_argument("--seed", type=int, default=3103)
    args = parser.parse_args()
    args.lidar_family = "aeva"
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
    config = {"format": "clean-aeva-fog-v1", "source_index": hashlib.sha256((args.data / "dataset.json").read_bytes()).hexdigest(),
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
                              "counts": build_scene(dataset[index], index, split, args.seed, writer,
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
