"""Replay a spread of cached views from local PCDs. Never modify the source release."""

from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree
from tqdm import tqdm

from .audit_cache import SPLITS, csv_rows, read, require
from .ssd_cache import IndexedRows
from .train import sha256


def replay(work, data, out, scenes):
    from . import build_cache as b

    cache = work / "cache"
    index = work / "ssd_index" / sha256(cache / "manifest.json")
    config = read(cache / "manifest.json")["config"]
    rows, sensors, issues = [], [], []
    for split in SPLITS:
        dataset = b.FZIAURADataset(data, split=split, cache_scenes=False)
        records = IndexedRows(cache, index, split, "stage2", config["seed"])
        by_scene = {}
        for i, (path, fid, *_) in enumerate(records.records):
            by_scene.setdefault(int(path.stem.split("-")[1]), []).append(i)
        ids = sorted(by_scene)
        for j in tqdm(np.linspace(0, len(ids)-1, min(len(ids), scenes), dtype=int),
                      desc=f"Replay raw {split}", unit="scene"):
            scene_id = ids[j]
            try:
                scene = dataset[scene_id]
                meta = read(cache / split / f"scene-{scene_id:04d}.json")
                require(meta["scene"] == scene.scene_id, "Raw scene order or identity changed")
                frames = [b.FZIAURAFrame.from_sample(sample, index=i, scene_id=scene.scene_id,
                          scene_name=scene.name, scene_path=scene.path, scene_index=scene.index,
                          scene=scene, availability=scene.availability) for i, sample in enumerate(scene.load_samples())]
                history = b.RadarHistory(scene, frames)
                cal = frames[0].calibration()
                names = cal.sensor_ids("lidar")
                height = [s for s in b.LIDARS[:2] if s in names] or [s for s in config["lidars"] if s in names]
                shift = np.array([0., 0., np.mean([cal.base_from_sensor("lidar/" + s)[2, 3] for s in height])])
                for path in ["lidar/" + s for s in config["lidars"] if s in names] + [
                        "radar/" + s for s in history.streams]:
                    mat = cal.base_from_sensor(path)
                    rot = mat[:3, :3]
                    require(np.isfinite(mat).all() and np.allclose(rot.T @ rot, np.eye(3), atol=1e-4)
                            and abs(np.linalg.det(rot)-1) < 1e-4, f"Bad extrinsic for {path}")
                require(np.isfinite(history.poses).all() and np.all(np.diff(history.stamps) > 0),
                        "Bad ego pose or timestamp order")
                available = by_scene[scene_id]
                selected = []
                for parity in (0, 1):
                    views = [i for i in available if int(records.records[i][1]) % 2 == parity]
                    selected.extend(views[i] for i in np.linspace(0, len(views)-1, min(3, len(views)), dtype=int))
                for i in selected:
                    row = records[i]
                    fid = row["frame_id"]
                    time, view = divmod(int(fid) - 10000 * scene_id, 2)
                    require(0 <= time < len(frames), "Invalid scene/frame mapping")
                    f = frames[time]
                    lidar = [s for s in config["lidars"] if s in f.available_lidars()]
                    xyz = np.concatenate([b.load_lidar_xyz(f, s) for s in lidar])
                    orientation = b.ORIENTATIONS[view]
                    group = b.RADARS[view]
                    transforms = [np.linalg.inv(cal.base_from_sensor(f"radar/{s}")) for s in group]
                    local = ((xyz-shift)*orientation).astype(np.float32)
                    ok = ((local >= b.LOW) & (local < b.HIGH)).all(1)
                    ok[ok] = b.radar_coverage(xyz[ok], transforms)
                    clean = local[ok]
                    require(np.array_equal(clean, row["full_clean_xyz"].numpy()), f"LiDAR mismatch {fid}")
                    ground = b.clean_ground_mask(clean, seed=config["seed"] + int(fid))
                    boxes = f.load_boxes(frame="base_link", strict=True)
                    before = int(ground.sum())
                    b.protect_boxes(ground, xyz[ok], boxes)
                    radar = history.at(time, group, shift, orientation)
                    filtered = b.filter_and_crop(b.torch.from_numpy(radar), min_radar_voxels=b.MIN_VOXELS).numpy()
                    fraction = int(row["fault_kind"][-2:]) / 100
                    region = b.partial_azimuth_region(clean, fraction, b.frame_seed(config["seed"], split, fid))
                    gate = b.gate_coordinates(radar, region)
                    centers = b.LOW + (gate[:, ::-1] + .5) * b.VOXEL
                    gate = gate[b.radar_coverage(centers * orientation + shift, transforms)]
                    rows.append(dict(split=split, scene=scene.scene_id, view=fid, lidars="|".join(lidar),
                                     lidar_count=len(lidar), boxes=len(boxes), protected_points=before-int(ground.sum()),
                                     ground_match=np.array_equal(ground, row["clean_ground_mask"].numpy()),
                                     radar_match=np.array_equal(filtered, row["filtered_radar"].numpy()),
                                     gate_match=np.array_equal(gate, row["fine_zyx"].numpy()),
                                     raw_returns=len(radar), filtered=len(filtered)))
                    tree = cKDTree(clean)
                    for sensor in group:
                        times, clouds = history.streams[sensor]
                        stop = int(times.searchsorted(f.timestamp_ns, side="right"))
                        require(stop >= b.SWEEPS, "Short radar history")
                        ages = (f.timestamp_ns - times[stop-b.SWEEPS:stop]) / 1e6
                        require(ages.min() >= 0 and np.all(np.diff(ages) < 0), "Future or duplicate sweeps")
                        for n in range(b.SWEEPS):
                            k = stop - n - 1
                            # Compare the same detections at both poses, masking to the aligned crop.
                            aligned = (b.transform_points(clouds[k][0], np.linalg.inv(history.poses[time])) - shift)*orientation
                            p = scene.path / "radar" / sensor
                            ts = int(times[k])
                            # Filenames may have padded fractional seconds. Resolve by parsed timestamp.
                            paths = raw_paths(p)
                            pts = b.read_pcd_binary(paths[ts], fields=("x", "y", "z", "rcs"))
                            bare = (b.transform_points(pts.xyz, cal.base_from_sensor("radar/"+sensor))-shift)*orientation
                            bare = bare[np.isfinite(bare).all(1) & np.isfinite(pts.fields["rcs"].reshape(-1))]
                            mask = ((aligned >= b.LOW) & (aligned < b.HIGH)).all(1)
                            a = tree.query(aligned[mask])[0]
                            u = tree.query(bare[mask])[0]
                            sensors.append(dict(split=split, scene=scene.scene_id, view=fid, sensor=sensor,
                                lag=n, age_ms=float(ages[n]), points=len(a),
                                aligned_median_m=float(np.median(a)) if len(a) else None,
                                unaligned_median_m=float(np.median(u)) if len(u) else None,
                                aligned_hits_05m=int((a <= .5).sum()), unaligned_hits_05m=int((u <= .5).sum())))
            except Exception as exc:
                issues.append(dict(split=split, scene_index=scene_id, error=f"{type(exc).__name__}: {exc}"))
                print("Raw replay warning", issues[-1])
    csv_rows(out / "raw_views.csv", rows)
    csv_rows(out / "raw_sweeps.csv", sensors)
    csv_rows(out / "raw_errors.csv", issues)
    mismatches = sum(not all(r[k] for k in ("ground_match", "radar_match", "gate_match")) for r in rows)
    require(rows and not issues and not mismatches, f"{len(issues)} raw replay errors, {mismatches} mismatched views")
    return dict(views=len(rows), sweeps=len(sensors), partial_lidar=sum(r["lidar_count"] < len(config["lidars"]) for r in rows),
                aligned_hits=sum(s["aligned_hits_05m"] for s in sensors),
                unaligned_hits=sum(s["unaligned_hits_05m"] for s in sensors), detections=sum(s["points"] for s in sensors))


@lru_cache(maxsize=6)
def raw_paths(folder):
    from .build_cache import stamp
    return {stamp(path): path for path in folder.glob("*.pcd")}
