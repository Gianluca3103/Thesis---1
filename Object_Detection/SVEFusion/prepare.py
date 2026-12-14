"""Prepare three matched detector point sources from frozen reconstruction additions."""

import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm

from common import (
    MODES, ORIGIN, SPLITS, UPPER, VOXEL, atomic, centroid_lidar, json_file,
    read_cloud, read_json, sha256, voxel_indices,
)
from Fault_Localization_Model.vod_dataset.vod_io import (
    discover_vod_frames, load_vod_radar_to_lidar, resolve_vod_public_root,
)
from models.radar_lidar_stage1.radar_fov import crop_lidar_to_radar_fov
from models.radar_lidar_stage2.fault_data import load_faulty
from models.radar_lidar_stage2.ground_range_geometry import in_roi
from models.radar_lidar_stage2.mild_fault_data import frame_seed, partial_azimuth_loss
from models.radar_lidar_stage2.sparse_geometry import GRID
from scripts.evaluate_parallel_stage2_completion import merge_additions


def link(target, source):
    source = source.resolve(strict=True)
    if target.is_symlink() or target.exists():
        if target.resolve() != source:
            raise ValueError(f"Existing detector link has a different source: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(source, target_is_directory=source.is_dir())


def full_fault(raw, faulty, transform, split, frame, manifest, fixed):
    # Preserve the cached fault exactly wherever the injector operated.
    indexed = np.column_stack((raw, np.arange(len(raw), dtype=np.float64)))
    half_angle = fixed["lidar_radar_fov_deg"]
    selected = indexed if half_angle is None else crop_lidar_to_radar_fov(
        indexed, transform, half_fov_deg=half_angle, max_range_m=fixed["lidar_radar_max_range_m"])
    fraction = int(manifest["frame_faults"][frame].rsplit("_", 1)[-1]) / 100
    replay = partial_azimuth_loss(selected[:, :3], fraction, frame_seed(manifest["seed"], split, frame))
    if not np.array_equal(replay, faulty):
        raise ValueError(f"Fault cache differs from the original calibrated VoD scan: {split}/{frame}")
    outside = np.ones(len(raw), dtype=bool)
    outside[selected[:, 4].astype(np.int64)] = False
    return np.concatenate((faulty, raw[outside, :3]))


def verify_additions(root, split, ids, fault_hash):
    manifest_path = root / split / "manifest.json"
    manifest = read_json(manifest_path)
    if (manifest["split"] != split or set(manifest["frame_ids"]) != set(ids) or
            len(manifest["frame_ids"]) != len(ids) or manifest["fault_manifest_sha256"] != fault_hash or
            manifest.get("coordinate_frame") != "lidar" or manifest.get("provenance") != "frozen_inference" or
            not manifest.get("checkpoint_sha256")):
        raise ValueError(f"Unmatched frozen additions: {manifest_path}")
    for frame in ids:
        if not (root / split / f"{frame}.npz").is_file():
            raise FileNotFoundError(root / split / f"{frame}.npz")
    return manifest


def additions(root, split, frame):
    with np.load(root / split / f"{frame}.npz", allow_pickle=False) as archive:
        xyz = archive["xyz"]
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError(f"Invalid LiDAR additions: {root}/{split}/{frame}")
    return xyz.astype(np.float32, copy=False)


def radar_history_risk(splits, offsets):
    by_id = {int(frame): split for split, frames in splits.items() for frame in frames}
    return {split: sum(any(by_id.get(int(frame) + offset) in set(SPLITS) - {split}
                           for offset in offsets[frame] if offset != 0)
                       for frame in frames)
            for split, frames in splits.items()}


def roi_voxels(cloud):
    xyz = cloud[:, :3]
    return {tuple(key) for key in voxel_indices(xyz[in_roi(xyz)])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("vod-root", "cache", "ground-additions", "radar-additions", "data"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    vod = resolve_vod_public_root(args.vod_root).resolve()
    args.data = args.data.resolve()
    frames = {split: discover_vod_frames(vod, split, radar_variant="radar_5frames") for split in SPLITS}
    ids = {split: [frame.frame_id for frame in rows] for split, rows in frames.items()}
    if sum(map(len, ids.values())) != len(set().union(*ids.values())):
        parser.error("VoD splits overlap")
    if not all(np.array_equal(a, b) for a, b in ((ORIGIN, GRID.minimum_xyz),
               (UPPER, GRID.maximum_xyz), (VOXEL, GRID.voxel_xyz))):
        raise ValueError("Detector and Stage II reconstruction grids differ")
    identity = {"version": 1, "vod": str(vod), "splits": ids, "voxel_xyz_m": VOXEL.tolist(),
                "grid_origin_m": ORIGIN.tolist(), "reconstruction_maximum_m": UPPER.tolist(),
                "lidar_intensity": 0.0, "inputs": {}}
    metadata = {}
    for split in SPLITS:
        fixed_path = args.cache / "fixed_frames" / split / "manifest.json"
        fault_path = args.cache / "partial_loss_faults" / split / "manifest.json"
        regions_path = args.cache / "fault_regions" / split / "regions.json"
        fixed, fault, regions = map(read_json, (fixed_path, fault_path, regions_path))
        if fixed["frame_ids"] != ids[split] or fault["frame_ids"] != ids[split] or set(regions) != set(ids[split]):
            raise ValueError(f"Existing fault, clean, and official {split} frame lists must agree")
        if fault["source_manifest_sha256"] != sha256(fixed_path):
            raise ValueError(f"Stale {split} fault cache")
        ground = verify_additions(args.ground_additions, split, ids[split], sha256(fault_path))
        radar = verify_additions(args.radar_additions, split, ids[split], sha256(fault_path))
        identity["inputs"][split] = {
            "fixed": sha256(fixed_path), "fault": sha256(fault_path), "regions": sha256(regions_path),
            "ground": ground, "radar": radar}
        metadata[split] = fixed, fault, regions
    run_identity = args.data / "source.json"
    if run_identity.exists() and read_json(run_identity) != identity:
        raise ValueError("Detector data directory belongs to another export")
    json_file(run_identity, identity)
    sums, squared = np.zeros(3), np.zeros(3)
    radar_points = 0
    offsets, diagnostics = {}, {}
    for split in SPLITS:
        fixed, fault, regions = metadata[split]
        # Replay against the reconstruction calibration even if the detector release differs.
        fault_frames = discover_vod_frames(vod, split, radar_variant=fixed["radar_variant"])
        fault_calibs = {frame.frame_id: frame.radar_calibration_path for frame in fault_frames}
        stats = {"reference": 0, "faulty_hits": 0, "faulty_predicted": 0,
                 "reconstructed_hits": 0, "reconstructed_predicted": 0}
        for frame in tqdm(frames[split], desc=f"Detector export {split}"):
            fid = frame.frame_id
            source = frame.lidar_path.parent.parent
            partition = "testing" if split == "test" else "training"
            for name in ("calib", "image_2", "label_2"):
                if (source / name).is_dir():
                    link(args.data / partition / name, source / name)
            for folder, path in (("radar_5f", frame.radar_path), ("lidar_calib", frame.lidar_calibration_path),
                                 ("radar_calib", frame.radar_calibration_path), ("clean_raw", frame.lidar_path)):
                link(args.data / folder / path.name, path)
            raw, r = read_cloud(frame.lidar_path, 4), read_cloud(frame.radar_path, 7)
            if not np.isin(r[:, 6], [-4, -3, -2, -1, 0]).all():
                raise ValueError(f"Unexpected official five-frame radar age at {fid}")
            offsets[fid] = np.unique(r[:, 6]).astype(int).tolist()
            if split == "train":
                features = r[:, 3:6].astype(np.float64)
                sums += features.sum(0)
                squared += np.square(features).sum(0)
                radar_points += len(r)
            transform = load_vod_radar_to_lidar(frame.lidar_calibration_path, fault_calibs[fid])
            faulty = load_faulty(args.cache / "partial_loss_faults", split, fid).numpy()
            survivors = full_fault(raw, faulty, transform, split, fid, fault, fixed)
            _, _, accepted, _ = merge_additions(
                survivors, additions(args.ground_additions, split, fid),
                additions(args.radar_additions, split, fid), regions[fid], None, None)
            scans = [centroid_lidar(xyz) for xyz in (
                raw[:, :3], survivors, np.concatenate((survivors, accepted)))]
            for mode, cloud in zip(MODES, scans):
                atomic(args.data / "lidar" / mode / f"{fid}.bin", lambda stream: cloud.tofile(stream))
            clean_region = roi_voxels(scans[0])
            stats["reference"] += len(clean_region)
            for key, cloud in zip(("faulty", "reconstructed"), scans[1:]):
                voxels = roi_voxels(cloud)
                stats[key + "_hits"] += len(voxels & clean_region)
                stats[key + "_predicted"] += len(voxels)
        for key in ("faulty", "reconstructed"):
            hits = stats[key + "_hits"]
            union = stats[key + "_predicted"] + stats["reference"] - hits
            stats[key + "_iou"] = hits / union if union else None
        diagnostics[split] = stats
        atomic(args.data / "ImageSets" / f"{split}.txt",
               lambda stream: stream.write(("\n".join(ids[split]) + "\n").encode()))
        json_file(args.data / "faults" / f"{split}.json",
                  {fid: {"kind": fault["frame_faults"][fid], "region": regions[fid]} for fid in ids[split]})
    if not radar_points:
        raise ValueError("Empty training radar")
    mean = sums / radar_points
    std = np.sqrt(np.maximum(squared / radar_points - mean ** 2, 0))
    if (std <= 0).any():
        raise ValueError("Zero training radar scale")
    json_file(args.data / "dataset.json", {
        **identity, "radar_train_mean": mean.tolist(), "radar_train_std": std.tolist(),
        "radar_train_points": radar_points, "predicted_history_cross_split_candidates": radar_history_risk(ids, offsets),
        "stage2_roi_reconstruction": diagnostics})
    print(f"Prepared matched data and reconstruction integrity report under {args.data}")


if __name__ == "__main__":
    main()
