"""Read matched frozen scenes, with a separate access path for supervision."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from torch.utils.data import Dataset
from tqdm import tqdm

from .geometry import LIDAR, MEASURED, RADAR, project_scene, supervision


SPLITS = ("train", "val", "test")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            writer(handle)
            handle.close()
            os.replace(temporary, path)
        finally:
            handle.close()
            temporary.unlink(missing_ok=True)


def write_json(path, payload):
    atomic(path, lambda handle: handle.write((json.dumps(payload, indent=2, allow_nan=False) + "\n").encode()))


def write_npz(path, **arrays):
    atomic(path, lambda handle: np.savez_compressed(handle, **arrays))


def xyz_array(values, path):
    if (values.ndim != 2 or values.shape[1] != 3 or values.dtype not in (np.float32, np.float64)
            or not np.isfinite(values).all()):
        raise ValueError(f"{path} needs finite floating point XYZ coordinates")
    return values


def scene(path):
    with np.load(path, allow_pickle=False) as payload:
        xyz = xyz_array(payload["xyz"], path)
        provenance = payload["provenance"]
    if provenance.shape != (len(xyz),) or provenance.dtype != np.uint8 or np.any(provenance > RADAR):
        raise ValueError(f"{path} needs one measured, LiDAR-head or radar-head tag per point")
    return xyz, provenance


def scene_paths(root, split):
    folder = root / split
    meta = read_json(folder / "manifest.json")
    frames = meta["frame_ids"]
    if (meta["split"] != split or meta["coordinate_frame"] != "lidar" or not frames
            or len(set(frames)) != len(frames) or any(Path(frame).name != frame for frame in frames)):
        raise ValueError(f"Invalid frame list or coordinate frame for {folder}")
    paths = [folder / f"{fid}.npz" for fid in frames]
    missing = next((p for p in paths if not p.is_file()), None)
    if missing:
        raise FileNotFoundError(missing)
    return paths


def read_clean(root, split, frame):
    """This path is used by training, evaluation and visualization only."""
    for path in (root / split / f"{frame}.npz", root / "training/velodyne" / f"{frame}.bin",
                 root / "testing/velodyne" / f"{frame}.bin"):
        if path.is_file():
            if path.suffix == ".npz":
                with np.load(path, allow_pickle=False) as payload:
                    return xyz_array(payload["xyz"], path)
            return xyz_array(np.fromfile(path, dtype="<f4").reshape(-1, 4)[:, :3], path)
    raise FileNotFoundError(f"No clean LiDAR for {split}/{frame} under {root}")


class SupervisedScenes(Dataset):
    def __init__(self, root, clean, split, grid, limit=None):
        self.paths = scene_paths(root, split)[:limit]
        self.clean, self.split, self.grid = clean, split, grid

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        xyz, provenance = scene(path)
        projected = project_scene(xyz, provenance, self.grid)
        clean = read_clean(self.clean, self.split, path.stem)
        target, mask = supervision(xyz, projected, clean, self.grid)
        return projected.channels, projected.base, projected.lower, projected.upper, target, mask


def branch_manifest(folder, split, frames, fault):
    path = folder / split / "manifest.json"
    payload = read_json(path)
    if (payload["split"] != split or set(payload["frame_ids"]) != set(frames)
            or len(payload["frame_ids"]) != len(frames) or payload["fault_manifest_sha256"] != fault
            or payload.get("coordinate_frame") != "lidar" or payload.get("provenance") != "frozen_inference"
            or not payload.get("checkpoint_sha256")):
        raise ValueError(f"Unmatched frozen branch export {path}")
    return {"manifest_sha256": digest(path), "checkpoint_sha256": payload["checkpoint_sha256"]}


def pack(cache, frozen, output, splits):
    """Replay the existing merger on saved branches without loading any model or clean scan."""
    from models.radar_lidar_stage2.fault_data import load_faulty
    from scripts.evaluate_parallel_stage2_completion import merge_additions

    faulty = cache / "partial_loss_faults"
    for split in splits:
        fault_path = faulty / split / "manifest.json"
        fault = read_json(fault_path)
        ids = fault["frame_ids"]
        if fault["split"] != split or not ids or len(ids) != len(set(ids)) or any(not fid.isdigit() for fid in ids):
            raise ValueError(f"Invalid Stage II split {fault_path}")
        regions_path = cache / "fault_regions" / split / "regions.json"
        regions = read_json(regions_path)
        if set(regions) != set(ids):
            raise ValueError(f"Fault sectors did not match {fault_path}")
        fault_sha = digest(fault_path)
        branches = {name: branch_manifest(frozen / name, split, ids, fault_sha)
                    for name in ("ground", "radar")}
        folder = output / split
        meta = {"version": 1, "split": split, "frame_ids": ids, "coordinate_frame": "lidar",
                "fault_sha256": fault_sha, "regions_sha256": digest(regions_path), "branches": branches,
                "merge": "stage2_observed_then_lidar_head_then_radar_head"}
        start = folder / "source.json"
        if start.is_file() and read_json(start) != meta:
            raise ValueError(f"Existing frozen scenes were generated with different inputs at {folder}")
        if not start.is_file() and any(folder.glob("*.npz")):
            raise ValueError(f"Existing scenes have no source manifest at {folder}")
        write_json(start, meta)
        for fid in tqdm(ids, desc=f"Freeze {split} scenes"):
            path = folder / f"{fid}.npz"
            if path.is_file():
                continue
            measured = xyz_array(load_faulty(faulty, split, fid).numpy(), fault_path)
            proposals = []
            for name in ("ground", "radar"):
                branch = frozen / name / split / f"{fid}.npz"
                with np.load(branch, allow_pickle=False) as archive:
                    proposals.append(xyz_array(archive["xyz"], branch))
            ground, _, additions, _ = merge_additions(measured, *proposals, regions[fid], None, None)
            if len(additions) and additions.dtype != measured.dtype:
                raise ValueError(f"Point dtype differs between measured and reconstructed returns for {fid}")
            xyz = np.concatenate((measured, additions.astype(measured.dtype, copy=False)))
            provenance = np.repeat(np.array([MEASURED, LIDAR, RADAR], dtype=np.uint8),
                                   [len(measured), len(ground), len(additions) - len(ground)])
            if xyz[:len(measured)].tobytes() != measured.tobytes():
                raise AssertionError("Freezing changed the original measured returns")
            write_npz(path, xyz=xyz, provenance=provenance)
        write_json(folder / "manifest.json", meta)
