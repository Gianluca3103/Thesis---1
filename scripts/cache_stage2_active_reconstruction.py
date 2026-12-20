"""Export the Stage II radar gate and addition sites for each single-scan frame."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from Fault_Localization_Model.vod_dataset.vod_io import (
    load_vod_split_ids, resolve_vod_public_root,
)
from models.radar_lidar_crossmodal_v1.fixed_frame_cache import fixed_radar_variant
from models.radar_lidar_crossmodal_v1.radar_pruner_cache import RadarSupportCache, identity
from models.radar_lidar_stage1.sparse import encode_keys
from models.radar_lidar_stage2.fault_data import load_faulty
from models.radar_lidar_stage2.fault_only_gate import POLICY, fault_only_coordinates
from models.radar_lidar_stage2.fault_region import FaultRegionCache, cache_identity
from models.radar_lidar_stage2.minkowski_completion import radar_parent_sites, voxelize_bxyz
from models.radar_lidar_stage2.sparse_geometry import GRID


SUPPORT = "radar_support6vox_1p6m"


def gate_cells(support: np.ndarray, footprint: dict, faulty: torch.Tensor, *, parent_stride: int = 2):
    fine = fault_only_coordinates(support, footprint)
    bzyx = torch.nn.functional.pad(fine, (1, 0))
    observed_bxyz = voxelize_bxyz(faulty, torch.zeros(len(faulty), dtype=torch.long))
    observed = encode_keys(observed_bxyz[:, [0, 3, 2, 1]].long(), GRID.shape_zyx)
    addition = fine[~torch.isin(encode_keys(bzyx, GRID.shape_zyx), observed)]
    _, parents = radar_parent_sites([fine], torch.device("cpu"), stride=parent_stride)
    return fine.numpy(), addition.numpy(), parents[:, 1:].numpy()


def write_npz(path: Path, **arrays):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def manifest(path: Path, value: dict):
    expected = json.dumps(value, indent=2) + "\n"
    if path.exists():
        if path.read_text() != expected:
            raise ValueError(f"Existing output uses different inputs: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_text(expected)
        tmp.replace(path)


@lru_cache(maxsize=3)
def split_inputs(public: Path, root: Path, split: str):
    ids = load_vod_split_ids(public, split)
    fixed = root / "fixed_frames"
    partial = root / "partial_loss_faults"
    support = RadarSupportCache(root / SUPPORT / split, identity(
        split, ids, fixed_radar_variant(fixed, split), data_cache_root=fixed,
        radius_m=1.6, min_radar_voxels=6))
    support.check_complete()
    regions = FaultRegionCache(root / "fault_regions" / split, cache_identity(
        split, ids, partial / split / "manifest.json", fixed / split / "manifest.json"))
    if regions.regions is None:
        raise FileNotFoundError(regions.regions_path)
    return ids, support, regions


def export_frame(job):
    public, root, split, frame_id, parent_stride = job
    gate_dst = root / "active_reconstruction_6vox_1p6m" / split / f"{frame_id}.npz"
    if not gate_dst.is_file():
        _, support, regions = split_inputs(public, root, split)
        faulty = load_faulty(root / "partial_loss_faults", split, frame_id)
        fine, addition, parents = gate_cells(
            support.load(frame_id), regions.get(frame_id), faulty, parent_stride=parent_stride)
        write_npz(gate_dst, fine_zyx=fine, addition_zyx=addition, parents_xyz=parents)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vod-root", required=True, type=Path)
    parser.add_argument("--cache-root", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--parent-stride", type=int, choices=(1, 2), default=2)
    parser.add_argument("--split", choices=("train", "val", "test", "all"), default="all")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    torch.set_num_threads(1)
    public = resolve_vod_public_root(args.vod_root).resolve()
    root = args.cache_root.resolve()
    splits = ("train", "val", "test") if args.split == "all" else (args.split,)
    for split in splits:
        ids, _, regions = split_inputs(public, root, split)
        common = dict(split=split, frame_ids=ids, grid=asdict(GRID), vod_root=str(public))
        manifest(root / "active_reconstruction_6vox_1p6m" / split / "manifest.json", dict(
            **common, version="stage2_active_region_export_v1", policy=POLICY,
            radar_support_sha256=hashlib.sha256((root / SUPPORT / split / "manifest.json").read_bytes()).hexdigest(),
            fault_regions_sha256=hashlib.sha256(regions.regions_path.read_bytes()).hexdigest(),
            addition_policy="subtract observed faulty LiDAR voxels", parent_grid_stride=args.parent_stride))
        tasks = ((public, root, split, frame_id, args.parent_stride) for frame_id in ids)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for _ in tqdm(pool.map(export_frame, tasks, chunksize=4), total=len(ids),
                          desc=f"Active gates | {split}", unit="frame"):
                pass


if __name__ == "__main__":
    main()
