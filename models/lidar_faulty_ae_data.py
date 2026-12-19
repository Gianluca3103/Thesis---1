"""Read the immutable partial-loss cache as a faulty-to-faulty AE input.

This dataset never creates, regenerates, or modifies a fault realization.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from Fault_Localization_Model.vod_dataset.vod_io import discover_vod_frames
from models.radar_lidar_stage2.fault_data import load_faulty
from models.radar_lidar_stage2.mild_fault_data import PARTIAL_ONLY_VERSION
from models.radar_lidar_stage2.sparse_geometry import GRID


class FaultyVoxelFrames(Dataset):
    def __init__(self, vod_root: Path, split: str, *, fault_root: Path,
                 limit: int | None = None, radar_variant: str = "radar"):
        frames = discover_vod_frames(vod_root, split, radar_variant=radar_variant)
        self.frames = frames[:limit]
        self.split = split
        self.fault_root = Path(fault_root)
        self.manifest_path = self.fault_root / split / "manifest.json"
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if (manifest.get("version") != PARTIAL_ONLY_VERSION or
                manifest.get("frame_ids") != [frame.frame_id for frame in frames]):
            raise ValueError(f"Fault cache is not the fixed partial-loss split: {self.manifest_path}")
        missing = [frame.frame_id for frame in self.frames
                   if not (self.fault_root / split / f"{frame.frame_id}.npz").is_file()]
        if missing:
            raise FileNotFoundError(f"Missing {len(missing)} frozen fault frames; first {missing[0]}")

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        frame_id = self.frames[index].frame_id
        xyz = load_faulty(self.fault_root, self.split, frame_id).numpy()
        minimum = np.asarray(GRID.minimum_xyz, dtype=np.float32)
        maximum = np.asarray(GRID.maximum_xyz, dtype=np.float32)
        size = np.asarray(GRID.voxel_xyz, dtype=np.float32)
        inside = np.all((xyz >= minimum) & (xyz < maximum), axis=1)
        cells = np.floor((xyz[inside] - minimum) / size).astype(np.int32)
        cells = np.unique(cells, axis=0).astype(np.int32, copy=False)
        if len(cells) == 0:
            raise ValueError(f"Faulty LiDAR frame has no occupied Stage-II cells: {frame_id}")
        return {"frame_id": frame_id, "cells": cells}
