"""Offline clean-LiDAR supervision for ground-free Stage II radar completion."""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from models.radar_lidar_crossmodal_v1.supervision import point_object_masks

from .ground_range_geometry import clean_ground_mask
from .stage2_io import sha256

VERSION = 1
REGIONS = {"object": 1, "vehicle": 2, "pedestrian": 4, "cyclist": 8}
CLASS_BITS = {
    "car": 2, "van": 2, "truck": 2, "bus": 2, "vehicle": 2, "othervehicle": 2,
    "pedestrian": 4, "person_sitting": 4, "cyclist": 8, "bicycle": 8,
}


@dataclass(frozen=True)
class RadarReconstruction:
    remove_ground_from_target: bool = True
    penalty_enabled: bool = False
    penalty_weight: float = 0.1

    def __post_init__(self):
        if type(self.remove_ground_from_target) is not bool or type(self.penalty_enabled) is not bool:
            raise ValueError("Radar ground-removal and penalty flags must be booleans")
        if (type(self.penalty_weight) not in (int, float) or
                not math.isfinite(self.penalty_weight) or self.penalty_weight < 0):
            raise ValueError("Ground penalty weight must be finite and nonnegative")
        if self.penalty_enabled and not self.remove_ground_from_target:
            raise ValueError("Enable ground-free targets before applying a ground penalty")

    @property
    def active_penalty(self) -> float:
        return self.penalty_weight if self.penalty_enabled else 0.0

    def checkpoint_config(self) -> dict:
        return {"remove_ground_from_target": self.remove_ground_from_target,
                "ground_penalty": {"enabled": self.penalty_enabled, "weight": self.penalty_weight}}

    @classmethod
    def from_mapping(cls, config: dict) -> RadarReconstruction:
        return cls(config["remove_ground_from_target"],
                   config["ground_penalty"]["enabled"], config["ground_penalty"]["weight"])

    @classmethod
    def ablation(cls, trial: str) -> RadarReconstruction:
        weights = {"C": 0.1, "D": 0.5, "E": 1.0}
        if trial not in ("A", "B", *weights):
            raise ValueError(f"Unknown radar ablation {trial}")
        return cls(trial != "A", trial in weights, weights.get(trial, 0.1))

    @classmethod
    def read(cls, path: Path) -> RadarReconstruction:
        source = path.read_text(encoding="utf-8")
        try:
            config = json.loads(source)
        except json.JSONDecodeError:
            try:
                import yaml
            except ImportError as error:
                raise ValueError("Install PyYAML for YAML syntax, or use a JSON config") from error
            config = yaml.safe_load(source)
        return cls.from_mapping(config["radar_reconstruction"])


def ground_only(non_ground: torch.Tensor, full_clean: torch.Tensor) -> torch.Tensor:
    """Mixed voxels count as non-ground whenever any non-ground point is present."""
    return full_clean & ~non_ground


def ground_penalty(logits: torch.Tensor, mask: torch.Tensor, *, count: int | None = None):
    selected = logits[mask]
    return F.softplus(selected).sum() / max(len(selected) if count is None else count, 1)


def label_ground_and_regions(clean, centers, *, seed, label_path, camera_from_lidar):
    """Share the LiDAR ground pseudo-labels and protect annotated object returns."""
    ground = clean_ground_mask(clean, seed=seed)
    if ground is None:
        return None, None
    if camera_from_lidar is None:
        return ground, None
    positions = np.concatenate((clean, centers), axis=0)
    regions = np.zeros(len(centers), dtype=np.uint8)
    for _, name, inside in point_object_masks(positions, label_path, camera_from_lidar):
        ground &= ~inside[:len(clean)]
        regions[inside[len(clean):]] |= REGIONS["object"] | CLASS_BITS.get(name.lower(), 0)
    return ground, regions


def cache_identity(args, split: str, config: RadarReconstruction) -> dict:
    roots = {"fixed": args.data_cache_root, "faulty": args.faulty_root,
             "support": args.support_cache_root, "regions": args.fault_region_root}
    return {
        "version": VERSION,
        "manifests": {name: sha256(root / split / "manifest.json") for name, root in roots.items()},
        "encoder_sha256": sha256(args.lidar_checkpoint),
        "remove_ground_from_target": config.remove_ground_from_target,
        "segmentation_seed": 3103,
    }


def atomic_json(path: Path, payload: dict) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


class RadarGroundCache:
    def __init__(self, args, split: str, config: RadarReconstruction):
        self.identity = cache_identity(args, split, config)
        digest = hashlib.sha256(json.dumps(self.identity, sort_keys=True).encode()).hexdigest()[:16]
        self.path = args.radar_ground_cache_root / split / digest
        self.manifest_path = self.path / "manifest.json"

    def manifest(self) -> dict:
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"Prepare the radar targets first. Missing {self.manifest_path}")
        report = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if report["identity"] != self.identity:
            raise ValueError(f"Radar ground target cache identity differs at {self.path}")
        return report

    def load(self, frame: str) -> dict:
        return torch.load(self.path / f"{frame}.pt", map_location="cpu", weights_only=True)

    def save(self, frame: str, data: dict) -> None:
        self.path.mkdir(parents=True, exist_ok=True)
        path = self.path / f"{frame}.pt"
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            torch.save(data, tmp)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def pack_ground_target(data: dict) -> dict:
    """Keep supervision labels and omit latents reproducible by the frozen encoder."""
    data = {key: value for key, value in data.items() if key != "latent"}
    mask = data.get("ground_mask")
    if mask is not None:
        data["ground_mask_bits"] = torch.from_numpy(np.packbits(mask.numpy()))
        data["ground_mask_size"] = mask.numel()
        del data["ground_mask"]
    return data


def ground_target_mask(data: dict) -> torch.Tensor | None:
    if "ground_mask_bits" in data:
        mask = np.unpackbits(data["ground_mask_bits"].numpy(), count=data["ground_mask_size"])
        return torch.from_numpy(mask.astype(np.bool_))
    return data["ground_mask"]


class RadarGroundRows:
    def __init__(self, rows, cache: RadarGroundCache, limit: int | None):
        self.rows = rows
        self.dataset = rows.dataset
        self.fault_regions = rows.fault_regions
        self.fault_kinds = rows.fault_kinds
        self.cache = cache
        manifest = cache.manifest()
        frame_ids = [frame.frame_id for frame in self.dataset.frames]
        if manifest["frame_ids"] != frame_ids:
            raise ValueError("Radar ground target cache does not match the fixed frame order")
        eligible = set(manifest["labelled_frames"])
        self.indices = [i for i, frame in enumerate(frame_ids) if frame in eligible][:limit]
        if not self.indices:
            raise ValueError("No radar frames have valid clean ground labels")

    def __len__(self):
        return len(self.indices)

    def set_epoch(self, epoch: int) -> None:
        self.rows.set_epoch(epoch)

    def __getitem__(self, index):
        row = self.rows[self.indices[index]]
        cached = self.cache.load(row["frame_id"])
        mask = ground_target_mask(cached)
        xyz = row["full_clean_xyz"]
        if mask.shape != (len(xyz),):
            raise ValueError(f"Clean LiDAR shape changed for {row['frame_id']}. Rebuild radar targets.")
        row["clean_ground_mask"] = mask
        row["non_ground_xyz"] = xyz[~mask]
        row["radar_target_xyz"] = row["non_ground_xyz"] if self.cache.identity["remove_ground_from_target"] else xyz
        if row.pop("geometry_augmented", False):
            # The point mask follows the unchanged point order. Spatial labels
            # and latent coordinates belonged to the original geometry.
            return row
        if "latent" in cached:
            row["radar_target_latent"] = cached["latent"]
        row["radar_ground_regions"] = cached["regions"]
        row["missing_non_ground"] = cached["missing_non_ground"]
        row["missing_ground_only"] = cached["missing_ground_only"]
        return row
