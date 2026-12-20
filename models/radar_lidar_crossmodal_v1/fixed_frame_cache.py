"""Unaugmented, aligned VoD frames shared by all three training phases."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

import torch

from Fault_Localization_Model.vod_dataset.vod_io import (
    load_vod_lidar, load_vod_radar_to_lidar,
)
from models.radar_lidar_stage1.radar_fov import crop_lidar_to_radar_fov

VERSION = 1
REFERENCE_STORAGE = "aligned_pair_reference_v1"
# Earlier compatible readers hashed the checkout bytes, including line endings.
COMPATIBLE_TENSOR_SOURCES = {
    "27d77ead4c4f679d7c546717d9e997d364ec4df89361b4748da97dc7bd867b6b",
    "72f8d7d2d8c49f9ba88d7864e0f8f73f815329cf3f3773a9fd0880ef9a4e752d",
}
COMPATIBLE_REFERENCE_SOURCES = {
    "5defac93680e3a851659dde6173b84c79bc7d4c1f7179f6e6777638475f698c5",
    "f0895111ab30139ba0b6916035b8d933af9de2fe6d713066797fd67ec53ce0fc",
    "f8b82a7f627037c396af8e9ec5997f8f8b2a485f8f18c7064516aacbd28ce039",
    "55bd2fe10073d6128f5a7cc8313d43ccb0e67bc631a50a96d3aaf37cb3007c73",
    "12c191268252a0fb75c507c927896692ef91a694bff168e8a66ddb15889f3b32",
    "250592f8f4c55cc91d7664c0a9631989cdea7dfe7310e4aca00a759b2ad7c55d",
    "82cb26f90116bdc5736cd76a4a504ae304ff95f630f41b5781f5532e1aa629ce",
    "eefd4970fc29db9af5dba0012a1984cbb806dfc53060335d386e549cb8395752",
}


def fixed_radar_variant(root: Path, split: str) -> str:
    manifest = Path(root) / split / "manifest.json"
    return json.loads(manifest.read_text(encoding="utf-8"))["radar_variant"]


@dataclass(frozen=True)
class CleanPair:
    points: Path
    lidar_calibration: Path
    radar_calibration: Path
    half_fov_deg: float | None
    max_range_m: float | None


def load_fixed_clean(source: Path | CleanPair, frame_id: str) -> torch.Tensor:
    if isinstance(source, CleanPair):
        points = load_vod_lidar(source.points)
        if source.half_fov_deg is not None:
            transform = load_vod_radar_to_lidar(source.lidar_calibration, source.radar_calibration)
            points = crop_lidar_to_radar_fov(
                points, transform, half_fov_deg=source.half_fov_deg,
                max_range_m=source.max_range_m)
        return torch.from_numpy(points.copy())
    saved = torch.load(source, map_location="cpu", weights_only=True)
    points = saved.get("points")
    if (saved.get("version") != VERSION or saved.get("frame_id") != frame_id
            or not isinstance(points, torch.Tensor) or points.ndim != 2 or points.shape[1] != 4):
        raise ValueError(f"Corrupt fixed clean LiDAR cache: {frame_id}")
    return points


def _source_hash() -> str:
    repo = Path(__file__).resolve().parents[2]
    files = (repo / "models/radar_lidar_stage1/data.py",
             repo / "models/radar_lidar_stage1/radar_fov.py",
             repo / "Fault_Localization_Model/vod_dataset/vod_io.py",
             repo / "Fault_Localization_Model/vod_dataset/lossless_rows.py",
             repo / "Fault_Localization_Model/vod_dataset/aeva_reference.py",
             Path(__file__))
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.read_bytes())
    return digest.hexdigest()


class FixedFrameCache:
    def __init__(self, root: Path, dataset, *, create: bool = False,
                 include_clean: bool = True, reference_pairs: bool = False):
        if dataset.augmentation_config.enabled:
            raise ValueError("Fixed frame cache requires geometric augmentation to be disabled")
        self.root = Path(root)
        self.dataset = dataset
        self.frames = dataset.frames
        self.frames_by_id = {frame.frame_id: frame for frame in self.frames}
        self.include_clean = include_clean
        expected = {
            "version": VERSION,
            "vod_root": str(Path(dataset.frames[0].lidar_path).resolve().parents[3]),
            "split": dataset.frames[0].split,
            "radar_variant": dataset.frames[0].radar_variant,
            "lidar_radar_fov_deg": getattr(dataset, "lidar_radar_fov_deg", None),
            "lidar_radar_max_range_m": getattr(dataset, "lidar_radar_max_range_m", None),
            "frame_ids": [frame.frame_id for frame in dataset.frames],
            "source_hash": _source_hash(),
            "augmentation_enabled": False,
        }
        manifest = self.root / "manifest.json"
        existing = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else None
        self.reference_pairs = reference_pairs or (
            existing is not None and existing.get("storage") == REFERENCE_STORAGE)
        if self.reference_pairs:
            expected["storage"] = REFERENCE_STORAGE
        compatible_sources = (COMPATIBLE_REFERENCE_SOURCES if self.reference_pairs
                              else COMPATIBLE_REFERENCE_SOURCES | COMPATIBLE_TENSOR_SOURCES)
        if existing is not None and existing.get("source_hash") in compatible_sources:
            expected["source_hash"] = existing["source_hash"]
        if create:
            self.root.mkdir(parents=True, exist_ok=True)
            if not manifest.exists():
                temporary = manifest.with_suffix(".json.tmp")
                temporary.write_text(json.dumps(expected), encoding="utf-8")
                temporary.replace(manifest)
                existing = expected
        if existing != expected:
            raise ValueError("Fixed frame cache manifest differs from VoD data or source code")

    def clean_source(self, frame_id: str) -> Path | CleanPair:
        if not self.reference_pairs:
            return self.path(frame_id, "clean_lidar")
        frame = self.frames_by_id[frame_id]
        return CleanPair(frame.lidar_path, frame.lidar_calibration_path, frame.radar_calibration_path,
                         self.dataset.lidar_radar_fov_deg, self.dataset.lidar_radar_max_range_m)

    def path(self, frame_id: str, modality: str) -> Path:
        if not frame_id.isdigit() or modality not in ("radar", "clean_lidar"):
            raise ValueError("Invalid fixed frame cache key")
        return self.root / modality / f"{frame_id}.pt"

    def write(self, row: dict) -> int:
        if self.reference_pairs:
            raise ValueError("Pair references must not write duplicate point arrays")
        total = 0
        for modality in ("radar", "clean_lidar"):
            path = self.path(row["frame_id"], modality)
            if path.is_file():
                total += path.stat().st_size
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
            try:
                torch.save({"version": VERSION, "frame_id": row["frame_id"],
                            "points": row[modality]}, temporary)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
            total += path.stat().st_size
        return total

    def check_complete(self) -> None:
        for frame in self.frames:
            if self.reference_pairs:
                if not all(path.is_file() for path in (frame.lidar_path, frame.radar_path,
                           frame.lidar_calibration_path, frame.radar_calibration_path)):
                    raise FileNotFoundError(f"Missing aligned source pair: {frame.frame_id}")
                continue
            for modality in (("radar", "clean_lidar") if self.include_clean else ("radar",)):
                if not self.path(frame.frame_id, modality).is_file():
                    raise FileNotFoundError(f"Missing fixed frame cache: {frame.frame_id} {modality}")

    def __len__(self) -> int:
        return len(self.frames)

    def set_epoch(self, epoch: int) -> None:
        self.dataset.set_epoch(epoch)

    def __getitem__(self, index: int) -> dict:
        if self.reference_pairs:
            row = self.dataset[index]
            if not self.include_clean:
                row.pop("clean_lidar", None)
            return row
        frame = self.frames[index]
        result = {"frame_id": frame.frame_id, "split": frame.split}
        for modality in (("radar", "clean_lidar") if self.include_clean else ("radar",)):
            saved = torch.load(self.path(frame.frame_id, modality), map_location="cpu",
                               weights_only=True)
            points = saved.get("points")
            if (saved.get("version") != VERSION or saved.get("frame_id") != frame.frame_id
                    or not isinstance(points, torch.Tensor) or points.ndim != 2
                    or points.shape[1] != (7 if modality == "radar" else 4)):
                raise ValueError(f"Corrupt fixed frame cache: {frame.frame_id} {modality}")
            result[modality] = points
        return result
