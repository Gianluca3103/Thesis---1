"""Install a compatible frozen LiDAR checkpoint pair for a new Stage-II dataset."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil

import torch

from models.radar_lidar_stage2.benchmark_conditioning import require_lidar_lineage
from models.radar_lidar_stage2.fine_grid_latent import FINE_WIDTHS
from models.radar_lidar_stage2.radar_ground_targets import atomic_json
from models.radar_lidar_stage2.sparse_geometry import GRID
from models.radar_lidar_stage2.stage2_io import sha256


DECODER = "clean_lidar/best.ckpt"
ENCODER = "faulty_lidar_voxel/best.ckpt"


def copy_checkpoint(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        shutil.copyfile(source, temporary)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def install_pair(source: Path | None, target: Path) -> None:
    receipt = target / "lidar_transfer.json"
    existing = json.loads(receipt.read_text(encoding="utf-8")) if receipt.is_file() else None
    origin = source.resolve() if source is not None else target
    hashes = {name: sha256(origin / name) for name in (DECODER, ENCODER)}
    if existing is not None:
        if hashes != existing["sha256"] or any(
                sha256(target / name) != checksum for name, checksum in hashes.items()):
            raise ValueError(f"Frozen LiDAR checkpoint pair differs from {receipt}")
        print(f"Reusing frozen LiDAR pair from {existing['source']}", flush=True)
        return
    if source is None:
        raise ValueError("Specify the original LiDAR checkpoint pair")
    if any(target.parent.glob("spconv*/last.ckpt")):
        raise ValueError("This run already has a SpConv checkpoint built with a different LiDAR pair")

    clean = torch.load(origin / DECODER, map_location="meta", weights_only=True)
    faulty = torch.load(origin / ENCODER, map_location="meta", weights_only=True)
    if (clean.get("grid") != asdict(GRID) or
            clean.get("model") != {"width": FINE_WIDTHS[0], "levels": 0} or
            faulty.get("grid") != asdict(GRID) or faulty.get("width") != FINE_WIDTHS[0] or
            faulty.get("variant") != "voxelnet" or not faulty.get("fine_grid") or
            not faulty.get("source_fault_manifest_sha256")):
        raise ValueError("Expected the old HeRCULES fine-grid clean and faulty LiDAR checkpoints")
    require_lidar_lineage(faulty, hashes[DECODER], None)

    for name, checksum in hashes.items():
        dest = target / name
        if dest.is_file():
            previous = sha256(dest)
            if previous == checksum:
                continue
            backup = dest.with_name(f"best.before_transfer.{previous[:12]}.ckpt")
            if not backup.is_file():
                copy_checkpoint(dest, backup)
        copy_checkpoint(origin / name, dest)
    atomic_json(receipt, {"source": str(origin), "sha256": hashes,
                          "source_fault_manifests": faulty["source_fault_manifest_sha256"]})
    print(f"Installed frozen LiDAR pair from {origin}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--target", type=Path, required=True)
    args = parser.parse_args()
    install_pair(args.source, args.target)


if __name__ == "__main__":
    main()
