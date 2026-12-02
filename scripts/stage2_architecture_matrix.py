"""Lock the shared inputs and enumerate the controlled Stage-II architecture matrix.

This module deliberately never creates or repairs data caches. The 20 trials
must consume the same already-built fault realizations and candidate support.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ARCHITECTURES = (
    ("A", "minkowski_unet"),
    ("B", "spconv_unet"),
    ("C", "trellis_transformer"),
    ("D", "voxel_mamba"),
    ("E", "tfdm_mamba"),
)
CONDITIONING = (
    ("voxel", "voxel"),
    ("pointnet2", "voxel"),
    ("voxel", "pointnet2"),
    ("pointnet2", "pointnet2"),
)
SPLITS = ("train", "val", "test")
SHARED_KEYS = (
    "clean_lidar_checkpoint", "radar_voxel_checkpoint",
    "radar_pointnet2_checkpoint", "faulty_lidar_voxel_checkpoint",
    "faulty_lidar_pointnet2_checkpoint", "fixed_cache", "support_cache",
    "fault_cache", "fault_regions", "radar_cache", "diffusion",
    "latent_scale", "seed", "epochs", "batch_size", "learning_rate",
    "early_stop_patience",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def matrix(shared: dict) -> list[dict]:
    if set(shared) != set(SHARED_KEYS):
        raise ValueError(f"Shared configuration keys differ: {set(shared) ^ set(SHARED_KEYS)}")
    return [
        {"id": f"{letter}{index}", "denoiser": architecture,
         "radar_encoder": radar, "faulty_lidar_encoder": lidar,
         "shared": shared.copy()}
        for letter, architecture in ARCHITECTURES
        for index, (radar, lidar) in enumerate(CONDITIONING, 1)
    ]


def _read_manifest(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required cache manifest: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    ids = value.get("frame_ids")
    if not isinstance(ids, list) or not ids or len(ids) != len(set(ids)):
        raise ValueError(f"Invalid or duplicate frame IDs: {path}")
    return value


def lock_assets(shared: dict) -> dict:
    """Return a read-only asset lock; fail on mismatched split/gate/fault data."""
    files = {}
    for key in SHARED_KEYS[:5]:
        path = Path(shared[key])
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing pretrained shared checkpoint: {path}")
        files[key] = {"path": str(path.resolve()), "sha256": sha256(path)}
    manifests = {}
    for split in SPLITS:
        group = {}
        frame_ids = None
        for key in ("fixed_cache", "support_cache", "fault_cache",
                    "fault_regions", "radar_cache"):
            path = Path(shared[key]) / split / "manifest.json"
            manifest = _read_manifest(path)
            if frame_ids is None:
                frame_ids = manifest["frame_ids"]
            elif manifest["frame_ids"] != frame_ids:
                raise ValueError(f"Frame ordering differs in {split}: {path}")
            group[key] = {"path": str(path.resolve()), "sha256": sha256(path)}
            if key == "support_cache" and (manifest.get("radius_m") != 1.6 or
                                            manifest.get("min_distinct_radar_voxels") != 12):
                raise ValueError(f"Wrong radar gate in {path}")
            if key == "fault_cache" and "partial" not in str(manifest.get("version", "")):
                raise ValueError(f"Expected existing partial-loss fault cache: {path}")
        fault_dir = Path(shared["fault_cache"]) / split
        missing = [item for item in frame_ids
                   if not (fault_dir / f"{item}.npz").is_file()]
        if missing:
            raise FileNotFoundError(
                f"Missing {len(missing)} frozen fault realizations in {split}; first {missing[0]}")
        fault_hashes = {item: sha256(fault_dir / f"{item}.npz") for item in frame_ids}
        group["fault_entries_sha256"] = fault_hashes
        fixed_dir = Path(shared["fixed_cache"]) / split
        fixed_entries = {}
        for modality in ("radar", "clean_lidar"):
            missing = [item for item in frame_ids
                       if not (fixed_dir / modality / f"{item}.pt").is_file()]
            if missing:
                raise FileNotFoundError(
                    f"Missing {len(missing)} fixed {modality} entries; first {missing[0]}")
            fixed_entries[modality] = {
                item: sha256(fixed_dir / modality / f"{item}.pt")
                for item in frame_ids}
        group["fixed_entries_sha256"] = fixed_entries
        for key, extension in (("support_cache", ".npz"),
                               ("radar_cache", ".pt")):
            folder = Path(shared[key]) / split
            missing = [item for item in frame_ids
                       if not (folder / f"{item}{extension}").is_file()]
            if missing:
                raise FileNotFoundError(
                    f"Missing {len(missing)} {key} entries; first {missing[0]}")
            group[f"{key}_entries_sha256"] = {
                item: sha256(folder / f"{item}{extension}") for item in frame_ids}
        region_path = Path(shared["fault_regions"]) / split / "regions.json"
        regions = json.loads(region_path.read_text(encoding="utf-8"))
        if set(regions) != set(frame_ids):
            raise ValueError(f"Incomplete injector regions: {region_path}")
        group["fault_regions_data"] = {"path": str(region_path.resolve()),
                                       "sha256": sha256(region_path)}
        group["frame_ids_sha256"] = hashlib.sha256(
            "\n".join(frame_ids).encode()).hexdigest()
        group["frames"] = len(frame_ids)
        manifests[split] = group
    return {"checkpoints": files, "splits": manifests,
            "diffusion": shared["diffusion"],
            "latent_scale": shared["latent_scale"],
            "training": {key: shared[key] for key in
                         ("seed", "epochs", "batch_size", "learning_rate",
                          "early_stop_patience")}}


def verify_lock(lock: dict) -> None:
    for item in lock["checkpoints"].values():
        if sha256(Path(item["path"])) != item["sha256"]:
            raise ValueError(f"Shared checkpoint changed: {item['path']}")
    for split in lock["splits"].values():
        for item in split.values():
            if isinstance(item, dict) and "path" in item:
                if sha256(Path(item["path"])) != item["sha256"]:
                    raise ValueError(f"Shared cache changed: {item['path']}")
        fault_dir = Path(split["fault_cache"]["path"]).parent
        for frame_id, expected in split["fault_entries_sha256"].items():
            path = fault_dir / f"{frame_id}.npz"
            if sha256(path) != expected:
                raise ValueError(f"Frozen fault realization changed: {path}")
        fixed_dir = Path(split["fixed_cache"]["path"]).parent
        for modality, entries in split["fixed_entries_sha256"].items():
            for frame_id, expected in entries.items():
                path = fixed_dir / modality / f"{frame_id}.pt"
                if sha256(path) != expected:
                    raise ValueError(f"Fixed {modality} entry changed: {path}")
        for key, extension in (("support_cache", ".npz"),
                               ("radar_cache", ".pt")):
            folder = Path(split[key]["path"]).parent
            for frame_id, expected in split[f"{key}_entries_sha256"].items():
                path = folder / f"{frame_id}{extension}"
                if sha256(path) != expected:
                    raise ValueError(f"Shared {key} entry changed: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    shared = json.loads(args.shared.read_text(encoding="utf-8"))
    configurations = matrix(shared)
    lock_path = args.output_root / "shared_assets.json"
    if args.verify:
        verify_lock(json.loads(lock_path.read_text(encoding="utf-8")))
        if [json.loads((args.output_root / f"{row['id']}.json").read_text(
                encoding="utf-8")) for row in configurations] != configurations:
            raise ValueError("The 20 experiment configurations changed")
        print("Shared assets and all 20 configurations are unchanged")
        return
    if lock_path.exists():
        raise FileExistsError(f"Benchmark already prepared: {lock_path}")
    lock = lock_assets(shared)
    args.output_root.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    for row in configurations:
        (args.output_root / f"{row['id']}.json").write_text(
            json.dumps(row, indent=2) + "\n", encoding="utf-8")
    print(f"Locked {len(configurations)} configurations: {args.output_root}")


if __name__ == "__main__":
    main()
