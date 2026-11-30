"""Audit official VoD LiDAR split IDs, paths, raw hashes, and sampled geometry.

Raw SHA-256 covers every frame by default. Canonical and near-duplicate checks
cover a documented deterministic subset because sorting every raw cloud is
substantially more expensive. No model checkpoints are loaded or modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from Fault_Localization_Model.vod_dataset.vod_io import (
    load_vod_split_ids, resolve_vod_public_root, vod_partition_for_split,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_cloud_hash(path: Path) -> str:
    points = np.fromfile(path, dtype="<f4")
    if len(points) % 4:
        raise ValueError(f"Invalid LiDAR point record width: {path}")
    bits = points.reshape(-1, 4).view("<u4").reshape(-1, 4)
    order = np.lexsort(tuple(bits[:, i] for i in reversed(range(4))))
    return hashlib.sha256(bits[order].tobytes()).hexdigest()


def coarse_signature(path: Path) -> set[int]:
    points = np.fromfile(path, dtype="<f4").reshape(-1, 4)[:, :3]
    # A coarse signature is only a near-duplicate screening device, not the
    # model's Stage-II voxel metric. Ignore points outside a stable LiDAR box.
    lower = np.asarray((-50.0, -50.0, -5.0))
    upper = np.asarray((50.0, 50.0, 5.0))
    points = points[np.all((points >= lower) & (points < upper), axis=1)]
    ijk = np.floor((points - lower) / 0.5).astype(np.int32)
    return set(np.ravel_multi_index(ijk.T, (200, 200, 20)).tolist())


def _overlaps(records: dict[str, list[dict]], key: str) -> list[dict]:
    seen = {}
    for split, rows in records.items():
        for row in rows:
            seen.setdefault(row[key], []).append((split, row["frame_id"]))
    return [{"value": value, "locations": locations}
            for value, locations in seen.items()
            if len({split for split, _ in locations}) > 1]


def audit(root: Path, *, canonical_per_split: int = 64,
          hash_all: bool = True) -> dict:
    public = resolve_vod_public_root(root)
    records: dict[str, list[dict]] = {}
    for split in ("train", "val", "test"):
        ids = load_vod_split_ids(public, split)
        partition = vod_partition_for_split(public, split, ids)
        frames = []
        for frame_id in ids:
            path = public / "lidar" / partition / "velodyne" / f"{frame_id}.bin"
            if not path.is_file():
                raise FileNotFoundError(path)
            frames.append({"frame_id": frame_id,
                           "resolved_path": str(path.resolve()),
                           "raw_sha256": sha256_file(path) if hash_all else None})
        records[split] = frames
    report = {
        "vod_root": str(public.resolve()),
        "frame_counts": {split: len(rows) for split, rows in records.items()},
        "unique_ids": {split: len({row["frame_id"] for row in rows})
                       for split, rows in records.items()},
        "id_overlap": _overlaps(records, "frame_id"),
        "resolved_path_overlap": _overlaps(records, "resolved_path"),
        "raw_hash_overlap": _overlaps(records, "raw_sha256") if hash_all else None,
        "canonical_per_split": canonical_per_split,
        "hash_all_raw_files": hash_all,
    }
    if canonical_per_split:
        sampled = {split: rows[:canonical_per_split]
                   for split, rows in records.items()}
        for rows in sampled.values():
            for row in rows:
                path = Path(row["resolved_path"])
                row["canonical_sha256"] = canonical_cloud_hash(path)
                row["coarse_0p5m_signature"] = coarse_signature(path)
        report["sampled_canonical_hash_overlap"] = _overlaps(
            sampled, "canonical_sha256")
        nearest = []
        for left_split, right_split in (("train", "val"), ("train", "test"),
                                        ("val", "test")):
            best = (0.0, None, None)
            for left in sampled[left_split]:
                a = left["coarse_0p5m_signature"]
                for right in sampled[right_split]:
                    b = right["coarse_0p5m_signature"]
                    overlap = len(a & b) / len(a | b) if a or b else 1.0
                    if overlap > best[0]:
                        best = (overlap, left["frame_id"], right["frame_id"])
            nearest.append({"splits": [left_split, right_split],
                            "max_coarse_jaccard": best[0],
                            "frame_ids": best[1:]})
        report["sampled_near_duplicate_screen"] = nearest
    report["limitations"] = (
        "Sequence identities are not inferred from numeric frame IDs. "
        "Canonical and near-duplicate checks cover only the stated first N "
        "frames per split; near duplicates elsewhere remain untested.")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vod-root", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--canonical-per-split", type=int, default=64)
    parser.add_argument("--ids-only", action="store_true")
    args = parser.parse_args()
    if args.canonical_per_split < 0:
        parser.error("--canonical-per-split must be nonnegative")
    result = audit(args.vod_root, canonical_per_split=args.canonical_per_split,
                   hash_all=not args.ids_only)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items()
                      if key not in ("sampled_near_duplicate_screen",)}, indent=2))
    print(f"Report: {args.output_json}")


if __name__ == "__main__":
    main()
