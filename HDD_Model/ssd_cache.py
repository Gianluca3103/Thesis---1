"""SSD random access to the completed Aeva cache, with compact encoder inputs."""

import hashlib
import json
import os
import shutil
import tarfile
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from models.radar_lidar_stage2.sparse_geometry import GRID, voxel_indices_in_grid
from .shards import unpack_record, write_json


def voxel_cells(points):
    """Keep the original grid's upper-face rounding and lexicographic XYZ order."""
    cells = voxel_indices_in_grid(points)[1].numpy()
    shape = GRID.shape_zyx[::-1]
    keys = np.unique(np.ravel_multi_index(cells.T, shape))
    return np.column_stack(np.unravel_index(keys, shape)).astype(np.int16)


def index_shard(source, folder, shard):
    stat = source.stat()
    if stat.st_size != shard["bytes"]:
        raise OSError(f"Unexpected cache shard size at {source}")
    binary = folder / source.with_suffix(".bin").name
    metadata = binary.with_suffix(".json")
    if metadata.is_file() and binary.is_file():
        existing = json.loads(metadata.read_text())
        if (existing["source_mtime"] == stat.st_mtime_ns and
                binary.stat().st_size == existing["bytes"] and len(existing["rows"]) == shard["count"]):
            return existing["rows"]

    if shutil.disk_usage(folder).free < 5 * 2**30:
        raise OSError(f"Less than 5 GiB free at {folder}. Free space and rerun to resume.")
    rows = []
    temporary = binary.with_suffix(".bin.part")
    with tarfile.open(source, "r:") as archive, temporary.open("wb") as stream:
        for member in archive:
            if not member.isfile() or not member.name.endswith(".npz"):
                raise ValueError(f"Unexpected record in {source}: {member.name}")
            with archive.extractfile(member) as record:
                row = unpack_record(record.read())
            fid = row["frame_id"]
            radar = row["filtered_radar"].numpy()
            gate = row["fine_zyx"]
            if (member.name != f"{fid}.npz" or not len(gate) or not len(radar) or
                    radar.shape[1] != 7 or not np.isfinite(radar).all() or
                    (gate < 0).any() or (gate >= gate.new_tensor(GRID.shape_zyx)).any()):
                raise ValueError(f"Invalid frame, radar or gate at {source}/{fid}")
            entry = {"id": fid, "stage2": [member.offset_data, member.size], "sites": len(gate)}
            for view, field in (("clean", "full_clean_xyz"), ("faulty", "faulty_xyz")):
                cells = voxel_cells(row[field])
                if not len(cells):
                    raise ValueError(f"Empty {view} LiDAR at {source}/{fid}")
                entry[view] = [stream.tell(), cells.nbytes]
                stream.write(cells.tobytes())
            entry["radar"] = [stream.tell(), radar.nbytes]
            stream.write(radar.tobytes())
            rows.append(entry)
    if len(rows) != shard["count"]:
        raise OSError(f"Unexpected number of records at {source}")
    os.replace(temporary, binary)
    write_json(metadata, {"source_mtime": stat.st_mtime_ns, "bytes": binary.stat().st_size, "rows": rows})
    return rows


def prepare_index(cache, root):
    raw = (cache / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    if "recording_split_v1" in manifest:
        index = root / hashlib.sha256(raw).hexdigest()
        if not (index / "source.json").is_file():
            raise ValueError("Create the recording split with HDD_Model.recording_split")
        return index
    config = manifest["config"]
    expected = {"format": 2, "lidar_family": "aeva", "sweeps": 20, "min_voxels": 6, "radius": 1.6,
                "grid": json.loads(json.dumps(asdict(GRID))),
                "radars": [["front_left", "front_right"], ["rear_center"]]}
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Expected {key}={value} in {cache}/manifest.json")
    index = root / hashlib.sha256(raw).hexdigest()
    for split in ("train", "val", "test"):
        folder = index / split
        folder.mkdir(parents=True, exist_ok=True)
        seen = set()
        shards = manifest["splits"][split]
        for shard in tqdm(shards, desc=f"Check and index {split}", unit="shard"):
            source = cache / split / shard["file"]
            for row in index_shard(source, folder, shard):
                if row["id"] in seen:
                    raise ValueError(f"Duplicate view {row['id']} in {split}")
                seen.add(row["id"])
        counts = manifest["counts"][split]
        if not seen or len(seen) != counts["front"] + counts["rear"]:
            raise ValueError(f"Unexpected view count in {split}")
        print(f"{split}: {len(seen):,} examples, {counts['front']:,} front / {counts['rear']:,} rear")
    return index


@lru_cache(maxsize=32)
def mapped(path):
    return np.memmap(path, mode="r", dtype=np.uint8)


class IndexedRows(Dataset):
    """Each worker reads only its requested records. The same epoch order works for any worker count."""

    def __init__(self, cache, index, split, view, seed):
        self.seed = seed
        self.generator = torch.Generator().manual_seed(seed)
        self.view = view
        self.records = []
        self.costs = []
        manifest = json.loads((cache / "manifest.json").read_text())
        self.grouped = "recording_split_v1" in manifest
        if self.grouped:
            digest = manifest["recording_split_v1"]
            original = cache.parent.parent
            cache = original / "cache"
            if (hashlib.sha256((cache / "manifest.json").read_bytes()).hexdigest() != digest
                    or json.loads((index / "source.json").read_text())["original_manifest_sha256"] != digest):
                raise ValueError("Source cache changed after recording split")
            index = original / "ssd_index" / digest
        for shard in manifest["splits"][split]:
            origin = shard["source_split"] if self.grouped else split
            base = index / origin / shard["file"]
            path = cache / origin / shard["file"] if view == "stage2" else base.with_suffix(".bin")
            for row in json.loads(base.with_suffix(".json").read_text())["rows"]:
                offset, size = row[view]
                fid = row["id"]
                if self.grouped:
                    # Source splits reuse frame numbers. Preserve front/rear parity.
                    pair, side = divmod(int(fid), 2)
                    fid = str(6 * pair + 2 * ("train", "val", "test").index(origin) + side)
                self.records.append((path, fid, offset, size))
                self.costs.append(row["sites"] if view == "stage2" else size)

    def set_epoch(self, epoch):
        self.generator.manual_seed(self.seed + epoch)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        path, frame_id, offset, size = self.records[index]
        block = mapped(path)[offset:offset + size]
        if len(block) != size:
            raise OSError(f"Truncated {self.view} record {frame_id} in {path}")
        if self.view == "stage2":
            sample = unpack_record(block.tobytes())
            if self.grouped:
                pair, side = divmod(int(frame_id), 6)
                if int(sample["frame_id"]) != 2 * pair + side % 2:
                    raise ValueError(f"Bad frame reference at {path}")
                sample["frame_id"] = frame_id
            return sample
        if self.view == "radar":
            points = block.view(np.float32).reshape(-1, 7).copy()
            return {"frame_id": frame_id, "points": torch.from_numpy(points)}
        cells = block.view(np.int16).reshape(-1, 3).astype(np.int32)
        return {"frame_id": frame_id, "cells": torch.from_numpy(cells)}
