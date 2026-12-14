"""Metadata and geometry shared by the matched detector experiments."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np


MODES = ("clean", "faulty", "reconstructed")
SPLITS = ("train", "val", "test")
CLASSES = ("Car", "Pedestrian", "Cyclist")
UPSTREAM = "258549625410c6358cbf3f134398d2928beb11ba"
INTEGRATION = "72a105693599c1b7492e5da643249eadc2471394"
ORIGIN = np.array([0.0, -16.0, -2.0], dtype=np.float64)
UPPER = np.array([32.0, 16.0, 2.0], dtype=np.float64)
VOXEL = np.array([0.2, 0.2, 0.25], dtype=np.float64)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as stream:
            writer(stream)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def json_file(path, payload):
    atomic(path, lambda stream: stream.write(
        (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode()))


def read_cloud(path, channels):
    values = np.fromfile(path, dtype="<f4")
    if values.size % channels or not np.isfinite(values).all():
        raise ValueError(f"Invalid {channels}-channel cloud: {path}")
    return values.reshape(-1, channels)


def voxel_indices(xyz):
    return np.floor((xyz.astype(np.float64) - ORIGIN) / VOXEL).astype(np.int64)


def centroid_lidar(xyz):
    """Reduce an entire scan on the reconstruction grid with a zero intensity channel."""
    xyz = np.asarray(xyz, dtype=np.float32)
    keys, inverse = np.unique(voxel_indices(xyz), axis=0, return_inverse=True)
    counts = np.bincount(inverse)
    result = np.zeros((len(keys), 4), dtype="<f4")
    for axis in range(3):
        result[:, axis] = np.bincount(inverse, weights=xyz[:, axis]) / counts
    # Keep centroids inside their source cell if rounding lands on a boundary.
    mismatched = voxel_indices(result[:, :3]) != keys
    if mismatched.any():
        centers = (ORIGIN + (keys + 0.5) * VOXEL).astype(np.float32)
        result[:, :3][mismatched] = np.nextafter(result[:, :3][mismatched], centers[mismatched])
        if (voxel_indices(result[:, :3]) != keys).any():
            raise RuntimeError("Could not preserve centroid voxel after float32 rounding")
    return result


def in_fault(xyz, region):
    in_roi = ((xyz >= ORIGIN) & (xyz < UPPER)).all(axis=1)
    kind = region["kind"]
    if kind in ("empty", "full_scan"):
        return in_roi & (kind == "full_scan")
    if kind != "azimuth_sector":
        raise ValueError(f"Unknown fault sector {kind}")
    start, end = region["start_rad"], region["end_rad"]
    angle = (np.arctan2(xyz[:, 1], xyz[:, 0]) - start) % (2 * np.pi)
    return in_roi & (angle <= (end - start) % (2 * np.pi))
