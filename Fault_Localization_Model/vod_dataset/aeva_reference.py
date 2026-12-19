"""Read Aeva scans without storing a second copy of their point arrays."""

import json
from pathlib import Path

import numpy as np


AEVA_MAGIC = b"SF32\0AE\x01"


def load_aeva_points(path: Path) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.uint8)
    if raw.size % 29:
        raise ValueError(f"Malformed 29-byte Aeva records: {path}")
    points = raw.reshape(-1, 29)[:, :16].copy().view("<f4").reshape(-1, 4)
    return points[np.isfinite(points).all(axis=1)]


def encode_aeva_reference(path: Path) -> bytes:
    stat = path.stat()
    return AEVA_MAGIC + json.dumps(
        [str(path), stat.st_size, stat.st_mtime_ns], separators=(",", ":")
    ).encode()


def read_aeva_reference(payload: bytes) -> np.ndarray:
    source, expected_bytes, expected_mtime = json.loads(payload)
    path = Path(source)
    stat = path.stat()
    if (stat.st_size, stat.st_mtime_ns) != (expected_bytes, expected_mtime):
        raise ValueError(f"Referenced Aeva scan has changed: {path}")
    return load_aeva_points(path)
