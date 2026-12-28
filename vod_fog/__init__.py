"""Reproduce the VoD-Fog evaluation levels on raw sensor-frame LiDAR scans.

Vectorized adaptation of Martin Hahner et al., ICCV 2021 (CC BY-NC 4.0).
See CACHE.md and LICENSE-Hahner.txt for attribution and implementation details.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np

ALPHAS = (0.0, 0.03, 0.06, 0.10, 0.20)
NAMES = ("Clear", "Light", "Moderate", "Dense", "Severe")


def frame_seed(seed, frame, level):
    """Derive a stable per-scan random stream independent of processing order."""
    return int(np.random.SeedSequence([seed, int(frame), level]).generate_state(1)[0])


@lru_cache(maxsize=4)
def _lookup(level):
    with np.load(Path(__file__).with_name("hahner_20ns.npz"), allow_pickle=False) as data:
        table = data[f"L{level}"]
    if table.shape != (2001, 2) or not np.isfinite(table).all():
        raise ValueError("Invalid 20 ns fog response table")
    table.flags.writeable = False
    return table


def inject(scan, level, *, seed=42):
    """Return a new float32 XYZI scan and a boolean diagnostic mask of soft echoes.

    The mask is ground-truth information. Only the scan is a model input.
    Input intensities are in native VoD units (0 to 255). Run before cropping.
    """
    if not isinstance(level, (int, np.integer)) or not 0 <= level <= 4:
        raise ValueError("VoD-Fog level must be an integer from 0 to 4")
    points = np.asarray(scan, dtype="<f4")
    if points.ndim != 2 or points.shape[1] != 4 or not np.isfinite(points).all():
        raise ValueError("Expected a finite N x 4 LiDAR array")
    intensity = points[:, 3]
    if np.any((intensity < 0) | (intensity > 255)):
        raise ValueError("Expected native VoD intensity in [0, 255]")
    out = points.copy()
    if level == 0:
        return out, np.zeros(len(points), dtype=bool)

    r = np.linalg.norm(points[:, :3], axis=1)
    out[:, 3] = np.rint(intensity * np.exp(-2 * ALPHAS[level] * r))
    # Match the original ParameterSet(alpha=..., gamma=1e-6) initialization:
    # beta is computed at the default alpha before the per-level override.
    beta = 0.046 / (np.log(20.0) / 0.06)
    beta0 = 1e-6 / np.pi
    indices = np.rint(np.minimum(r, 200) * 10).astype(np.int32)
    distance, response = _lookup(level)[indices].T
    # NumPy's scalar **2 can differ by one ULP from np.square. Use the
    # original scalar power for probable winners and all near ties.
    strength = response * intensity
    soft = strength * np.square(r) * beta / beta0
    possible = soft >= out[:, 3] * (1.0 - 1e-5)
    square = np.fromiter((v ** 2 for v in r[possible]), dtype=np.float64)
    soft[possible] = np.minimum(strength[possible] * square * beta / beta0, 255)
    echo = (soft > out[:, 3]) & (r > 0)
    # Upstream P_R_fog_soft draws one unused integer, then samples v1 noise
    # only for winning soft returns, in input order. Do not filter by clean XYZ.
    rng = np.random.default_rng(seed)
    rng.integers(1, 20, size=1)
    ranges = r[echo]
    # Replicate the precision of scalar float32 +/- int on NumPy 1.x and 2.x.
    bounds = ranges.astype(type(np.float32(0) + 10), copy=False)
    noisy = rng.uniform(bounds - 10, bounds + 10)
    if np.any(noisy == 0):
        raise FloatingPointError("Zero distance in the original v1 range-noise model")
    scale = distance[echo] / ranges
    xyz = points[echo, :3] * scale[:, None]
    out[echo, :3] = xyz * (ranges / noisy)[:, None]
    out[echo, 3] = soft[echo]
    if not np.isfinite(out).all():
        raise FloatingPointError("Non-finite fog output")
    return out, echo


def read_scan(path):
    """Read an uncompressed four-channel VoD .bin file."""
    path = Path(path)
    if not path.stat().st_size or path.stat().st_size % 16:
        raise ValueError(f"Empty or malformed VoD XYZI scan at {path}")
    return np.fromfile(path, dtype="<f4").reshape(-1, 4)
