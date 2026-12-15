"""Native range projection, conservative collisions and fixed-voxel updates."""

from __future__ import annotations

from dataclasses import dataclass
import json

import numpy as np

from models.radar_lidar_stage2.sparse_geometry import GRID


MEASURED, LIDAR, RADAR = range(3)
PROVENANCE = ("measured", "lidar_head", "radar_head")
ORIGIN = np.asarray(GRID.minimum_xyz)
SIZE = np.asarray(GRID.voxel_xyz)
CHANNELS = 9
REFERENCE_GRID = "reference_sensor_approximate"


@dataclass(frozen=True)
class NativeGrid:
    elevations: np.ndarray
    columns: int
    azimuth_offset: float
    azimuth_corrections: np.ndarray
    origin: np.ndarray
    minimum: float
    maximum: float
    beam_error: float | None
    directions: np.ndarray
    mode: str

    @property
    def shape(self):
        return len(self.elevations), self.columns

    @classmethod
    def read(cls, path, *, allow_synthetic=False, allow_reference_grid=False):
        payload = json.loads(path.read_text(encoding="utf-8"))
        mode = payload.get("geometry_mode")
        permitted = {"calibrated_native"}
        if allow_synthetic:
            permitted.add("synthetic_test")
        if allow_reference_grid:
            permitted.add(REFERENCE_GRID)
        if mode not in permitted:
            raise ValueError("Provide a calibrated_native ray grid or opt in to a reference sensor grid.")
        if not payload.get("calibration_source"):
            raise ValueError("The ray grid needs its calibration source recorded")
        return cls.from_mapping(payload)

    @classmethod
    def from_mapping(cls, cfg):
        elevations = np.asarray(cfg["beam_elevations_rad"], dtype=np.float64)
        columns = cfg["azimuth_bins"]
        span = float(cfg["azimuth_span_rad"])
        offset = float(cfg["azimuth_offset_rad"])
        lo, hi = float(cfg["min_range_m"]), float(cfg["max_range_m"])
        origin = np.asarray(cfg.get("origin_xyz_m", [0.0, 0.0, 0.0]), dtype=np.float64)
        corrections = np.asarray(cfg.get("beam_azimuth_corrections_rad", np.zeros(elevations.size)),
                                 dtype=np.float64)
        error = cfg.get("max_beam_error_rad")
        if (elevations.ndim != 1 or len(elevations) < 2 or not np.isfinite(elevations).all()
                or not np.all(np.diff(elevations) > 0) or not np.all(np.abs(elevations) < np.pi / 2)
                or type(columns) is not int or columns < 2 or not np.isclose(span, np.pi * 2, atol=1e-8, rtol=0)
                or not np.isfinite([offset, lo, hi]).all() or not 0 < lo < hi
                or origin.shape != (3,) or not np.isfinite(origin).all()
                or corrections.shape != elevations.shape or not np.isfinite(corrections).all()):
            raise ValueError("Invalid calibrated full-sweep range grid")
        if error is not None and (not np.isfinite(error) or not 0 < error < np.pi / 2):
            raise ValueError("Invalid maximum beam error")
        azimuth = offset + corrections[:, None] + (np.arange(columns) + 0.5) * (2 * np.pi / columns)
        pitch = elevations[:, None]
        directions = np.stack(np.broadcast_arrays(
            np.cos(pitch) * np.cos(azimuth), np.cos(pitch) * np.sin(azimuth), np.sin(pitch)), axis=-1)
        return cls(elevations, columns, offset, corrections, origin, lo, hi, error, directions,
                   cfg.get("geometry_mode", "calibrated_native"))

    def project(self, xyz):
        shifted = xyz.astype(np.float64) - self.origin
        x, y, z = shifted.T
        depth = np.linalg.norm(shifted, axis=1)
        pitch = np.arctan2(z, np.hypot(x, y))
        right = np.searchsorted(self.elevations, pitch).clip(0, len(self.elevations) - 1)
        left = (right - 1).clip(0)
        row = np.where(pitch - self.elevations[left] <= self.elevations[right] - pitch, left, right)
        azimuth = (np.arctan2(y, x) - self.azimuth_offset - self.azimuth_corrections[row]) % (2 * np.pi)
        col = np.minimum((azimuth * self.columns / (2 * np.pi)).astype(np.int64), self.columns - 1)
        valid = (depth >= self.minimum) & (depth <= self.maximum)
        if self.beam_error is not None:
            valid &= np.abs(pitch - self.elevations[row]) <= self.beam_error
        else:
            lower = self.elevations[0] - (self.elevations[1] - self.elevations[0]) / 2
            upper = self.elevations[-1] + (self.elevations[-1] - self.elevations[-2]) / 2
            valid &= (pitch >= lower) & (pitch <= upper)
        return np.where(valid, row * self.columns + col, -1), depth


def voxel_keys(xyz):
    return np.floor((xyz.astype(np.float64) - ORIGIN) / SIZE).astype(np.int64)


def ray_interval(origin, directions, keys, minimum, maximum):
    """Slab intersections with an interior margin for the XYZ output cast."""
    face = ORIGIN + keys * SIZE
    lower, upper = face + 1e-5 - origin, face + SIZE - 1e-5 - origin
    parallel = np.abs(directions) < 1e-12
    missed = (parallel & ((lower > 0) | (upper < 0))).any(axis=1)
    safe = np.where(parallel, 1, directions)
    a, b = lower / safe, upper / safe
    enter = np.maximum(np.where(parallel, -np.inf, np.minimum(a, b)).max(axis=1), minimum)
    leave = np.minimum(np.where(parallel, np.inf, np.maximum(a, b)).min(axis=1), maximum)
    return enter, leave, ~missed & (leave - enter > 1e-5)


def nearest_indices(pixels, depths, size):
    nearest = np.full(size, -1, dtype=np.int64)
    point = np.flatnonzero(pixels >= 0)
    order = point[np.lexsort((point, depths[point], pixels[point]))]
    unique, first = np.unique(pixels[order], return_index=True)
    nearest[unique] = order[first]
    return nearest


@dataclass
class Projection:
    channels: np.ndarray
    base: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    point_index: np.ndarray
    pixel_index: np.ndarray
    point_pixels: np.ndarray
    status: np.ndarray


# Status codes describe each original point. The output retains this indexing.
FIXED, OFF_GRID, COLLISION, NO_INTERVAL, ELIGIBLE, REFINED, NUMERIC_REJECT, UNCHANGED = range(8)
STATUS = ("measured", "off_grid", "collision", "no_ray_interval", "eligible",
          "refined", "numeric_reject", "unchanged")


def project_scene(xyz, provenance, grid):
    shape = grid.shape
    size = int(np.prod(shape))
    pixel, depth = grid.project(xyz)
    present = pixel >= 0
    counts = np.bincount(pixel[present], minlength=size)
    status = np.full(len(xyz), FIXED, dtype=np.uint8)
    recon = provenance != MEASURED
    status[recon & ~present] = OFF_GRID
    candidates = np.flatnonzero(recon & present)
    blocked = counts[pixel[candidates]] > 1
    status[candidates[blocked]] = COLLISION
    candidates = candidates[~blocked]
    directions = grid.directions.reshape(-1, 3)[pixel[candidates]]
    lower, upper, valid = ray_interval(grid.origin, directions, voxel_keys(xyz[candidates]),
                                       grid.minimum, grid.maximum)
    status[candidates[~valid]] = NO_INTERVAL
    selected, selected_pixel = candidates[valid], pixel[candidates[valid]]
    status[selected] = ELIGIBLE
    lo, hi = np.zeros(size, np.float32), np.zeros(size, np.float32)
    lo[selected_pixel], hi[selected_pixel] = lower[valid], upper[valid]

    nearest = np.full((3, size), np.inf)
    np.minimum.at(nearest, (provenance[present], pixel[present]), depth[present])
    masks = np.isfinite(nearest)
    base = nearest.min(axis=0)
    base = np.where(np.isfinite(base), base, 0.0).astype(np.float32)
    ranges = np.where(masks, nearest, 0.0)
    eligible = np.zeros(size, dtype=bool)
    eligible[selected_pixel] = True
    channels = np.vstack((base[None] / grid.maximum, ranges / grid.maximum, masks,
                          np.log1p(counts)[None], eligible[None])).astype(np.float32)
    return Projection(channels.reshape(CHANNELS, *shape), base.reshape(shape), lo.reshape(shape),
                      hi.reshape(shape), selected, selected_pixel, pixel, status)


def supervision(xyz, projection, clean, grid):
    """Visible clean return on the same ray and voxel, within the feasible segment."""
    pixel, depth = grid.project(clean)
    winners = nearest_indices(pixel, depth, int(np.prod(grid.shape)))
    selected = projection.pixel_index
    match = winners[selected]
    has_target = match >= 0
    p = selected[has_target]
    clean_index = match[has_target]
    original_index = projection.point_index[has_target]
    measured = depth[clean_index]
    feasible = ((voxel_keys(clean[clean_index]) == voxel_keys(xyz[original_index])).all(axis=1)
                & (measured >= projection.lower.ravel()[p]) & (measured <= projection.upper.ravel()[p]))
    target = np.zeros(grid.shape, dtype=np.float32)
    mask = np.zeros(grid.shape, dtype=bool)
    target.ravel()[p[feasible]] = measured[feasible]
    mask.ravel()[p[feasible]] = True
    return target, mask


def assert_invariants(original, refined, provenance, status=None):
    if original.shape != refined.shape or original.dtype != refined.dtype or len(provenance) != len(original):
        raise AssertionError("Refinement changed point count or XYZ representation")
    measured = provenance == MEASURED
    if original[measured].tobytes() != refined[measured].tobytes():
        raise AssertionError("Refinement changed measured LiDAR coordinates")
    if not np.array_equal(voxel_keys(original), voxel_keys(refined)):
        raise AssertionError("Refinement changed a point's voxel or the occupied voxel set")
    if status is not None:
        moved = status == REFINED
        if original[~moved].tobytes() != refined[~moved].tobytes():
            raise AssertionError("Refinement changed an unresolved point")


def refine_xyz(xyz, provenance, projection, predicted, grid):
    output = xyz.copy()
    status = projection.status.copy()
    points, pixels = projection.point_index, projection.pixel_index
    values = np.asarray(predicted).reshape(grid.shape).ravel()[pixels]
    low, high = projection.lower.ravel()[pixels], projection.upper.ravel()[pixels]
    inside = np.isfinite(values) & (values >= low) & (values <= high)
    proposals = (grid.origin + grid.directions.reshape(-1, 3)[pixels[inside]]
                 * values[inside, None]).astype(xyz.dtype)
    safe_points = points[inside]
    same = (voxel_keys(proposals) == voxel_keys(xyz[safe_points])).all(axis=1)
    changed = np.linalg.norm(proposals - xyz[safe_points], axis=1) > 1e-6
    move = same & changed
    output[safe_points[move]] = proposals[move]
    status[points] = NUMERIC_REJECT
    status[safe_points[same]] = UNCHANGED
    status[safe_points[move]] = REFINED
    assert_invariants(xyz, output, provenance, status)
    return output, status


def range_image(xyz, grid):
    pixel, depth = grid.project(xyz)
    nearest = np.full(int(np.prod(grid.shape)), np.inf)
    valid = pixel >= 0
    np.minimum.at(nearest, pixel[valid], depth[valid])
    return np.where(np.isfinite(nearest), nearest, np.nan).reshape(grid.shape)
