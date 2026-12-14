"""Ground-only range-image conditioning and supervision on the Stage II grid."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial import cKDTree

from .sparse_geometry import GRID


ORIGIN = np.asarray(GRID.minimum_xyz)
UPPER = np.asarray(GRID.maximum_xyz)
SIZE = np.asarray(GRID.voxel_xyz)


@dataclass(frozen=True)
class RangeView:
    rows: int = 96
    columns: int = 640
    min_elevation: float = math.radians(-45.0)
    max_elevation: float = math.radians(15.0)
    range_scale: float = 40.0
    residual_scale: float = 2.0

    def directions(self) -> np.ndarray:
        azimuth = angular_centers(self.columns, -math.pi / 2, math.pi / 2)
        elevation = angular_centers(self.rows, self.min_elevation, self.max_elevation)
        a, e = np.meshgrid(azimuth, elevation)
        return np.stack((np.cos(e) * np.cos(a), np.cos(e) * np.sin(a),
                         np.sin(e)), axis=-1).astype(np.float32)


def angular_centers(count: int, low: float, high: float) -> np.ndarray:
    return low + (np.arange(count) + 0.5) * (high - low) / count


def in_roi(xyz: np.ndarray) -> np.ndarray:
    return ((xyz >= ORIGIN) & (xyz < UPPER)).all(axis=-1)


def voxel_keys(xyz: np.ndarray) -> np.ndarray:
    return np.floor((xyz - ORIGIN) / SIZE).astype(np.int64)


def fault_sector(xyz: np.ndarray, region: dict, *, voxel_margin: bool = False) -> np.ndarray:
    if region["kind"] == "empty":
        return np.zeros(xyz.shape[:-1], dtype=bool)
    if region["kind"] != "azimuth_sector":
        raise ValueError("Ground completion expects a partial-loss azimuth sector")
    start, end = float(region["start_rad"]), float(region["end_rad"])
    if not all(math.isfinite(angle) and 0 <= angle < math.tau for angle in (start, end)):
        raise ValueError("Invalid azimuth sector bounds")
    margin = 0.0
    if voxel_margin:
        xyz = ORIGIN + (voxel_keys(xyz) + 0.5) * SIZE
        half_diagonal = math.hypot(*SIZE[:2]) / 2
        radial = np.linalg.norm(xyz[..., :2], axis=-1)
        margin = np.arcsin(half_diagonal / np.maximum(radial, half_diagonal))
    angle = np.arctan2(xyz[..., 1], xyz[..., 0])
    relative = (angle - start) % math.tau
    return (relative >= margin) & (relative <= (end - start) % math.tau - margin)


def plane_support(xyz: np.ndarray, *, seed: int) -> tuple[np.ndarray | None, np.ndarray]:
    """Fit a near-horizontal ground plane using low returns from XY tiles."""
    seeds = xyz[(xyz[:, 2] >= -3.2) & (xyz[:, 2] < -0.5)]
    if len(seeds) < 24:
        return None, seeds[:0]
    blocks = np.floor(seeds[:, :2]).astype(np.int64)
    order = np.argsort(seeds[:, 2], kind="stable")
    _, first = np.unique(blocks[order], axis=0, return_index=True)
    seeds = seeds[order[first]].astype(np.float64)
    if len(seeds) < 12:
        return None, seeds[:0]

    rng = np.random.default_rng(seed)
    triplets = seeds[rng.integers(len(seeds), size=(128, 3))]
    normals = np.cross(triplets[:, 1] - triplets[:, 0], triplets[:, 2] - triplets[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    normals /= np.maximum(lengths[:, None], 1e-12)
    constants = -(normals * triplets[:, 0]).sum(1)
    plausible = (lengths > 1e-4) & (np.abs(normals[:, 2]) >= math.cos(math.radians(25)))
    intercepts = -constants[plausible] / normals[plausible, 2]
    plausible[np.flatnonzero(plausible)] &= (intercepts >= -3.0) & (intercepts <= -0.8)
    if not plausible.any():
        return None, seeds[:0]
    distances = np.abs(seeds @ normals[plausible].T + constants[plausible])
    agreement = distances < 0.16
    best = int(agreement.sum(0).argmax())
    inliers = seeds[agreement[:, best]]
    if len(inliers) < max(12, math.ceil(0.25 * len(seeds))):
        return None, seeds[:0]
    # Refine the winning hypothesis on all of its inliers.
    coefficients, _, rank, _ = np.linalg.lstsq(
        np.column_stack((inliers[:, :2], np.ones(len(inliers)))), inliers[:, 2],
        rcond=None)
    if (rank != 3 or np.linalg.norm(coefficients[:2]) > math.tan(math.radians(25))
            or not -3.0 <= coefficients[2] <= -0.8):
        return None, seeds[:0]
    return coefficients, inliers


def nearest_returns(xyz: np.ndarray, view: RangeView) -> tuple[np.ndarray, np.ndarray]:
    """Return one nearest point index and its range per angular pixel."""
    ranges = np.linalg.norm(xyz, axis=1)
    azimuth = np.arctan2(xyz[:, 1], xyz[:, 0])
    elevation = np.arctan2(xyz[:, 2], np.linalg.norm(xyz[:, :2], axis=1))
    columns = np.floor((azimuth + math.pi / 2) * view.columns / math.pi).astype(np.int64)
    rows = np.floor((elevation - view.min_elevation) * view.rows /
                    (view.max_elevation - view.min_elevation)).astype(np.int64)
    valid = ((rows >= 0) & (rows < view.rows) & (columns >= 0) &
             (columns < view.columns) & (ranges > 0))
    order = np.flatnonzero(valid)
    order = order[np.argsort(ranges[order], kind="stable")]
    cells, first = np.unique(rows[order] * view.columns + columns[order], return_index=True)
    shape = (view.rows, view.columns)
    seen = np.full(shape, -1, dtype=np.int64)
    distance = np.zeros(shape, dtype=np.float32)
    seen.flat[cells] = order[first]
    distance.flat[cells] = ranges[order[first]]
    return seen, distance


def ground_condition(faulty: np.ndarray, region: dict, view: RangeView,
                     directions: np.ndarray, *, seed: int) -> dict:
    """Build the complete inference input from faulty LiDAR and its fault mask."""
    seen, distance = nearest_returns(faulty, view)
    plane, inliers = plane_support(faulty, seed=seed)
    prior = np.zeros_like(distance)
    eligible = np.zeros_like(distance, dtype=bool)
    damaged = fault_sector(directions, region)
    if plane is not None:
        denominator = directions[..., 2] - directions[..., :2] @ plane[:2]
        forward = denominator < -1e-4
        prior[forward] = plane[2] / denominator[forward]
        xyz = prior[..., None] * directions
        eligible = forward & in_roi(xyz) & damaged & (seen == -1)
        if eligible.any():
            distances, _ = cKDTree(inliers[:, :2]).query(xyz[eligible, :2])
            eligible[eligible] = distances <= 8.0
    prior[~eligible] = 0
    return {"condition": np.stack((distance / view.range_scale, seen >= 0, damaged,
                                   prior / view.range_scale, eligible)).astype(np.float32),
            "candidate": eligible, "prior": prior, "plane": plane}


def _unobserved(xyz: np.ndarray, faulty: np.ndarray) -> np.ndarray:
    occupied = {tuple(key) for key in voxel_keys(faulty[in_roi(faulty)])}
    return np.fromiter((tuple(key) not in occupied for key in voxel_keys(xyz)),
                       dtype=bool, count=len(xyz))


def one_per_voxel(xyz: np.ndarray, scores: np.ndarray) -> np.ndarray:
    order = np.argsort(-scores, kind="stable")
    _, first = np.unique(voxel_keys(xyz[order]), axis=0, return_index=True)
    return order[first]


def clean_ground_mask(clean: np.ndarray, *, seed: int) -> np.ndarray | None:
    """Ground labels for the clean scan, or None when the plane fit is unsupported."""
    plane, _ = plane_support(clean, seed=seed)
    if plane is None:
        return None
    return np.abs(clean[:, 2] - clean[:, :2] @ plane[:2] - plane[2]) <= 0.15


def ground_targets(clean: np.ndarray, faulty: np.ndarray, region: dict,
                   view: RangeView, directions: np.ndarray, condition: dict,
                   *, seed: int, audit: dict | None = None) -> dict:
    """Derive clean ground pseudo-labels independently of the faulty plane fit."""
    ground = clean_ground_mask(clean, seed=seed)
    seen, _ = nearest_returns(clean, view)
    positive = np.zeros_like(condition["candidate"])
    residual = np.zeros_like(condition["prior"])
    offset = np.zeros((*positive.shape, 3), dtype=np.float32)
    reference = clean[:0]
    if ground is not None:
        inside = in_roi(clean)
        missing_ids = np.flatnonzero(ground & inside & fault_sector(
            clean, region, voxel_margin=True))
        missing_ids = missing_ids[_unobserved(clean[missing_ids], faulty)]
        reference = clean[missing_ids]
        missing = np.zeros(len(clean), dtype=bool)
        missing[missing_ids] = True
        pixels = np.flatnonzero(condition["candidate"].ravel() & (seen.ravel() >= 0))
        pixels = pixels[missing[seen.ravel()[pixels]]]
        points = clean[seen.ravel()[pixels]]
        rays = directions.reshape(-1, 3)[pixels]
        target_ranges = (points * rays).sum(-1)
        target_residual = (target_ranges - condition["prior"].ravel()[pixels]) / view.residual_scale
        target_offset = points - target_ranges[:, None] * rays
        # Restrict supervision to corrections representable by the decoder.
        reachable = (np.abs(target_residual) <= 1.0) & (np.abs(target_offset) <= 0.25).all(1)
        if audit is not None:
            audit.update(raw_m=target_residual * view.residual_scale,
                         reachable=int(reachable.sum()),
                         matched_voxels=len(np.unique(voxel_keys(points), axis=0)))
        pixels, points = pixels[reachable], points[reachable]
        target_offset = target_offset[reachable]
        chosen = one_per_voxel(points, -np.linalg.norm(target_offset, axis=1))
        positive.flat[pixels[chosen]] = True
        residual.flat[pixels[chosen]] = target_residual[reachable][chosen]
        offset.reshape(-1, 3)[pixels[chosen]] = target_offset[chosen]
        reference = reference[one_per_voxel(reference, np.zeros(len(reference)))]
    return {"positive": positive, "residual": residual,
            "offset": np.moveaxis(offset, -1, 0), "reference": reference,
            "labelled": ground is not None}


def added_points(ranges: np.ndarray, offsets: np.ndarray, scores: np.ndarray,
                 selected: np.ndarray, directions: np.ndarray, faulty: np.ndarray,
                 region: dict) -> np.ndarray:
    """Project and keep the highest-confidence new point in each allowed voxel."""
    return scored_added_points(ranges, offsets, scores, selected, directions, faulty, region)[0]


def scored_added_points(ranges: np.ndarray, offsets: np.ndarray, scores: np.ndarray,
                        selected: np.ndarray, directions: np.ndarray, faulty: np.ndarray,
                        region: dict) -> tuple[np.ndarray, np.ndarray]:
    xyz = ranges[selected, None] * directions[selected] + offsets[selected]
    confidence = scores[selected]
    allowed = (ranges[selected] > 0) & np.isfinite(xyz).all(1) & in_roi(xyz)
    xyz, confidence = xyz[allowed], confidence[allowed]
    allowed = fault_sector(xyz, region, voxel_margin=True) & _unobserved(xyz, faulty)
    xyz, confidence = xyz[allowed], confidence[allowed]
    chosen = one_per_voxel(xyz, confidence)
    return xyz[chosen], confidence[chosen]
