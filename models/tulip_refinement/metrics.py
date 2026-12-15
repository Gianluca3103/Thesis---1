"""Paired geometric metrics on the locked reconstructed support."""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.spatial import cKDTree

from .geometry import (MEASURED, PROVENANCE, REFINED, STATUS, assert_invariants,
                       project_scene, supervision, voxel_keys)


def key_records(keys):
    return np.ascontiguousarray(keys, dtype=np.int64).view(np.dtype("V24")).ravel()


def occupancy(original, refined, clean):
    a, b, c = [np.unique(key_records(voxel_keys(xyz))) for xyz in (original, refined, clean)]
    if not np.array_equal(a, b):
        raise AssertionError("Original and refined occupancies differ")
    return len(np.intersect1d(a, c, assume_unique=True)), len(np.union1d(a, c)), len(a)


def normals(clean_xyz, reference, radius=0.5):
    out = np.zeros_like(reference, dtype=np.float64)
    if len(clean_xyz) < 6:
        return out, np.zeros(len(reference), dtype=bool)
    distances, neighbors = cKDTree(clean_xyz).query(reference, k=min(16, len(clean_xyz)),
                                                   distance_upper_bound=radius)
    valid_neighbor = np.isfinite(distances)
    counts = valid_neighbor.sum(axis=1)
    selected = clean_xyz[np.minimum(neighbors, len(clean_xyz) - 1)].astype(np.float64)
    selected = np.where(valid_neighbor[..., None], selected, 0)
    mean = selected.sum(axis=1) / counts.clip(min=1)[:, None]
    centered = np.where(valid_neighbor[..., None], selected - mean[:, None], 0)
    covariance = centered.transpose(0, 2, 1) @ centered / counts.clip(min=1)[:, None, None]
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    valid = (counts >= 6) & (eigenvalues[:, 1] > 1e-8)
    out[valid] = eigenvectors[valid, :, 0]
    return out, valid


def geometry_sums(original, refined, clean, clean_region):
    counts = Counter()
    if not len(original) or not len(clean_region):
        return counts
    clean_tree = cKDTree(clean_region)
    matches = [clean_tree.query(points) for points in (original, refined)]
    for label, (points, (distance, _)) in zip(("original", "refined"), zip((original, refined), matches)):
        counts[f"{label}_chamfer_forward"] = distance.sum()
        counts[f"{label}_chamfer_reverse"] = cKDTree(points).query(clean_region)[0].sum()
    counts["chamfer_forward_count"], counts["chamfer_reverse_count"] = len(original), len(clean_region)
    nearest = np.stack([match[1] for match in matches])
    indices, lookup = np.unique(nearest, return_inverse=True)
    vectors, valid = normals(clean, clean_region[indices])
    lookup = lookup.reshape(nearest.shape)
    paired = valid[lookup].all(axis=0)
    counts["plane_count"] = int(paired.sum())
    for label, points, index, mapped in zip(("original", "refined"), (original, refined), nearest, lookup):
        delta = points[paired] - clean_region[index[paired]]
        counts[f"{label}_plane"] = np.abs(np.einsum("ni,ni->n", delta, vectors[mapped[paired]])).sum()
    return counts


def frame_scores(original, refined, provenance, status, clean, grid):
    assert_invariants(original, refined, provenance, status)
    if (status.dtype != np.uint8 or status.shape != (len(original),) or np.any(status >= len(STATUS))
            or not np.array_equal(status == 0, provenance == MEASURED)):
        raise ValueError("Invalid persisted point status")
    projection = project_scene(original, provenance, grid)
    target, mask = supervision(original, projection, clean, grid)
    paired = mask.ravel()[projection.pixel_index]
    idx = projection.point_index[paired]
    clean_range = target.ravel()[projection.pixel_index[paired]]
    visible = np.isin(key_records(voxel_keys(clean)), np.unique(key_records(
        voxel_keys(original[provenance != MEASURED]))))
    added = provenance != MEASURED
    counts = geometry_sums(original[added], refined[added], clean, clean[visible])
    hit, union, occupied = occupancy(original, refined, clean)
    projected = projection.point_pixels >= 0
    grouped = np.bincount(projection.point_pixels[projected])
    collided = grouped > 1
    counts.update({
        "frames": 1, "original_points": len(original), "refined_points": len(refined),
        "measured_points": int((~added).sum()), "added_points": int(added.sum()),
        "moved_points": int((status == REFINED).sum()), "range_count": len(idx),
        "occupancy_intersection": hit, "occupancy_union": union, "original_voxels": occupied,
        "projected_points": int(projected.sum()), "projection_collision_pixels": int(collided.sum()),
        "points_in_collision_pixels": int(grouped[collided].sum()),
        "original_range": np.abs(np.linalg.norm(original[idx] - grid.origin, axis=1) - clean_range).sum(),
        "refined_range": np.abs(np.linalg.norm(refined[idx] - grid.origin, axis=1) - clean_range).sum(),
    })
    for code, name in enumerate(STATUS):
        counts[f"status_{name}"] = int((status == code).sum())
    for code, name in enumerate(PROVENANCE):
        counts[f"{name}_points"] = int((provenance == code).sum())
        counts[f"{name}_moved"] = int(((provenance == code) & (status == REFINED)).sum())
    return counts


def summarize(counts):
    def mean(total, denominator):
        return float(counts[total] / counts[denominator]) if counts[denominator] else None

    metrics = {}
    for label in ("original", "refined"):
        forward = mean(f"{label}_chamfer_forward", "chamfer_forward_count")
        reverse = mean(f"{label}_chamfer_reverse", "chamfer_reverse_count")
        metrics[label] = {
            "range_mae_m": mean(f"{label}_range", "range_count"),
            "symmetric_chamfer_l1_m": (forward + reverse) / 2 if forward is not None and reverse is not None else None,
            "point_to_plane_mae_m": mean(f"{label}_plane", "plane_count"),
            "occupancy_iou_vs_clean": mean("occupancy_intersection", "occupancy_union"),
            "point_count": counts[f"{label}_points"],
        }
    return {
        **metrics, "frames": counts["frames"],
        "point_count_preserved": counts["original_points"] == counts["refined_points"],
        "measured_xyz_preserved": True,
        "original_refined_occupancy_iou": 1.0 if counts["original_voxels"] else None,
        "projection": {"assigned_points": counts["projected_points"],
                       "off_grid_points": counts["original_points"] - counts["projected_points"],
                       "collision_pixels": counts["projection_collision_pixels"],
                       "points_in_collision_pixels": counts["points_in_collision_pixels"]},
        "reconstructed_refined_pct": 100 * counts["moved_points"] / counts["added_points"]
        if counts["added_points"] else None,
        "refinement_by_source": {name: {"points": counts[f"{name}_points"],
                                        "moved": counts[f"{name}_moved"]}
                                 for name in PROVENANCE},
        "reconstructed_status": {name: counts[f"status_{name}"] for name in STATUS[1:]},
        "reconstructed_status_pct": {name: 100 * counts[f"status_{name}"] / counts["added_points"]
                                     if counts["added_points"] else None for name in STATUS[1:]},
        "range_matched_points": counts["range_count"], "plane_matched_points": counts["plane_count"],
        "chamfer_original_reference_counts": [counts["chamfer_forward_count"],
                                              counts["chamfer_reverse_count"]],
    }
