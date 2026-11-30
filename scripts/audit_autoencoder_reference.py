"""Independent occupied-voxel set metrics for the autoencoder audit.

This module deliberately does not import the training metric, sparse key
encoder, or model code. BXYZ coordinates include the batch index. Out-of-grid
predictions raise instead of being clipped or silently discarded.
"""

from __future__ import annotations

import math
import numpy as np


def _set(coords, *, shape_xyz: tuple[int, int, int] | None = None) -> set[tuple[int, ...]]:
    values = np.asarray(coords)
    if values.ndim != 2 or values.shape[1] not in (3, 4):
        raise ValueError("Coordinates must have shape [N,3] or [N,4]")
    if not np.issubdtype(values.dtype, np.integer):
        raise ValueError("Coordinates must be integer voxel indices")
    if shape_xyz is not None:
        spatial = values[:, -3:]
        if np.any(spatial < 0) or np.any(spatial >= np.asarray(shape_xyz)):
            raise ValueError("Out-of-grid coordinates must not be clipped")
    return {tuple(int(v) for v in row) for row in values}


def counts(predicted, target, *, shape_xyz: tuple[int, int, int] | None = None) -> dict:
    p = _set(predicted, shape_xyz=shape_xyz)
    t = _set(target, shape_xyz=shape_xyz)
    tp = len(p & t)
    return {"tp": tp, "fp": len(p - t), "fn": len(t - p),
            "predicted": len(p), "target": len(t)}


def rates(value: dict) -> dict:
    tp, fp, fn = (int(value[key]) for key in ("tp", "fp", "fn"))
    union = tp + fp + fn
    predicted, target = tp + fp, tp + fn
    return {**value, "iou": tp / union if union else None,
            "precision": tp / predicted if predicted else None,
            "recall": tp / target if target else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None}


def select_logits(coordinates, logits, threshold: float,
                  *, shape_xyz: tuple[int, int, int] | None = None) -> np.ndarray:
    if not 0 < threshold < 1:
        raise ValueError("Threshold must lie strictly inside (0,1)")
    coords = np.asarray(coordinates)
    scores = np.asarray(logits).reshape(-1)
    if len(coords) != len(scores) or not np.isfinite(scores).all():
        raise ValueError("Coordinates and finite logits must align")
    selected = coords[scores >= math.log(threshold / (1 - threshold))]
    _set(selected, shape_xyz=shape_xyz)
    return selected


def aggregate(rows: list[dict]) -> dict:
    total = {key: sum(int(row[key]) for row in rows)
             for key in ("tp", "fp", "fn", "predicted", "target")}
    macro = [rates(row)["iou"] for row in rows]
    nonempty = [x for x in macro if x is not None]
    return {**rates(total), "frames": len(rows),
            "macro_iou": sum(nonempty) / len(nonempty) if nonempty else None,
            "empty_union_frames": len(rows) - len(nonempty)}
