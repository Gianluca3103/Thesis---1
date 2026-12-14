"""Select a threshold per branch at the precision of the scored fusion run."""

from __future__ import annotations

import numpy as np
import torch
from tqdm import tqdm

from models.radar_lidar_stage1.sparse import decode_keys, encode_keys
from .clean_selected_metrics import empty_accumulator, summarize
from .eligible_occupancy_metrics import occupancy_counts
from .sparse_geometry import GRID


def best_iou_breakpoints(probability: np.ndarray, occupied: np.ndarray,
                         baselines: tuple[tuple[int, int], ...]) -> list[dict]:
    """Maximize IoU over one sort with shared or per-objective occupancy targets."""
    valid_shapes = (probability.shape, (len(baselines), len(probability))) if probability.ndim == 1 else ()
    if (probability.ndim != 1 or occupied.shape not in valid_shapes
            or not np.isfinite(probability).all()
            or np.any(probability < 0) or np.any(probability > 1)
            or any(not 0 <= tp <= union or not union for tp, union in baselines)):
        raise ValueError("Invalid cached occupancy scores or IoU baseline")

    best = [{"threshold": None, "exact_tp": 0, "false_positive": 0, "iou": tp / union}
            for tp, union in baselines]
    if not len(probability):
        return best
    order = np.argsort(probability)[::-1]
    descending = probability[order]
    # Include every voxel at a tied score before measuring that threshold.
    ends = np.flatnonzero(np.r_[descending[:-1] != descending[1:], True])
    if occupied.ndim == 1:
        true = np.cumsum(occupied[order], dtype=np.int64)[ends]
        false = ends + 1 - true
    for goal, (baseline_tp, baseline_union) in enumerate(baselines):
        if occupied.ndim == 2:
            true = np.cumsum(occupied[goal, order], dtype=np.int64)[ends]
            false = ends + 1 - true
        iou = (baseline_tp + true) / (baseline_union + false)
        # Descending thresholds also visit smaller prediction sets first.
        index = int(np.argmax(iou))
        tp, fp = int(true[index]), int(false[index])
        if (baseline_tp + tp) * baseline_union > baseline_tp * (baseline_union + fp):
            best[goal] = {"threshold": float(descending[ends[index]]), "exact_tp": tp,
                          "false_positive": fp, "iou": float(iou[index])}
    return best


def best_full_scene_breakpoint(probability: np.ndarray, occupied: np.ndarray, *,
                               baseline_tp: int, baseline_union: int) -> dict:
    """Find the exact-scene IoU optimum over all distinct predicted scores."""
    result, = best_iou_breakpoints(probability, occupied, ((baseline_tp, baseline_union),))
    result["full_scene_exact_iou"] = result.pop("iou")
    return result


class BranchSweep:
    def __init__(self, threshold: float, reference: dict):
        self.thresholds = sorted({threshold, *(i / 100 for i in range(1, 101))})
        self.baseline_index = self.thresholds.index(threshold)
        self.reference = reference
        self.predicted = np.zeros(len(self.thresholds), dtype=np.int64)
        self.exact_tp = np.zeros_like(self.predicted)
        self.target_count = 0
        self.frames: list[tuple[np.ndarray, np.ndarray, torch.Tensor]] = []
        self._scores: dict[int, dict] = {}

    def add(self, cells: torch.Tensor, scores: np.ndarray, target: torch.Tensor) -> None:
        keys = encode_keys(cells, GRID.shape_zyx).numpy().astype(np.int32)
        target_keys = encode_keys(target, GRID.shape_zyx).numpy()
        order = np.argsort(scores, kind="stable")
        keys, scores = keys[order], scores[order].astype(np.float32, copy=False)
        hits = np.isin(keys, target_keys)
        cuts = np.searchsorted(scores, np.asarray(self.thresholds, dtype=np.float32), side="left")
        self.predicted += len(keys) - cuts
        self.exact_tp += hits.sum() - np.r_[0, hits.cumsum()][cuts]
        self.target_count += len(target)
        self.frames.append((keys, scores, target))
        self._scores.clear()

    def _exact(self, index: int) -> dict:
        tp, predicted = int(self.exact_tp[index]), int(self.predicted[index])
        return {"threshold": self.thresholds[index], "predicted": predicted,
                "eligible_target": self.target_count, "exact_tp": tp,
                "false_positive": predicted - tp,
                "precision": tp / predicted if predicted else 0.0,
                "recall": tp / self.target_count if self.target_count else 0.0}

    def _tolerant(self, index: int, branch: str) -> dict:
        threshold = self.thresholds[index]
        counts = empty_accumulator()
        for keys, scores, reference in tqdm(self.frames, desc=f"{branch} @ {threshold:.6g}",
                                           unit="frame", leave=False):
            cut = np.searchsorted(scores, np.float32(threshold), side="left")
            prediction = decode_keys(torch.from_numpy(keys[cut:]).long(), GRID.shape_zyx)
            for key, value in occupancy_counts(prediction, reference).items():
                counts[key] += value
            counts["frames"] += 1
            counts["empty_prediction_frames"] += int(len(prediction) == 0)
            counts["empty_target_frames"] += int(len(reference) == 0)
        if counts["predicted"] != self.predicted[index] or counts["exact_tp"] != self.exact_tp[index]:
            raise RuntimeError(f"Exact and tolerant threshold paths disagree for {branch}")
        result = summarize(counts)
        result.update(threshold=threshold, false_positive=counts["predicted"] - counts["exact_tp"],
                      false_positive_0p2m=counts["predicted"] - counts["tolerant_tp_0p2m"])
        return result

    def score(self, threshold: float, branch: str) -> dict:
        index = self.thresholds.index(threshold)
        total = int(self.predicted[index])
        # Equal totals on nested sets imply the same predictions in every frame.
        if total not in self._scores:
            self._scores[total] = self._tolerant(index, branch)
        return dict(self._scores[total], threshold=threshold)

    def select(self, branch: str) -> dict:
        floor = self.reference["precision"]
        floor_near = self.reference["precision_0p2m"]
        exact = [self._exact(index) for index in range(len(self.thresholds))]
        baseline = self.score(self.thresholds[self.baseline_index], branch)
        checked = [baseline]
        best = None
        # Predictions are nested as the threshold rises, so recall is greatest
        # at the first threshold that clears both precision floors.
        for index, row in enumerate(exact):
            if not row["predicted"] or row["precision"] < floor:
                continue
            if index == self.baseline_index:
                score = baseline
            else:
                score = self.score(row["threshold"], branch)
                checked.append(score)
            if score["precision_0p2m"] >= floor_near:
                best = score
                break
        return {"reference": self.reference, "baseline_replay": baseline,
                "selected": best, "exact_sweep": exact, "tolerant_checked": checked}
