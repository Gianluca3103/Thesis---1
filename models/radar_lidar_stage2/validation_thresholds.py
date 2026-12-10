"""Calculate fixed and optimized validation IoUs from one set of scores."""

from dataclasses import dataclass

import numpy as np
import torch

from models.radar_lidar_stage1.sparse import decode_keys, encode_keys

from .clean_selected_metrics import (
    add_occupancy_frame, completion_summary, empty_accumulator, full_frame_voxels, summarize,
)
from .parallel_threshold_sweep import best_iou_breakpoints
from .sparse_geometry import GRID, sorted_unique


@dataclass
class ValidationFrame:
    keys: np.ndarray
    probability: np.ndarray
    occupied: np.ndarray
    gate_target: torch.Tensor
    clean: torch.Tensor
    observed: torch.Tensor


class TunedOccupancyValidation:
    """Cache compact occupancy scores for one validation epoch."""

    def __init__(self) -> None:
        self.frames: list[ValidationFrame] = []
        self.faulty = empty_accumulator()
        self.gate_targets = 0

    def add(self, candidates, probability, occupied, clean_xyz, observed_xyz):
        clean, observed, _ = full_frame_voxels(clean_xyz, observed_xyz, candidates[:0])
        add_occupancy_frame(self.faulty, observed, clean)
        self.gate_targets += int(occupied.sum())
        keys = encode_keys(candidates, GRID.shape_zyx).numpy().astype(np.int32)
        self.frames.append(ValidationFrame(
            keys, probability.numpy(), occupied.numpy(), candidates[occupied], clean, observed))

    def metrics(self, reference_threshold: float) -> dict:
        if not self.frames:
            raise ValueError("No validation frames were scored")
        original_tp = self.faulty["exact_tp"]
        original_union = self.faulty["eligible_target"] + self.faulty["predicted"] - original_tp
        scores = np.concatenate([frame.probability for frame in self.frames])
        hits = np.concatenate([frame.occupied for frame in self.frames])
        full, gate = best_iou_breakpoints(
            scores, hits, ((original_tp, max(1, original_union)), (0, max(1, self.gate_targets))))
        del scores, hits

        selected = {
            "full_scene": 1.001 if full["threshold"] is None else full["threshold"],
            "in_gate": 1.001 if gate["threshold"] is None else gate["threshold"],
        }
        summaries = {}
        for threshold in dict.fromkeys((reference_threshold, *selected.values())):
            missing = empty_accumulator()
            completed = empty_accumulator()
            for frame in self.frames:
                keys = frame.keys[frame.probability >= np.float32(threshold)]
                predicted = decode_keys(torch.from_numpy(keys).long(), GRID.shape_zyx)
                add_occupancy_frame(missing, predicted, frame.gate_target)
                scene = sorted_unique(torch.cat((frame.observed, predicted)), GRID.shape_zyx)
                add_occupancy_frame(completed, scene, frame.clean)
            summaries[threshold] = {
                "threshold": threshold, "missing_cell_additions": summarize(missing),
                "full_scene": completion_summary(self.faulty, completed),
            }

        tuned = {name: summaries[threshold] for name, threshold in selected.items()}
        for name, threshold_result in (("full_scene", full), ("in_gate", gate)):
            report = tuned[name]
            missing = report["missing_cell_additions"]
            if (missing["exact_tp"] != threshold_result["exact_tp"] or
                    missing["predicted"] - missing["exact_tp"] != threshold_result["false_positive"] or
                    report["full_scene"]["completed"]["exact_tp"] != original_tp + missing["exact_tp"] or
                    report["full_scene"]["added_cells"] != missing["predicted"]):
                raise RuntimeError("Threshold sweep and full reconstruction counts disagree")
        return {**summaries[reference_threshold], "tuned": tuned}
