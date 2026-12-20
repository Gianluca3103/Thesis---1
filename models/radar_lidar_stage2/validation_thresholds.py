"""Calculate fixed and optimized validation IoUs from one set of scores."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch

from models.radar_lidar_stage1.sparse import decode_keys, encode_keys

from .clean_selected_metrics import (
    add_occupancy_frame, completion_summary, empty_accumulator, full_frame_voxels, summarize,
)
from .parallel_threshold_sweep import best_iou_breakpoints
from .radar_ground_metrics import RadarGroundFrame, radar_ground_summary
from .sparse_geometry import GRID, sorted_unique


@dataclass
class ValidationFrame:
    keys: np.ndarray
    probability: np.ndarray
    occupied: np.ndarray
    gate_target: torch.Tensor
    clean: torch.Tensor
    observed: torch.Tensor
    full_occupied: np.ndarray
    radar_ground: RadarGroundFrame | None


class ExactValidationThresholdSweep:
    """Accumulate exact counts with fixed memory over a 0.001 threshold grid."""

    def __init__(self) -> None:
        self.cutoffs = (np.arange(1001) / 1000).astype(np.float32)
        self.hist = np.zeros((3, len(self.cutoffs)), dtype=np.int64)
        self.frames = self.gate_targets = self.clean_cells = 0
        self.faulty_cells = self.faulty_tp = 0

    def add(self, probability, gate_hits, full_hits, clean, faulty):
        index = np.searchsorted(self.cutoffs, probability.numpy(), side="right") - 1
        self.hist[0] += np.bincount(index, minlength=len(self.cutoffs))
        self.hist[1] += np.bincount(index[gate_hits.numpy()], minlength=len(self.cutoffs))
        self.hist[2] += np.bincount(index[full_hits.numpy()], minlength=len(self.cutoffs))
        self.frames += 1
        self.gate_targets += int(gate_hits.sum())
        self.clean_cells += len(clean)
        self.faulty_cells += len(faulty)
        self.faulty_tp += int(torch.isin(encode_keys(faulty, GRID.shape_zyx),
                                        encode_keys(clean, GRID.shape_zyx)).sum())

    def metrics(self):
        if not self.frames:
            raise ValueError("No validation frames were scored")
        base_union = self.clean_cells + self.faulty_cells - self.faulty_tp
        base_iou = self.faulty_tp / max(1, base_union)
        curve = []
        counts = self.hist[:, ::-1].cumsum(axis=1)[:, ::-1].T.tolist()
        for i, (predicted, gate_tp, full_tp) in enumerate(counts):
            full_iou = (self.faulty_tp + full_tp) / max(1, base_union + predicted - full_tp)
            curve.append({
                "threshold": i / 1000,
                "in_gate_exact_iou": gate_tp / max(1, self.gate_targets + predicted - gate_tp),
                "full_scene_exact_iou": full_iou,
                "gain_pp": 100 * (full_iou - base_iou),
                "in_gate_precision": gate_tp / max(1, predicted),
                "in_gate_recall": gate_tp / max(1, self.gate_targets),
                "predicted_additions": predicted,
                "in_gate_tp": gate_tp,
                "in_gate_fp": predicted - gate_tp,
                "full_scene_added_tp": full_tp,
                "full_scene_added_fp": predicted - full_tp,
            })
        return {"frames": self.frames, "faulty_exact_iou": base_iou, "step": 0.001,
                "at_0p5": curve[500],
                "best_in_gate": max(curve, key=lambda row: (row["in_gate_exact_iou"], row["threshold"])),
                "best_full_scene": max(curve, key=lambda row: (row["full_scene_exact_iou"], row["threshold"])),
                "curve": curve}


class TunedOccupancyValidation:
    """Cache compact occupancy scores for one validation epoch."""

    def __init__(self) -> None:
        self.frames: list[ValidationFrame] = []
        self.faulty = empty_accumulator()
        self.gate_targets = 0

    def add(self, candidates, probability, occupied, clean_xyz, observed_xyz, *,
            full_occupied=None, radar_ground=None):
        clean, observed, _ = full_frame_voxels(clean_xyz, observed_xyz, candidates[:0])
        add_occupancy_frame(self.faulty, observed, clean)
        self.gate_targets += int(occupied.sum())
        keys = encode_keys(candidates, GRID.shape_zyx).numpy().astype(np.int32)
        truth = occupied.numpy()
        self.frames.append(ValidationFrame(
            keys, probability.numpy(), truth, candidates[occupied], clean, observed,
            truth if full_occupied is None else full_occupied.numpy(), radar_ground))

    def metrics(self, reference_threshold: float, *, in_gate_only: bool = False) -> dict:
        if not self.frames:
            raise ValueError("No validation frames were scored")
        original_tp = self.faulty["exact_tp"]
        original_union = self.faulty["eligible_target"] + self.faulty["predicted"] - original_tp
        scores = np.concatenate([frame.probability for frame in self.frames])
        hits = np.concatenate([frame.occupied for frame in self.frames])
        if in_gate_only:
            gate, = best_iou_breakpoints(scores, hits, ((0, max(1, self.gate_targets)),))
            objectives = {"in_gate": gate}
        elif all(frame.full_occupied is frame.occupied for frame in self.frames):
            full, gate = best_iou_breakpoints(
                scores, hits, ((original_tp, max(1, original_union)), (0, max(1, self.gate_targets))))
        else:
            targets = np.empty((2, len(scores)), dtype=bool)
            np.concatenate([frame.full_occupied for frame in self.frames], out=targets[0])
            targets[1] = hits
            full, gate = best_iou_breakpoints(
                scores, targets, ((original_tp, max(1, original_union)), (0, max(1, self.gate_targets))))
            del targets
        if not in_gate_only:
            objectives = {"full_scene": full, "in_gate": gate}
        del scores, hits

        selected = {name: 1.001 if result["threshold"] is None else result["threshold"]
                    for name, result in objectives.items()}
        summaries = {}
        for threshold in dict.fromkeys((reference_threshold, *selected.values())):
            missing = empty_accumulator()
            completed = empty_accumulator()
            radar_counts = Counter()
            for frame in self.frames:
                keep = frame.probability >= np.float32(threshold)
                keys = frame.keys[keep]
                predicted = decode_keys(torch.from_numpy(keys).long(), GRID.shape_zyx)
                add_occupancy_frame(missing, predicted, frame.gate_target)
                scene = sorted_unique(torch.cat((frame.observed, predicted)), GRID.shape_zyx)
                add_occupancy_frame(completed, scene, frame.clean)
                if frame.radar_ground is not None:
                    frame.radar_ground.accumulate(radar_counts, keep)
            summaries[threshold] = {
                "threshold": threshold, "missing_cell_additions": summarize(missing),
                "full_scene": completion_summary(self.faulty, completed),
            }
            if radar_counts:
                summaries[threshold]["radar_ground"] = radar_ground_summary(radar_counts)

        tuned = {name: summaries[threshold] for name, threshold in selected.items()}
        for name, threshold_result in objectives.items():
            report = tuned[name]
            missing = report["missing_cell_additions"]
            hits = (report["full_scene"]["completed"]["exact_tp"] - original_tp
                    if name == "full_scene" else missing["exact_tp"])
            if (hits != threshold_result["exact_tp"] or
                    missing["predicted"] - hits != threshold_result["false_positive"] or
                    report["full_scene"]["added_cells"] != missing["predicted"]):
                raise RuntimeError("Threshold sweep and full reconstruction counts disagree")
        return {**summaries[reference_threshold], "tuned": tuned}
