"""Radar-only metrics using the cached clean ground labels after inference."""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .radar_ground_targets import REGIONS


@dataclass
class RadarGroundFrame:
    non_ground: np.ndarray
    ground_only: np.ndarray
    regions: np.ndarray | None
    missing_non_ground: int
    missing_ground_only: int

    def accumulate(self, total: Counter, keep: np.ndarray):
        hits = keep & self.non_ground
        ground_hits = keep & self.ground_only
        total["frames"] += 1
        total["predicted"] += int(keep.sum())
        total["non_ground_in_gate"] += int(self.non_ground.sum())
        total["non_ground_in_fault"] += self.missing_non_ground
        total["non_ground_tp"] += int(hits.sum())
        total["ground_only_candidates"] += int(self.ground_only.sum())
        total["ground_only_in_fault"] += self.missing_ground_only
        total["ground_false_positives"] += int(ground_hits.sum())
        if self.regions is not None:
            total["annotated_frames"] += 1
            for label, bit in REGIONS.items():
                inside = (self.regions & bit) != 0
                total[label + "_intersection"] += int((inside & hits).sum())
                total[label + "_union"] += int((inside & (keep | self.non_ground)).sum())


def fraction(num, den):
    return num / den if den else 0.0


def radar_ground_summary(counts):
    predicted, target, tp = (counts[k] for k in ("predicted", "non_ground_in_gate", "non_ground_tp"))
    ground = counts["ground_false_positives"]
    return {
        "frames": counts["frames"],
        "annotated_frames": counts["annotated_frames"],
        "predicted_occupied_voxels": predicted,
        "non_ground_tp": tp,
        "non_ground_target_voxels_in_gate": target,
        "non_ground_target_voxels_in_fault": counts["non_ground_in_fault"],
        "non_ground_candidate_coverage": fraction(target, counts["non_ground_in_fault"]),
        "non_ground_iou": fraction(tp, predicted + target - tp),
        "non_ground_precision": fraction(tp, predicted),
        "non_ground_recall": fraction(tp, target),
        "non_ground_recall_in_fault": fraction(tp, counts["non_ground_in_fault"]),
        "non_ground_f1": fraction(2 * tp, predicted + target),
        "ground_only_false_positives": ground,
        "ground_only_candidate_voxels": counts["ground_only_candidates"],
        "ground_only_target_voxels_in_fault": counts["ground_only_in_fault"],
        "ground_leakage_rate": fraction(ground, predicted),
        "ground_only_false_positive_rate": fraction(ground, counts["ground_only_candidates"]),
        "region_ious": {
            label: (fraction(counts[label + "_intersection"], counts[label + "_union"])
                    if counts[label + "_union"] else None)
            for label in REGIONS
        },
    }
