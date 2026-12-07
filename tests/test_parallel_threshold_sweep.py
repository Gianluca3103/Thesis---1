import math

import numpy as np
import torch

from models.radar_lidar_stage2.ground_range_geometry import added_points, scored_added_points
from models.radar_lidar_stage2.parallel_threshold_sweep import BranchSweep


def test_sweep_selects_highest_recall_above_both_precision_floors():
    target = torch.tensor([[0, 0, 80, 10], [0, 0, 80, 12], [0, 0, 80, 20]])
    candidate = torch.tensor([[0, 0, 80, 10], [0, 0, 80, 13],
                              [0, 0, 80, 20], [0, 0, 80, 80]])
    sweep = BranchSweep(0.5, {"precision": 0.5, "precision_0p2m": 1.0})
    # Include two frames to exercise aggregation, not a per-frame average.
    sweep.add(candidate, np.array([0.90, 0.80, 0.47, 0.42], dtype=np.float32), target)
    sweep.add(candidate, np.array([0.90, 0.80, 0.47, 0.42], dtype=np.float32), target)
    report = sweep.select("ground")
    baseline, selected = report["baseline_replay"], report["selected"]
    assert baseline["precision"] == 0.5 and baseline["precision_0p2m"] == 1.0
    assert baseline["recall"] == 1 / 3
    assert selected["threshold"] == 0.43 and selected["recall"] == 2 / 3
    assert selected["recall_0p2m"] == 1.0
    assert any(row["threshold"] == 0.42 and row["precision_0p2m"] == 0.75
               for row in report["tolerant_checked"])


def test_scored_ground_candidates_match_direct_projection_at_each_threshold():
    ranges = np.array([10.05, 10.1, 11.1], dtype=np.float32)
    directions = np.array([[1, 0.007, -0.01]] * 3, dtype=np.float32)
    offsets = np.zeros((3, 3), dtype=np.float32)
    scores = np.array([0.39, 0.68, 0.51], dtype=np.float32)
    faulty = np.empty((0, 3), dtype=np.float32)
    region = {"kind": "azimuth_sector", "start_rad": math.tau - 0.15, "end_rad": 0.15}
    xyz, confidence = scored_added_points(ranges, offsets, scores, scores >= 0.01,
                                          directions, faulty, region)
    assert len(xyz) == 2
    for threshold in (0.01, 0.39, 0.51, 0.68, 0.69):
        direct = added_points(ranges, offsets, scores, scores >= threshold,
                              directions, faulty, region)
        np.testing.assert_array_equal(xyz[confidence >= threshold], direct)
