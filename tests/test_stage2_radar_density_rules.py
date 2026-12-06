"""Geometry-only checks for the seven proposed radar rules and baseline."""

import base64
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import torch

from models.radar_lidar_crossmodal_v1.radar_pruner import radar_support_mask
from models.radar_lidar_crossmodal_v1.radar_voxel_gate import filter_radar_valid
from scripts.compare_stage2_radar_density_rules import (
    COUNTS, RULES, evaluate, nearest_distances, positions_inside,
    rule_mask, write_viewer)


def _radar(xyz):
    points = torch.zeros((len(xyz), 7), dtype=torch.float32)
    if len(xyz):
        points[:, :3] = torch.tensor(xyz, dtype=torch.float32)
    return points


def _payload(path):
    markup = path.read_text(encoding="utf-8")
    return json.loads(markup.split('id="data" type="application/json">')[1]
                      .split("</script>")[0])


class RadarDensityRulesTest(unittest.TestCase):
    def test_rules_query_distinct_voxel_ranks_and_match_existing_gate(self):
        self.assertEqual(RULES, ((12, 1.6), (12, 2.0), (8, 1.6), (6, 1.6),
                                 (14, 2.0), (16, 2.0), (16, 2.2), (18, 2.2)))
        self.assertEqual(COUNTS, (6, 8, 12, 14, 16, 18))
        radar = _radar([(10.05 + 0.2 * x, -0.55 + 0.2 * y, 0.05)
                        for x in range(6) for y in range(4)])
        candidates = np.array([0, 1000, 200000, 300000], dtype=np.int64)
        distances = nearest_distances(radar, candidates, workers=1)
        baseline = radar_support_mask(radar, 1.6, 12).ravel()[candidates]
        np.testing.assert_array_equal(rule_mask(distances, 12, 1.6), baseline)
        self.assertTrue(np.all(~rule_mask(distances, 18, 2.2) |
                               rule_mask(distances, 16, 2.2)))
        self.assertTrue(np.all(~rule_mask(distances, 16, 2.0) |
                               rule_mask(distances, 16, 2.2)))

    def test_radar_input_filter_accepts_new_rules_without_changing_default(self):
        radar = _radar([(10.05 + 0.2 * x, 0.05 + 0.2 * y, 0.05)
                        for x in range(3) for y in range(2)])
        valid = torch.ones((1, len(radar)), dtype=torch.bool)
        self.assertTrue(torch.equal(filter_radar_valid(radar[None], valid),
                                    filter_radar_valid(radar[None], valid,
                                                       radius_m=1.6,
                                                       min_radar_voxels=12)))
        self.assertFalse(bool(filter_radar_valid(radar[None], valid).any()))
        self.assertTrue(bool(filter_radar_valid(
            radar[None], valid, radius_m=1.6, min_radar_voxels=6).all()))

    def test_viewer_contains_every_fault_cell_and_observed_exclusion(self):
        candidates = np.array([0, 1, 2], dtype=np.int64)
        distances = np.full((3, len(COUNTS)), np.inf)
        distances[:2, 0] = 1.0
        distances[2, 0] = 1.5
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "frame.html"
            write_viewer(path, frame_id="00001", fault="partial_loss_30",
                         candidate_index=candidates, distances=distances,
                         observed_index=np.array([0]), missing_index=np.array([1]),
                         faulty=torch.tensor([[0, 0, 0]]),
                         missing=torch.tensor([[0, 0, 1]]),
                         radar=_radar([(10, 0, 0)]))
            data = _payload(path)
        self.assertEqual(data["candidate_count"], 3)
        self.assertEqual(len(data["rules"]), len(RULES))
        self.assertTrue(data["exclude_observed_default"])
        self.assertEqual(data["rules"][3]["raw_cells"], 3)
        self.assertEqual(data["rules"][3]["candidates"], 2)
        packed = np.frombuffer(base64.b64decode(data["packed_candidates"]),
                               dtype=[("index", "<u4"), ("membership", "<u4")])
        self.assertEqual(packed["index"].tolist(), [0, 1, 2])
        self.assertTrue(bool(packed["membership"][0] & data["observed_bit"]))
        self.assertFalse(bool(packed["membership"][1] & data["observed_bit"]))
        self.assertEqual(positions_inside(candidates, np.array([1, 4])).tolist(), [1])

    def test_one_frame_comparison_uses_fault_sector_and_cached_baseline(self):
        radar = _radar([(10.05 + 0.2 * x, 0.05 + 0.2 * y, 0.05)
                        for x in range(6) for y in range(4)])
        clean = torch.tensor([[10.1, 0.5, 0.05, 1.0],
                              [10.5, 0.5, 0.05, 1.0]])
        faulty = clean[1:, :3]

        class Dataset:
            frames = [SimpleNamespace(frame_id="00001")]

            def __getitem__(self, index):
                return {"frame_id": "00001", "radar": radar,
                        "clean_lidar": clean}

        class Regions:
            def get(self, frame_id):
                return {"kind": "azimuth_sector", "start_rad": 0.0,
                        "end_rad": 0.5}

        class Support:
            def load(self, frame_id):
                return radar_support_mask(radar, 1.6, 12)

        with tempfile.TemporaryDirectory() as root, patch(
                "scripts.compare_stage2_radar_density_rules.load_faulty",
                return_value=faulty):
            results, viewers = evaluate(
                Dataset(), [0], Path(root), Regions(),
                {"00001": "partial_loss_30"}, Support(),
                viewer_root=Path(root) / "viewer", per_fault=1,
                seed=1, query_workers=1)
            self.assertEqual(len(viewers), 1)
            self.assertTrue((Path(root) / "viewer" / "index.html").is_file())
        baseline = results["all"]["12@1.6m"]
        self.assertEqual(baseline["frames"], 1)
        self.assertEqual(baseline["missing_clean_cells"], 1)
        self.assertGreater(baseline["active_cells"], 0)
        self.assertLessEqual(baseline["eligible_missing_cells"], 1)
