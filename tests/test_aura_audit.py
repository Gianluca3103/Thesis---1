import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from HDD_Model.audit_cache import check_view, frame_seed, replay_fault
from HDD_Model.audit_scores import Breakdown, PairedSites
from HDD_Model.audit_probes import latent_stats
from HDD_Model.ssd_cache import voxel_cells


class AuditTests(unittest.TestCase):
    def setUp(self):
        points = np.array([[2., y, 0.] for y in range(10)], dtype=np.float32)
        kept = replay_fault(points, .3, frame_seed(3103, "train", "16"))
        self.row = dict(frame_id="16", fault_kind="partial_loss_30", full_clean_xyz=torch.tensor(points),
                        faulty_xyz=torch.tensor(kept), non_ground_xyz=torch.tensor(points),
                        filtered_radar=torch.tensor([[2., 4., 0., 1., 0., 0., -19.]]),
                        fine_zyx=torch.tensor(voxel_cells(torch.tensor(points))[:, ::-1].copy()))

    def test_injector_and_overlap(self):
        r = check_view(self.row, "train", 3103)
        self.assertEqual((r["observed_in_gate"], r["missing_in_gate"], r["side"]), (7, 3, "front"))
        self.row["faulty_xyz"][0, 0] += .01
        with self.assertRaisesRegex(ValueError, "altered"):
            check_view(self.row, "train", 3103)

    def test_invalid_sweeps_and_gate(self):
        self.row["filtered_radar"][0, 6] = 1.
        with self.assertRaisesRegex(ValueError, "sweep"):
            check_view(self.row, "train", 3103)
        self.row["filtered_radar"][0, 6] = 0.
        self.row["fine_zyx"][1] = self.row["fine_zyx"][0]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            check_view(self.row, "train", 3103)

    def test_same_size_but_wrong_coordinate_pairing_rejected(self):
        paired = PairedSites()
        for g, y in (([3, 1], [1, 0]), ([1, 3], [0, 1])):
            paired.h("16", "abc", np.array([1, 3]), np.array([True, False]), np.ones(2, bool))
            with self.assertRaisesRegex(ValueError, "Unpaired"):
                paired.f("16", "abc", np.array(g), np.array(y, bool), np.ones(2, bool))

    def test_split_counts_and_test_has_no_sweep(self):
        self.row["faulty_xyz"] = self.row["full_clean_xyz"][:7]
        self.row["non_ground_xyz"] = self.row["full_clean_xyz"][:9]
        self.row["fine_zyx"] = torch.cat((self.row["fine_zyx"], torch.tensor([[2,2,2]])))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            data = Breakdown("test", .6, {"16":"abc"}, out)
            data.collect([self.row], torch.zeros(4, dtype=torch.long), torch.tensor([.6,.52,.7,.1]),
                         torch.tensor([True, True, False, False]))
            ref = dict(exact_tp=2, predicted=3, eligible_target=2, frames=1)
            with patch("HDD_Model.occupancy_diagnostics.threshold_curve", side_effect=AssertionError):
                stats = data.finish(dict(missing_cell_additions=ref))
            self.assertAlmostEqual(stats["fixed"]["iou"], 2/3)
            self.assertAlmostEqual(stats["pooled"]["iou"], 1/3)
            self.assertEqual(stats["pooled"]["ground_fp"], 1)
            self.assertEqual(stats["pooled"]["missed_outside_gate"], 0)

    def test_rank_and_missing_features(self):
        self.assertEqual(latent_stats(torch.zeros(5, 16))["active"], 0)
        features = torch.arange(5.)[:, None] * torch.ones(1, 16)
        self.assertAlmostEqual(latent_stats(features)["effective_rank"], 1)
