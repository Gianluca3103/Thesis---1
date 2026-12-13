import unittest
from unittest.mock import patch

import numpy as np
import torch

from models.radar_lidar_stage2 import ground_plane_direct as direct
from scripts.train_ground_plane import Validation


class PlaneTest(unittest.TestCase):
    def setUp(self):
        self.region = dict(kind="azimuth_sector", start_rad=6., end_rad=.35)
        self.plane = np.array([.01, 0., -1.6])
        self.faulty = np.array([[8.07, .12, -1.52], [9., -2., 0.]], np.float32)

    def inputs(self):
        with patch.object(direct, "plane_support", return_value=(self.plane, None)):
            return direct.plane_inputs(self.faulty, self.region, 3103)

    def test_band_masks_observed_and_clips_grid(self):
        data = self.inputs()
        keys = direct.keys(data["sites"])
        self.assertEqual(len(keys), len(np.unique(keys)))
        self.assertEqual(data["features"].shape, (len(keys), 13))
        band = data["cells"]
        self.assertTrue(direct.fault_sector(direct.centres(band), self.region, voxel_margin=True).all())
        levels = band[(band[:, 0] == 50) & (band[:, 1] == 80), 2]
        self.assertEqual(levels.tolist(), [1, 2, 3])
        self.assertFalse(np.isin(direct.keys(band), data["observed"]).any())
        self.assertFalse(len(direct.plane_band(None, self.region, data["observed"])))
        low = direct.plane_band(np.array([0, 0, -2.01]), self.region, data["observed"])
        self.assertTrue(len(low) and (low[:, 2] == 0).all())

    def test_ground_and_scene_use_separate_references(self):
        data = self.inputs()
        features = data["features"].copy()
        clean = np.vstack((self.faulty, [10.04, .09, -1.46], [10.05, .09, -1.45],
                           [12.13, .07, -1.16]))
        with patch.object(direct, "plane_support", return_value=(self.plane, None)):
            labels = direct.supervise(data, clean, self.region, 1)
        self.assertEqual(labels["positive"].sum(), 1)
        self.assertEqual(labels["full_hits"].sum(), 2)
        self.assertEqual(labels["baseline"], (2, 4))
        np.testing.assert_array_equal(features, data["features"])
        pos = labels["positive"]
        offsets = labels["targets"]
        self.assertAlmostEqual(float(offsets[pos, 2][0]), .0396, places=5)
        decoded = direct.reconstruct(data["cells"][pos], self.plane, offsets[pos])
        np.testing.assert_allclose(decoded, clean[2:3], atol=1e-6)
        clipped = direct.reconstruct(data["cells"], self.plane, np.ones_like(offsets)*10)
        np.testing.assert_array_equal(direct.voxel_keys(clipped), data["cells"])
        scores = np.where(pos, .8, np.where(labels["full_hits"], .6, .1))
        val = Validation()
        val.add({**data, **labels}, scores, offsets)
        metrics = val.finish()
        self.assertAlmostEqual(metrics["ground"]["threshold"], .8)
        self.assertAlmostEqual(metrics["full_scene"]["threshold"], .6)
        self.assertAlmostEqual(metrics["full_gain"], .5)
        self.assertAlmostEqual(metrics["predicted_mae_m"], 0.)

    def test_missing_plane_keeps_denominator(self):
        data = direct.plane_inputs(self.faulty, self.region, 0)
        clean = np.array([[10., .11, -1.52]])
        with patch.object(direct, "plane_support", return_value=(self.plane, None)):
            labels = direct.supervise(data, clean, self.region, 1)
        self.assertEqual(len(labels["reference"]), 1)
        self.assertFalse(labels["positive"].any())
        val = Validation()
        val.add({**data, **labels}, np.empty(0), np.empty((0, 3)))
        self.assertEqual(val.finish()["reference"], 1)
        self.assertIsNone(val.finish()["full_scene"]["threshold"])

    def test_loss_only_regresses_positives(self):
        logits = torch.zeros(2, requires_grad=True)
        geometry = torch.ones(2, 3, requires_grad=True)
        total, bce, offset = direct.objective(logits, geometry, torch.tensor([True, False]),
                                              torch.zeros_like(geometry))
        torch.testing.assert_close(total, 1.5*bce + .5*offset)
        total.backward()
        self.assertTrue(geometry.grad[0].abs().sum() > 0)
        self.assertEqual(geometry.grad[1].abs().sum(), 0)
        self.assertTrue((logits.grad.abs() > 0).all())


if __name__ == "__main__":
    unittest.main()
