import unittest

import numpy as np
import torch

from models.tulip_refinement.geometry import (
    COLLISION, ELIGIBLE, LIDAR, MEASURED, NO_INTERVAL, RADAR, REFINED, NativeGrid,
    assert_invariants, project_scene, ray_interval, refine_xyz, supervision, voxel_keys,
)
from models.tulip_refinement.metrics import frame_scores, summarize
from models.tulip_refinement.model import Refiner, bounded_ranges, masked_l1


def grid():
    return NativeGrid.from_mapping(
        {"beam_elevations_rad": [-0.05, 0.05], "azimuth_bins": 64,
         "azimuth_span_rad": 2 * np.pi, "azimuth_offset_rad": 0.01 - np.pi / 64,
         "min_range_m": 0.2, "max_range_m": 50})


class RefinementTests(unittest.TestCase):
    def setUp(self):
        self.grid = grid()

    def test_collisions_keep_all_points_and_provenance(self):
        rays = self.grid.directions
        xyz = np.stack((rays[0, 0] * 4.07, rays[0, 0] * 5.15, rays[1, 0] * 6.05)).astype(np.float32)
        provenance = np.array([MEASURED, LIDAR, RADAR], np.uint8)
        projection = project_scene(xyz, provenance, self.grid)
        self.assertEqual(projection.status[1], COLLISION)
        self.assertEqual(projection.status[2], ELIGIBLE)
        self.assertEqual(projection.channels[4:7, 0, 0].tolist(), [1.0, 1.0, 0.0])
        predicted = projection.base.copy()
        predicted[1, 0] = 6.11
        refined, state = refine_xyz(xyz, provenance, projection, predicted, self.grid)
        np.testing.assert_array_equal(refined[:2], xyz[:2])
        np.testing.assert_array_equal(voxel_keys(xyz), voxel_keys(refined))
        self.assertEqual(state[2], REFINED)
        self.assertEqual(state[1], COLLISION)

    def test_parallel_ray_and_hard_rejection(self):
        _, _, valid = ray_interval(np.zeros(3), np.array([[1., 0., 0.]]),
                                   voxel_keys(np.array([[4.05, 1.05, 0.05]])), 0.2, 50)
        self.assertFalse(valid.item())
        vec = self.grid.directions[1, 0] * 6.05
        xyz = np.stack((vec, vec + [0.0, 0.22, 0.0])).astype(np.float32)
        projection = project_scene(xyz, np.array([MEASURED, RADAR], np.uint8), self.grid)
        # A nearby angular return projects to the measured pixel and stays unchanged.
        self.assertIn(projection.status[1], (COLLISION, NO_INTERVAL))
        xyz[0, 1] = -0.0
        refined = xyz.copy()
        refined[0, 1] = +0.0
        with self.assertRaisesRegex(AssertionError, "measured"):
            assert_invariants(xyz, refined, np.array([MEASURED, RADAR], np.uint8))

    def test_labels_and_metrics_pair_by_pixel(self):
        ray = self.grid.directions
        xyz = np.stack((ray[1, 0] * 6.05, ray[0, 0] * 4.07)).astype(np.float32)
        clean = np.stack((ray[0, 0] * 4.12, ray[1, 0] * 6.15)).astype(np.float32)
        provenance = np.array([LIDAR, RADAR], np.uint8)
        projection = project_scene(xyz, provenance, self.grid)
        target, mask = supervision(xyz, projection, clean, self.grid)
        self.assertEqual(mask.sum(), 2)
        refined, state = refine_xyz(xyz, provenance, projection, target, self.grid)
        report = summarize(frame_scores(xyz, refined, provenance, state, clean, self.grid))
        self.assertAlmostEqual(report["original"]["range_mae_m"], 0.075, places=5)
        self.assertLess(report["refined"]["range_mae_m"], 1e-5)
        self.assertEqual(report["original_refined_occupancy_iou"], 1.0)
        self.assertEqual(report["reconstructed_refined_pct"], 100)
        invalid_clean = clean.copy()
        invalid_clean[1] = ray[1, 0] * 6.4
        _, clean_mask = supervision(xyz, projection, invalid_clean, self.grid)
        self.assertEqual(clean_mask.sum(), 1)

    def test_swin_shape_and_masked_gradient(self):
        torch.manual_seed(2)
        model = Refiner((5, 65), width=6, depths=(2, 2))
        output = model(torch.zeros((1, 9, 5, 65)))
        self.assertEqual(tuple(output.shape), (1, 5, 65))
        d = torch.zeros_like(output, requires_grad=True)
        base = torch.ones_like(d)
        pred = bounded_ranges(d, base, base * 0.5, base * 2)
        mask = torch.zeros_like(d, dtype=torch.bool)
        mask[0, 0, 0] = True
        loss, count = masked_l1(pred, base * 1.25, mask)
        loss.backward()
        self.assertEqual(count.item(), 1)
        self.assertEqual(torch.count_nonzero(d.grad).item(), 1)
        self.assertTrue(torch.isfinite(output).all())


if __name__ == "__main__":
    unittest.main()
