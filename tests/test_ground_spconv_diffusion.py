import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from models.radar_lidar_stage2.ground_range_diffusion import (
    alpha_schedule, build_ground_model, diffusion_losses, reconstruct,
)
from models.radar_lidar_stage2.ground_range_geometry import RangeView
from models.radar_lidar_stage2.ground_spconv_diffusion import ground_voxel_inputs


class FixtureUNet(nn.Module):
    def __init__(self, fusion, *, output_channels, latent_stride, levels):
        super().__init__()
        assert latent_stride == 1
        assert levels == 3
        self.fusion = fusion
        self.output = nn.Linear(64, output_channels)

    def forward_sites(self, sites, features, batch_size):
        return self.output(features)


class GroundSpConvTest(unittest.TestCase):
    def setUp(self):
        self.view = RangeView(rows=2, columns=3)
        self.condition = torch.zeros((2, 5, 2, 3))
        self.candidates = torch.zeros((2, 1, 2, 3), dtype=torch.bool)
        self.candidates[0, 0, 0, :2] = True
        self.candidates[1, 0, 0, 0] = True
        self.condition[0, 3, 0, :2] = torch.tensor([1.01, 1.05]) / self.view.range_scale
        self.condition[1, 3, 0, 0] = 1.05 / self.view.range_scale
        directions = np.zeros((2, 3, 3), dtype=np.float32)
        directions[..., 0] = 1.0
        rows = [{"faulty": np.array([[1.03, 0, 0], [1.32, 0, 0]], dtype=np.float32)},
                {"faulty": np.empty((0, 3), dtype=np.float32)}]
        self.spatial = ground_voxel_inputs(rows, self.condition, self.candidates,
                                           self.view, directions)

    def test_multiple_rays_share_a_voxel_and_batch_ids_stay_separate(self):
        self.assertEqual(self.spatial.sites.tolist(), [[0, 5, 80, 8], [0, 6, 80, 8], [1, 5, 80, 8]])
        self.assertEqual(self.spatial.ray_sites.tolist(), [0, 0, 2])
        self.assertEqual(self.spatial.site_features[:, -2:].tolist(), [[1, 1], [1, 0], [0, 1]])
        self.assertEqual(self.spatial.pixels.tolist(), [0, 1, 6])

    def test_losses_and_target_free_sampling_use_the_same_voxel_setup(self):
        with patch("models.radar_lidar_stage2.ground_spconv_diffusion.SpConvGridUNet", FixtureUNet):
            model = build_ground_model("spconv", 64, spconv_levels=3)
        schedule = alpha_schedule(torch.device("cpu"))
        zeros = torch.zeros_like(self.candidates, dtype=torch.float32)
        offsets = torch.zeros((2, 3, 2, 3))
        terms = diffusion_losses(model, self.condition, self.candidates, zeros,
                                 self.candidates, offsets, schedule, mse_weight=0.5, bce_weight=1.5,
                                 offset_weight=1, spatial=self.spatial)
        self.assertTrue(bool(torch.isfinite(terms["loss"])))
        torch.testing.assert_close(
            terms["loss"], 0.5 * terms["mse"] + 1.5 * terms["bce"] + terms["offset"])
        terms["loss"].backward()
        self.assertGreater(float(model.backbone.output.weight.grad.abs().sum()), 0)
        self.assertGreater(float(model.geometry[-1].weight.grad.abs().sum()), 0)
        prediction, score, position = reconstruct(
            model, self.condition, self.candidates, schedule, steps=4,
            initial_noise=torch.randn_like(zeros), spatial=self.spatial)
        self.assertEqual(prediction.shape, self.candidates.shape)
        self.assertEqual(score.shape, self.candidates.shape)
        self.assertEqual(position.shape, offsets.shape)
        self.assertTrue(bool((prediction[~self.candidates] == 0).all()))
        self.assertTrue(bool((position.abs() <= 0.25).all()))
