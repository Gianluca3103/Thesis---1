import unittest
from unittest.mock import patch

import torch

from models.lidar_minkowski_ae import FineVoxelAutoencoder
from models.radar_lidar_crossmodal_v1.radar_self_autoencoder import SLOTS, target_slots
from models.radar_lidar_stage1.sparse import SparseSites
from models.radar_lidar_stage2.benchmark_backbones import CommonFusion
from models.radar_lidar_stage2.benchmark_conditioning import _shared_radar_sites
from models.radar_lidar_stage2.fine_grid_latent import FINE_CHANNELS, FINE_GRID, FineVoxelLatent
from models.radar_lidar_stage2.minkowski_completion import decode_codes, radar_parent_sites, voxelize_bxyz
from models.radar_lidar_stage2.point_offsets import RadarPointOffsetHead, offset_point_xyz
from scripts.train_stage2_minkowski_completion import _clean_centroid_offsets, _losses


class FineGridTest(unittest.TestCase):
    def test_radar_offsets_target_clean_centroids_and_stay_inside_voxels(self):
        cells = torch.tensor([[0, 3, 2, 1], [1, 3, 2, 1]], dtype=torch.int32)
        centers = FINE_GRID.centers_xyz(cells[:, [0, 3, 2, 1]])
        shifts = torch.tensor([[0.02, -0.02, 0.06], [0.06, 0.02, -0.02], [-0.04, 0.01, 0.0]])
        points = centers[[0, 0, 1]] + shifts
        rows = [{"full_clean_xyz": points[:2]}, {"full_clean_xyz": points[2:]}]
        target, _ = _clean_centroid_offsets(rows, cells, cells.device)
        torch.testing.assert_close(offset_point_xyz(cells, target), torch.stack(
            (points[:2].mean(0), points[2])))
        head = RadarPointOffsetHead(FINE_CHANNELS)
        codes = torch.zeros((2, FINE_CHANNELS))
        torch.testing.assert_close(offset_point_xyz(cells, head(codes)), centers)
        with torch.no_grad():
            head.layers[-1].bias.copy_(torch.tensor([100., -100., 100.]))
        xyz = offset_point_xyz(cells, head(codes))
        torch.testing.assert_close(voxelize_bxyz(xyz, cells[:, 0]), cells)

    def test_native_gate_and_fusion_keep_adjacent_even_and_odd_voxels(self):
        fine, sites = radar_parent_sites(
            [torch.tensor([[1, 0, 0], [1, 0, 1]]), torch.tensor([[1, 0, 1]])],
            torch.device("cpu"), stride=1)
        self.assertEqual(sites.tolist(), [[0, 0, 0, 1], [0, 1, 0, 1], [1, 1, 0, 1]])
        torch.testing.assert_close(sites, fine)
        fusion = CommonFusion(radar_channels=FINE_CHANNELS, output_channels=64,
                              latent_channels=FINE_CHANNELS, latent_stride=1)
        codes = torch.randn((len(sites), FINE_CHANNELS), requires_grad=True)
        result = fusion(sites, codes, codes, codes, torch.ones(len(sites)),
                        torch.tensor([20, 50]))
        self.assertEqual(result.shape, (3, 64))
        result.square().mean().backward()
        self.assertTrue(bool(codes.grad.abs().sum() > 0))

    def test_lidar_trains_on_empty_neighbors_and_decodes_exact_query_voxels(self):
        with patch("models.lidar_minkowski_ae.FineVoxelEncoder", return_value=torch.nn.Identity()):
            model = FineVoxelAutoencoder()
        source = torch.tensor([[0, 1, 0, 1]], dtype=torch.int32)
        code = torch.randn((1, FINE_CHANNELS), requires_grad=True)
        prediction = model.decode(FineVoxelLatent(source, code), fine_targets=source)
        self.assertEqual(len(prediction.coordinates), 8)
        self.assertEqual(prediction.reachable_targets, 1)
        empty = (prediction.coordinates != source).any(dim=1)
        torch.testing.assert_close(prediction.logits[empty],
                                   model.decoder(torch.zeros((7, FINE_CHANNELS)))[:, 0])
        prediction.loss.backward()
        self.assertTrue(bool(code.grad.abs().sum() > 0))
        direct = decode_codes(model, source, code)
        torch.testing.assert_close(direct.coordinates, source)
        torch.testing.assert_close(direct.logits, prediction.logits[~empty])

    def test_radar_targets_and_spconv_coordinates_share_the_native_origin(self):
        coords = torch.tensor([[0, 1, 2, 3]])
        radar = torch.zeros((1, 1, 7))
        radar[..., :3] = FINE_GRID.centers_xyz(coords)
        sites = SparseSites(coords, torch.zeros((1, FINE_CHANNELS)), FINE_GRID.shape_zyx)
        target = target_slots(sites, radar, torch.ones((1, 1), dtype=torch.bool),
                              SLOTS, grid=FINE_GRID)
        self.assertEqual(target["represented_points"], 1)
        torch.testing.assert_close(target["continuous"][0, 0, :3], torch.zeros(3))
        conditioned, features = _shared_radar_sites(sites, 1, FINE_GRID)
        self.assertEqual(conditioned.tolist(), [[1, 3, 2, 1]])
        torch.testing.assert_close(features, sites.features)

    def test_stage2_bce_backpropagates_through_a_fine_grid_rollout(self):
        class OccupancyEncoder(torch.nn.Module):
            def forward(self, coordinates, features):
                return FineVoxelLatent(coordinates, features.expand(-1, FINE_CHANNELS))

        class Denoiser(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.predict = torch.nn.Linear(FINE_CHANNELS, FINE_CHANNELS)
                self.point_offset_head = RadarPointOffsetHead(FINE_CHANNELS)

            def forward(self, sites, noisy, faulty, radar, present, timestep):
                return self.predict(noisy)

        with patch("models.lidar_minkowski_ae.FineVoxelEncoder", return_value=OccupancyEncoder()):
            autoencoder = FineVoxelAutoencoder().requires_grad_(False)
        denoiser = Denoiser()
        coords = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 1]])
        clean_xyz = FINE_GRID.centers_xyz(coords)
        clean_xyz[1, 2] += 0.05
        row = {"frame_id": "00001", "fine_zyx": coords[:, 1:],
               "full_clean_xyz": clean_xyz,
               "faulty_xyz": FINE_GRID.centers_xyz(coords[:1])}

        def conditioning(rows, sites, faulty):
            torch.testing.assert_close(sites, coords[:, [0, 3, 2, 1]].int())
            zeros = torch.zeros((len(sites), FINE_CHANNELS))
            return zeros, zeros, torch.tensor([True, False])

        _, bce, detail = _losses(
            [row], autoencoder, denoiser, torch.linspace(0.999, 0.001, 1000),
            torch.device("cpu"), latent_scale=4, rollout_steps=2, gradient_steps=2,
            seed=3103, generated_bce=True, deterministic_noise=True,
            conditioner=conditioning, prediction_type="x0", point_offset_weight=0.2)
        self.assertTrue(bool(torch.isfinite(bce)))
        offset = detail["point_offset_loss"]
        self.assertAlmostEqual(float(offset.detach()), 0.1, places=5)
        (bce + 0.2 * offset).backward()
        self.assertTrue(bool(denoiser.predict.weight.grad.abs().sum() > 0))
        self.assertTrue(bool(denoiser.point_offset_head.layers[-1].weight.grad.abs().sum() > 0))
