import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from models.lidar_minkowski_ae import FineVoxelAutoencoder
from models.lidar_minkowski_ae_data import voxelize_lidar_xyz
from models.radar_lidar_crossmodal_v1.radar_self_autoencoder import SLOTS, target_slots
from models.radar_lidar_stage1.sparse import SparseSites
from models.radar_lidar_stage2.benchmark_backbones import CommonFusion
from models.radar_lidar_stage2.benchmark_conditioning import _shared_radar_sites
from models.radar_lidar_stage2.fine_grid_latent import FINE_CHANNELS, FINE_GRID, FineVoxelLatent
from models.radar_lidar_stage2.minkowski_completion import decode_codes, radar_parent_sites, voxelize_bxyz
from models.radar_lidar_stage2.point_offsets import RadarPointOffsetHead, offset_point_xyz
from models.radar_lidar_stage2.sparse_batch import voxelize_means_batched
from models.radar_lidar_stage2.sparse_geometry import GRID, voxelize_means
from scripts.train_stage2_minkowski_completion import _clean_centroid_offsets, _epoch, _evaluate, _losses


class FineGridTest(unittest.TestCase):
    def test_rounding_at_upper_boundary_keeps_only_in_bounds_points(self):
        upper = torch.tensor(GRID.maximum_xyz)
        edge = torch.nextafter(upper, torch.zeros_like(upper))
        points = torch.stack((edge, upper))
        batch = torch.tensor([0, 0])
        self.assertEqual(voxelize_bxyz(points, batch).tolist(), [[0, 159, 159, 15]])
        self.assertEqual(voxelize_lidar_xyz(points.numpy()).tolist(), [[159, 159, 15]])
        for coords, means in (voxelize_means(points), voxelize_means_batched(points, batch)):
            self.assertEqual(coords.tolist(), [[0, 15, 159, 159]])
            torch.testing.assert_close(means, edge[None])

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

    def test_occupancy_dropout_precedes_the_frozen_classifier(self):
        with patch("models.lidar_minkowski_ae.FineVoxelEncoder", return_value=torch.nn.Identity()):
            decoder = FineVoxelAutoencoder().eval().requires_grad_(False)
        coords = torch.tensor([[0, 0, 0, 0]])
        codes = torch.randn((1, FINE_CHANNELS), requires_grad=True)
        expected_hidden = decoder.decoder[:-1](codes)
        baseline = decode_codes(decoder, coords, codes)
        with patch("models.lidar_minkowski_ae.F.dropout", side_effect=lambda hidden, **kw: hidden / 2) as drop:
            regularized = decode_codes(decoder, coords, codes, occupancy_dropout=0.1)
            torch.testing.assert_close(drop.call_args.args[0], expected_hidden)
            self.assertEqual(drop.call_args.kwargs, {"p": 0.1, "training": True})
            torch.testing.assert_close(regularized.logits, decoder.decoder[-1](expected_hidden / 2).squeeze(1))
            torch.testing.assert_close(decode_codes(decoder, coords, codes).logits, baseline.logits)
            self.assertEqual(drop.call_count, 1)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(regularized.logits, torch.ones(1))
        loss.backward()
        self.assertGreater(float(codes.grad.abs().sum()), 0)
        self.assertTrue(all(parameter.grad is None for parameter in decoder.parameters()))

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

    def test_stage2_epoch_trains_and_reports_the_fine_grid_offset_loss(self):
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

        args = SimpleNamespace(
            architecture="spconv_unet_fine_grid", configuration_id=None,
            seed=3103, latent_scale=1, rollout_steps=4, gradient_steps=4, validation_steps=4,
            prediction_type="x0", activation_checkpoint=False, x0_clip=8,
            mse_weight=0.5, bce_weight=1.5, bce_dropout=0.1,
            point_offset_weight=0.2, train_microbatch_size=None,
        )
        loader = [[row]]
        schedule = torch.linspace(0.999, 0.001, 1000)
        device = torch.device("cpu")
        optimizer = torch.optim.SGD(denoiser.parameters(), lr=0.01)
        with patch("models.lidar_minkowski_ae.F.dropout", wraps=torch.nn.functional.dropout) as drop:
            train = _epoch(loader, autoencoder, denoiser, optimizer, schedule, device, args, 1,
                           label="train", conditioner=conditioning, timing_limit=0)
            self.assertEqual(drop.call_args.kwargs, {"p": 0.1, "training": True})
        self.assertGreater(train["generated_bce"], 0)
        self.assertAlmostEqual(train["point_offset_loss"], 0.1, places=5)
        self.assertAlmostEqual(train["total_loss"], 0.5 * train["x0_mse"] +
                               1.5 * train["generated_bce"] + 0.2 * train["point_offset_loss"])
        self.assertTrue(bool(denoiser.predict.weight.grad.abs().sum() > 0))
        self.assertTrue(bool(denoiser.point_offset_head.layers[-1].weight.grad.abs().sum() > 0))
        with patch("models.lidar_minkowski_ae.F.dropout", side_effect=AssertionError("Validation used dropout")):
            val = _epoch(loader, autoencoder, denoiser, None, schedule, device, args, 1,
                         label="val", conditioner=conditioning, timing_limit=0)
            metrics = _evaluate(loader, autoencoder, denoiser, schedule, device, args,
                                threshold=0.5, split="val", conditioner=conditioning, tune_iou=True)
        self.assertEqual(len(val["x0_by_timestep"]), 5)
        self.assertEqual(metrics["validation_point_offset_voxels"], 1)
        self.assertAlmostEqual(metrics["validation_voxel_center_error_m"], 0.05, places=5)
        self.assertEqual(set(metrics["tuned"]), {"full_scene", "in_gate"})

    def test_exact_only_validation_counts_missing_voxels_without_matching(self):
        cells = torch.tensor([[0, 0, 2, 2], [0, 1, 2, 2], [0, 2, 2, 2], [1, 1, 2, 2]])
        xyz = FINE_GRID.centers_xyz(cells[:, [0, 3, 2, 1]])
        rows = [
            {"frame_id": "00001", "full_clean_xyz": xyz[:3], "radar_target_xyz": xyz[:2]},
            {"frame_id": "00002", "full_clean_xyz": xyz[3:], "radar_target_xyz": xyz[3:]},
        ]
        observed = torch.tensor([True, False, False, False])
        codes = torch.zeros((len(cells), FINE_CHANNELS))
        prepared = (cells, cells, None, None, codes, None, None, None, observed)
        logits = torch.tensor([8., 8., 8., -8.])
        decoded = SimpleNamespace(coordinates=cells, logits=logits)
        args = SimpleNamespace(exact_in_gate_only=True, architecture="spconv_unet_fine_grid",
                               latent_scale=1, seed=3103, validation_steps=1,
                               ground_reconstruction=SimpleNamespace(remove_ground_from_target=True))
        module = "scripts.train_stage2_minkowski_completion"
        with (patch(f"{module}._prepare", side_effect=[prepared, None]),
              patch(f"{module}._sample", return_value=codes),
              patch(f"{module}.decode_codes", return_value=decoded),
              patch(f"{module}.gather_logits", return_value=logits),
              patch(f"{module}.add_occupancy_frame", side_effect=AssertionError("Tolerant scoring called")),
              patch(f"{module}.full_frame_voxels", side_effect=AssertionError("Full-scene scoring called"))):
            report = _evaluate([rows, [rows[0]]], None, torch.nn.Identity(), None, "cpu", args,
                               threshold=0.5, split="val")
        self.assertEqual(report["missing_cell_additions"], dict(
            frames=3, predicted=2, eligible_target=2, exact_tp=1, iou=1 / 3))
        self.assertGreater(report["validation_generated_bce"], 0)
        self.assertNotIn("full_scene", report)
        self.assertNotIn("radar_ground", report)

    def test_fixed_forward_timestep_noises_all_frames_at_the_endpoint(self):
        coords = torch.tensor([[0, 0, 0, 0], [1, 0, 0, 0]])
        target = torch.tensor([[2.0], [4.0]])
        present = torch.tensor([True, True])
        prepared = (coords, coords, target, present, target, present, None, present, ~present)
        epsilon = torch.tensor([[0.5], [-0.5]])
        alphas = torch.linspace(0.999, 0.001, 1000)
        rows = [{"frame_id": "00001"}, {"frame_id": "00002"}]

        def denoiser(sites, noisy, faulty, radar, observed, time):
            torch.testing.assert_close(time, torch.tensor([999, 999]))
            expected = alphas[999].sqrt() * target + (1 - alphas[999]).sqrt() * epsilon
            torch.testing.assert_close(noisy, expected)
            return target

        with (patch("scripts.train_stage2_minkowski_completion._prepare", return_value=prepared),
              patch("scripts.train_stage2_minkowski_completion.torch.randn", return_value=epsilon)):
            mse, _, details = _losses(rows, None, denoiser, alphas, "cpu", latent_scale=1,
                                      rollout_steps=1, gradient_steps=1, seed=3103, generated_bce=False,
                                      deterministic_noise=True, prediction_type="x0", diagnostics=True,
                                      forward_timestep=999)
        self.assertEqual(float(mse), 0.0)
        self.assertEqual(details["timestep_sites"], [0, 0, 0, 0, 2])
