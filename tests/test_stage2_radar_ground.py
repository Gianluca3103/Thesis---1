import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from models.lidar_minkowski_ae import FineVoxelAutoencoder
from models.radar_lidar_stage2.fine_grid_latent import FINE_CHANNELS, FineVoxelLatent
from models.radar_lidar_stage2.ground_range_geometry import (
    clean_ground_mask,
    plane_support,
)
from models.radar_lidar_stage2.point_offsets import (
    RadarPointOffsetHead,
    voxel_centers_and_scale,
)
from models.radar_lidar_stage2.radar_ground_metrics import RadarGroundFrame
from models.radar_lidar_stage2.radar_ground_targets import (
    RadarGroundCache,
    RadarReconstruction,
    ground_penalty,
    label_ground_and_regions,
)
from models.radar_lidar_stage2.validation_thresholds import TunedOccupancyValidation
from scripts.prepare_stage2_radar_ground import FrozenAutoencoderAudit, prepare_frame
from scripts.train_stage2_minkowski_completion import (
    _backward_batch,
    _evaluate,
    _losses,
    _prepare,
)
from scripts.view_stage2_radar_checkpoint import describe_overlap, ground_preview_layers, write_preview


class FixtureEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoded = []

    def forward(self, coords, inputs):
        self.encoded.append(coords.clone())
        return FineVoxelLatent(coords, inputs.expand(-1, FINE_CHANNELS))


class FixtureRadar(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.logit = torch.nn.Parameter(torch.tensor(1.0))
        self.point_offset_head = RadarPointOffsetHead(FINE_CHANNELS)

    def forward(self, cells, noisy, faulty, radar, present, timestep):
        return self.logit.expand_as(noisy)


class RadarGroundTest(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cpu")
        self.cells = torch.tensor([[0, x, 80, 2] for x in range(10, 14)], dtype=torch.int32)
        self.centers, _ = voxel_centers_and_scale(self.cells)
        mixed = self.centers[1] + torch.tensor([0.0, 0.0, 0.05])
        self.row = {
            "frame_id": "00001", "fine_zyx": self.cells[:, [3, 2, 1]],
            "full_clean_xyz": torch.cat((self.centers[[0, 1, 3]], mixed[None])),
            "faulty_xyz": self.centers[3:4], "non_ground_xyz": mixed[None],
            "radar_target_xyz": mixed[None],
            "filtered_radar": torch.zeros((1, 7)),
        }
        with patch("models.lidar_minkowski_ae.FineVoxelEncoder", return_value=FixtureEncoder()):
            self.ae = FineVoxelAutoencoder().eval().requires_grad_(False)
        self.ae.decoder = torch.nn.Linear(FINE_CHANNELS, 1, bias=True).requires_grad_(False)
        with torch.no_grad():
            self.ae.decoder.weight.fill_(1 / FINE_CHANNELS)
            self.ae.decoder.bias.fill_(-0.5)
        self.model = FixtureRadar()
        self.schedule = torch.linspace(0.999, 0.001, 1000)
        self.options = {
            "latent_scale": 1, "rollout_steps": 4, "gradient_steps": 4,
            "seed": 3103, "generated_bce": True, "deterministic_noise": True,
            "conditioner": self.condition, "prediction_type": "x0", "x0_clip": 8,
            "point_offset_weight": 0.2, "remove_ground": True, "ground_penalty_weight": 0.5,
        }

    @staticmethod
    def condition(rows, sites, faulty):
        zeros = torch.zeros((len(sites), FINE_CHANNELS))
        return zeros, zeros, torch.zeros(len(sites), dtype=torch.bool)

    def test_ground_removed_before_encoding_and_mixed_centroid_supervised(self):
        prepared = _prepare([self.row], self.ae, self.device, training_target=True,
                            conditioner=self.condition)
        torch.testing.assert_close(self.ae.encoder.encoded[-1], self.cells[1:2])
        self.assertEqual(prepared[7].tolist(), [False, True, False, False])
        _, bce, losses = _losses([self.row], self.ae, self.model, self.schedule, self.device, **self.options)
        # Missing ground, mixed, empty, and observed ground, respectively.
        targets = torch.tensor([0., 1., 0., 0.])
        expected = F.binary_cross_entropy_with_logits(torch.full((4,), 0.5), targets)
        torch.testing.assert_close(bce, expected)
        self.assertAlmostEqual(float(losses["point_offset_loss"].detach()), 0.1, places=5)

    def test_ground_penalty_gradient_empty_mask_and_weight(self):
        options = dict(self.options, point_offset_weight=0, generated_bce=False)
        _, _, high = _losses([self.row], self.ae, self.model, self.schedule, self.device, **options)
        high["ground_suppression_loss"].backward()
        self.assertGreater(float(self.model.logit.grad), 0.0)
        self.assertIsNone(self.ae.decoder.weight.grad)
        with torch.no_grad():
            self.model.logit.fill_(-1)
        _, _, low = _losses([self.row], self.ae, self.model, self.schedule, self.device, **options)
        difference = (high["ground_suppression_loss"] - low["ground_suppression_loss"]).detach()
        self.assertGreater(float(difference), 0.0)
        self.assertGreater(float(difference), float(0.1 * difference))
        logits = torch.tensor([3.0], requires_grad=True)
        empty = ground_penalty(logits, torch.tensor([False]))
        empty.backward()
        self.assertEqual(float(empty.detach()), 0.0)
        torch.testing.assert_close(logits.grad, torch.zeros_like(logits))

    def test_microbatch_normalizes_by_the_total_number_of_ground_voxels(self):
        latter = dict(self.row, frame_id="00002", full_clean_xyz=self.row["non_ground_xyz"])
        rows = [self.row, latter]
        reports = []
        for size in (2, 1):
            self.model.zero_grad(set_to_none=True)
            _, bce, losses = _backward_batch(rows, self.ae, self.model, self.schedule, self.device,
                                            mse_weight=0.5, bce_weight=1.5, microbatch_size=size,
                                            loss_options=self.options)
            reports.append((bce, losses["ground_suppression_loss"], float(self.model.logit.grad)))
        np.testing.assert_allclose(*reports, rtol=1e-6)

    def test_inference_does_not_read_clean_data_or_encode_a_clean_latent(self):
        inference_row = {key: self.row[key] for key in ("frame_id", "fine_zyx", "faulty_xyz")}
        with patch.object(self.ae, "encode", side_effect=AssertionError("unexpected clean encode")):
            result = _prepare([inference_row], self.ae, self.device, training_target=False,
                              conditioner=self.condition)
        torch.testing.assert_close(result[0], self.cells)
        self.assertIsNone(result[2])

    def test_ablation_cache_keys_isolate_full_clean_and_non_ground_latents(self):
        with TemporaryDirectory() as root:
            root = Path(root)
            (root / "val").mkdir()
            (root / "val/manifest.json").write_text("{}")
            checkpoint = root / "frozen.ckpt"
            checkpoint.write_bytes(b"synthetic frozen encoder")
            args = SimpleNamespace(**dict.fromkeys(
                ("data_cache_root", "faulty_root", "support_cache_root", "fault_region_root"), root),
                lidar_checkpoint=checkpoint, radar_ground_cache_root=root / "ground")
            a, b, c = [RadarGroundCache(args, "val", RadarReconstruction.ablation(trial)) for trial in "ABC"]
            self.assertNotEqual(a.path, b.path)
            self.assertEqual(c.path, b.path)
            a.save("00001", {"latent": torch.ones(1)})
            self.assertFalse((b.path / "00001.pt").exists())
            mask = np.array([True, True, True, False])
            meta = SimpleNamespace(frame_id="00001", lidar_path=root / "lidar/velodyne/00001.bin")
            audit = FrozenAutoencoderAudit()
            with patch("scripts.prepare_stage2_radar_ground.label_ground_and_regions", return_value=(mask, None)):
                for trial, cache in (("A", a), ("B", b)):
                    record = prepare_frame(self.row, meta, {"kind": "full_scan"}, self.ae,
                                           RadarReconstruction.ablation(trial), self.device, audit, 0.5)
                    cache.save("00001", record)
            self.assertEqual(len(a.load("00001")["latent"][0]), 3)
            self.assertEqual(b.load("00001")["latent"][0].tolist(), [self.cells[1, 1:].tolist()])
            self.assertEqual(audit.report(1)["recall"], 1.0)
            self.assertEqual(audit.report(1)["ground_leakage_rate"], 0.0)

    def test_non_ground_and_full_scene_sweeps_use_different_truth(self):
        candidates = self.cells[:3, [0, 3, 2, 1]]
        validation = TunedOccupancyValidation()
        truth = torch.tensor([True, False, False])
        full = torch.tensor([True, True, False])
        ground = np.array([False, True, False])
        frame = RadarGroundFrame(truth.numpy(), ground, np.array([3, 0, 3]), 2, 1)
        validation.add(candidates, torch.tensor([0.8, 0.4, 0.3]), truth,
                       self.centers[[0, 1, 3]], self.centers[3:4], full_occupied=full,
                       radar_ground=frame)
        report = validation.metrics(0.5)
        self.assertAlmostEqual(report["tuned"]["in_gate"]["threshold"], 0.8)
        self.assertAlmostEqual(report["tuned"]["full_scene"]["threshold"], 0.4)
        radar = report["tuned"]["full_scene"]["radar_ground"]
        self.assertEqual(radar["ground_only_false_positives"], 1)
        self.assertEqual(radar["ground_leakage_rate"], 0.5)
        self.assertEqual(radar["non_ground_candidate_coverage"], 0.5)
        self.assertEqual(radar["region_ious"]["vehicle"], 1.0)

    def test_full_rollout_reports_ground_supervision(self):
        row = dict(self.row, radar_ground_regions=torch.tensor([0, 3, 3, 0]),
                   missing_non_ground=1, missing_ground_only=1)
        args = SimpleNamespace(architecture="radar", latent_scale=1, seed=3103, validation_steps=4,
                               prediction_type="x0", x0_clip=8,
                               ground_reconstruction=RadarReconstruction.ablation("B"))
        report = _evaluate([[row]], self.ae, self.model, self.schedule, self.device, args,
                           threshold=0.5, split="val", conditioner=self.condition, tune_iou=True)
        self.assertEqual(report["validation_ground_loss_voxels"], 2)
        self.assertAlmostEqual(report["validation_ground_suppression_loss"], math.log1p(math.exp(0.5)))
        self.assertEqual(report["radar_ground"]["ground_only_false_positives"], 1)

    def test_ground_labels_reuse_existing_plane_and_keep_annotated_objects(self):
        xy = np.stack(np.meshgrid(np.arange(1, 9), np.arange(-3, 4)), axis=-1).reshape(-1, 2)
        xyz = np.column_stack((xy, -1.6 + 0.02 * xy[:, 0]))
        plane, _ = plane_support(xyz, seed=3103)
        expected = np.abs(xyz[:, 2] - xyz[:, :2] @ plane[:2] - plane[2]) <= 0.15
        np.testing.assert_array_equal(clean_ground_mask(xyz, seed=3103), expected)
        with patch("models.radar_lidar_stage2.radar_ground_targets.point_object_masks",
                   return_value=[(0, "Pedestrian", np.r_[True, np.zeros(len(xyz) - 1, bool), True])]):
            ground, regions = label_ground_and_regions(
                xyz, xyz[:1], seed=3103, label_path=None, camera_from_lidar=np.eye(4))
        self.assertFalse(ground[0])
        np.testing.assert_array_equal(ground[1:], expected[1:])
        self.assertEqual(regions.tolist(), [5])

    def test_preview_keeps_mixed_voxels_out_of_ground_leakage(self):
        cache = SimpleNamespace(load=lambda frame: {"ground_mask": torch.tensor([True, True, True, False])})
        radar = self.centers[:2].numpy()
        layers = ground_preview_layers(cache, self.row, radar, radar)
        np.testing.assert_allclose(layers["radar_leakage"], radar[:1])
        with TemporaryDirectory() as root:
            output = Path(root) / "index.html"
            write_preview(output, {"epoch": 1, "objective": "in_gate", "iou": 0.5, "threshold": 0.5},
                          [{"points": {name: "" for name in layers}}])
            self.assertIn("Radar ground leakage", output.read_text(encoding="utf-8"))

    def test_preview_overlap_uses_shared_voxels_and_lidar_positions(self):
        points = self.centers.numpy()
        ground = points[:2]
        radar = points[1:3].copy()
        radar[0, 0] += 0.03
        union = points[:3]
        shared, unique, counts = describe_overlap(ground, radar, union)
        np.testing.assert_array_equal(shared, ground[1:2])
        self.assertEqual(unique.tolist(), [False, True])
        self.assertEqual(counts, {"lidar_ground": 2, "radar": 2, "shared": 1, "union": 3})


if __name__ == "__main__":
    unittest.main()
