"""The wider radar path preserves the original 64-channel checkpoint layout."""

import unittest
from pathlib import Path
import tempfile

import torch

from models.radar_lidar_crossmodal_v1.radar_self_autoencoder import (
    RadarSelfAutoencoder, reconstruction_loss, target_slots)
from models.lidar_encoder_ablation import LidarLatentEncoder
from models.radar_lidar_stage2.benchmark_conditioning import FrozenConditioning


class RadarVoxelWideTest(unittest.TestCase):
    def test_default_state_is_still_loadable_and_wide_encoder_has_capacity(self):
        original = RadarSelfAutoencoder(None)
        reloaded = RadarSelfAutoencoder(None, encoder_width=64)
        reloaded.load_state_dict(original.state_dict(), strict=True)
        wide = RadarSelfAutoencoder(None, encoder_width=128)
        self.assertEqual(original.encoder.output_adapter[0].out_features, 64)
        self.assertEqual(wide.encoder.output_adapter[0].out_features, 128)
        self.assertGreater(sum(p.numel() for p in wide.encoder.parameters()),
                           sum(p.numel() for p in original.encoder.parameters()))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA sparse radar smoke")
    def test_wide_radar_reconstructs_and_backpropagates(self):
        torch.manual_seed(7)
        points = torch.randn((1, 24, 7), device="cuda")
        points[..., 0] = points[..., 0] * 4 + 12
        points[..., 1] *= 4
        points[..., 2] *= 0.5
        valid = torch.ones((1, 24), dtype=torch.bool, device="cuda")
        model = RadarSelfAutoencoder(None, encoder_width=128).cuda()
        prediction = model(points, valid)
        labels = target_slots(prediction, points, valid)
        loss, _ = reconstruction_loss(prediction, labels)
        loss.backward()
        self.assertEqual(prediction.features.shape[1], 32)
        self.assertGreater(len(prediction.coords), 0)
        self.assertTrue(all(parameter.grad is None or
                            bool(torch.isfinite(parameter.grad).all())
                            for parameter in model.parameters()))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA frozen conditioning smoke")
    def test_stage2_loads_wide_radar_checkpoint(self):
        with tempfile.TemporaryDirectory() as root:
            radar_path = Path(root) / "radar.ckpt"
            lidar_path = Path(root) / "lidar.ckpt"
            radar = RadarSelfAutoencoder(None, encoder_width=128)
            lidar = LidarLatentEncoder("voxelnet", 128)
            torch.save({"identity": {"stage2_cropped_radar": True,
                                     "encoder_width": 128},
                        "model": radar.state_dict()}, radar_path)
            torch.save({"variant": "voxelnet", "width": 128,
                        "decoder_sha256": "decoder",
                        "source_fault_manifest_sha256": {"train": "a", "val": "b"},
                        "model_state": lidar.state_dict()}, lidar_path)
            condition = FrozenConditioning(
                radar_variant="voxel", lidar_variant="voxel",
                radar_checkpoint=radar_path, lidar_checkpoint=lidar_path,
                device=torch.device("cuda"), expected_decoder_sha256="decoder",
                expected_fault_manifests={"train": "a", "val": "b"})
            self.assertEqual(condition.radar_model.encoder_width, 128)


if __name__ == "__main__":
    unittest.main()
