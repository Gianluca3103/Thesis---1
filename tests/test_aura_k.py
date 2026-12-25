import copy
import unittest
from unittest.mock import patch

import torch

from HDD_Model.train import track_ema
from models.radar_lidar_stage2.benchmark_backbones import CommonFusion


class RadarPairTest(unittest.TestCase):
    def test_only_radar_and_noisy_latent_condition_the_same_projection(self):
        baseline = CommonFusion(256, 64, latent_channels=256, latent_stride=1,
                                diffusion_channels=128, lidar_adapter=True)
        k = copy.deepcopy(baseline)
        k.use_radar_pair()
        self.assertEqual(sum(p.numel() for p in baseline.parameters()),
                         sum(p.numel() for p in k.parameters()))
        captured = []
        k.input.register_forward_pre_hook(lambda module, args: captured.append(args[0]))
        sites = torch.tensor([[0, 3, 5, 2], [0, 4, 6, 3]])
        noisy = torch.randn(2, 128)
        radar = torch.randn(2, 256)
        radar[1].zero_()
        measured = torch.tensor([True, False])
        step = torch.tensor([999])
        first = k(sites, noisy, torch.randn_like(radar), radar, measured, step)
        second = k(sites, noisy, torch.full_like(radar, float("nan")), radar, ~measured, step)
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        fused = captured[0]
        self.assertEqual(fused.shape, (2, 276))
        torch.testing.assert_close(fused[:, :128], noisy)
        torch.testing.assert_close(fused[:, 128:192], baseline.lidar_adapter(radar))
        torch.testing.assert_close(fused[:, 192:256], baseline.radar_adapter(radar))
        self.assertEqual(fused[:, 256].tolist(), [1., 0.])
        first.sum().backward()
        for adapter in (k.extra_radar_adapter, k.radar_adapter):
            self.assertGreater(adapter[1].weight.grad.norm(), 0)

    def test_ema_uses_identical_radar_routing(self):
        def network(device):
            m = torch.nn.Module()
            m.fusion = CommonFusion(256, 64, latent_channels=256, latent_stride=1,
                                    diffusion_channels=128, lidar_adapter=True)
            return m.to(device)
        model = network("cpu")
        model.fusion.use_radar_pair()
        opt = torch.optim.AdamW(model.parameters())
        with patch("HDD_Model.train.new_denoiser", side_effect=network):
            ema = track_ema(model, opt, "cpu", .999)
        self.assertIsNone(ema.fusion.lidar_adapter)
        self.assertIsNotNone(ema.fusion.extra_radar_adapter)
        self.assertEqual(list(model.state_dict()), list(ema.state_dict()))
