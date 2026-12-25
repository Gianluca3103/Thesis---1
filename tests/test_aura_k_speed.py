import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from HDD_Model.k_speed import benchmark
from models.radar_lidar_stage2.benchmark_backbones import CommonFusion, SharedGridSpConvUNet
from scripts.train_stage2_minkowski_completion import _sample, _train_batch


class TinyK(SharedGridSpConvUNet):
    def __init__(self):
        nn.Module.__init__(self)
        self.fusion = CommonFusion(256, 64, latent_channels=256, latent_stride=1,
                                   diffusion_channels=128, lidar_adapter=True)
        self.fusion.use_radar_pair()
        self.diffusion_channels = 128
        self.latent_compressor = nn.Linear(256, 128, bias=False).requires_grad_(False)
        self.head = nn.Linear(64, 128)

    def forward_sites(self, parents, features, batch_size, *, compact=None):
        if compact is not None:
            torch.testing.assert_close(compact, parents[:, [0, 3, 2, 1]].int())
        return self.head(features)


class KSpeedTest(unittest.TestCase):
    def test_rollout_matches_and_reuses_only_within_one_batch(self):
        torch.manual_seed(8)
        model = TinyK()
        calls = []
        model.fusion.extra_radar_adapter.register_forward_hook(lambda *_: calls.append(1))
        sites = torch.tensor([[0, 2, 3, 1], [1, 3, 8, 2], [1, 4, 9, 3]])
        radar = torch.randn(3, 256)
        radar[1].zero_()

        def backward(reuse, count):
            model.zero_grad(set_to_none=True)
            calls.clear()
            model.k_reuse, model.k_recompute = reuse, count
            x = _sample(model, sites, torch.zeros_like(radar), torch.zeros(3, dtype=torch.bool),
                        radar, torch.linspace(.999, .00001, 1000), ["a", "b"], steps=4,
                        gradient_steps=4, seed=3, prediction_type="x0", activation_checkpoint=True,
                        training_latent=radar, site_counts=[1, 2])
            x.square().sum().backward()
            if reuse:
                self.assertEqual(len(calls), 1)
            return x.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad}

        reference = backward(False, 4)
        for count in range(5):
            torch.testing.assert_close(backward(True, count), reference, atol=1e-6, rtol=1e-5)
        self.assertGreater(reference[1]["fusion.extra_radar_adapter.1.weight"].norm(), 0)
        radar.add_(2.)
        self.assertFalse(torch.equal(backward(True, 1)[0], reference[0]))

    def test_memory_retry_keeps_batch_and_benchmark_does_not_retry(self):
        model = TinyK()
        optimizer = torch.optim.AdamW(model.parameters())
        args = SimpleNamespace(train_microbatch_size=4, mse_weight=1., bce_weight=1.)
        model.k_reuse, model.k_recompute = True, 2
        failure = torch.cuda.OutOfMemoryError("CUDA out of memory")
        with patch("scripts.train_stage2_minkowski_completion._backward_batch",
                   side_effect=[failure, None, failure]) as call:
            _train_batch([{}] * 4, None, model, optimizer, None, "cpu", args, {})
            self.assertEqual((model.k_reuse, model.k_recompute), (False, 4))
            self.assertEqual([c.kwargs["microbatch_size"] for c in call.call_args_list], [4, 4])
            args.train_microbatch_size = None
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                _train_batch([{}] * 4, None, model, optimizer, None, "cpu", args, {})

    def test_sweep_requires_headroom_and_confirmation(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            latest = folder / "spconv/last.ckpt"
            latest.parent.mkdir()
            latest.write_bytes(b"untouched")
            command = ["--output", tmp, "--report-thresholds", "--best-copy", "best.ckpt",
                       "--ema-decay", "0.999", "--ablation-k"]
            repeats = []

            def fake_run(cmd, **kwargs):
                self.assertIn("--benchmark-resume", cmd)
                self.assertIn("--ema-decay", cmd)
                self.assertNotIn("--best-copy", cmd)
                self.assertNotIn("--report-thresholds", cmd)
                cp = int(cmd[cmd.index("--k-recompute") + 1])
                if cp == 0:
                    return SimpleNamespace(returncode=1)
                path = Path(cmd[cmd.index("--benchmark-report") + 1])
                fps = 40 if "--k-reuse" not in cmd else 48 - cp
                if cp == 3:
                    fps = 55
                if cp == 2 and "--k-reuse" in cmd:
                    repeats.append(cp)
                    if len(repeats) == 2:
                        fps = repeat_speed
                path.write_text(json.dumps(dict(frames_per_second=fps, dense_ok=cp != 3,
                                                peak_reserved_bytes=95 if cp == 1 else 70,
                                                available_bytes=100)))
                return SimpleNamespace(returncode=0)

            for repeat_speed in (46, 40):
                repeats.clear()
                with patch("HDD_Model.k_speed.subprocess.run", side_effect=fake_run), \
                        contextlib.redirect_stdout(io.StringIO()):
                    result = benchmark(command, folder, 21422)
                self.assertEqual(result, ["--k-recompute", "2", "--k-reuse"] if repeat_speed == 46
                                 else ["--k-recompute", "4"])
                self.assertEqual(latest.read_bytes(), b"untouched")
