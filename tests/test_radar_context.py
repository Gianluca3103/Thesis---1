"""Multiscale radar input, gradient, checkpoint and overnight-queue checks."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from HDD_Model import run_e_losses as queue
from HDD_Model.fast_spconv import radar_inputs
from HDD_Model.scene_context import DualContext, RADAR_CONTEXTS
from HDD_Model.train import attach_context, track_ema
from models.radar_lidar_stage2.benchmark_backbones import CommonFusion
from scripts.train_stage2_minkowski_completion import _sample

if __package__:
    from .test_aura_k_speed import TinyK
else:
    from test_aura_k_speed import TinyK


class TinyContext(TinyK):
    widths = (64, 128, 256)

    def forward_sites(self, parents, features, batch_size, *, compact=None, scene_maps=None):
        # Exercise the actual adapters at each resolution without CUDA sparse kernels.
        coords = parents[:, [0, 3, 2, 1]].long()
        for level, width in enumerate(self.widths):
            index = coords.clone()
            index[:, 1:] //= 2**level
            x = features.new_zeros((len(features), width))
            features = features + self.scene_residuals(level, index, scene_maps, x)[:, :64]
        return self.head(features)


def make_model(variant):
    torch.manual_seed(17)
    model = TinyContext()
    model.scene_residuals = DualContext(variant, model.widths, (8, 16, 16))
    if variant == "R1":
        model.fusion.use_context_only()
    return model


class RadarContextTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(21)
        self.sources = torch.tensor([[0, 4, 3, 2], [0, 12, 8, 6], [1, 3, 3, 2]])
        self.queries = torch.tensor([[0, 3, 3, 2], [1, 3, 3, 2]])
        self.codes = torch.randn(3, 256)
        self.lidar = tuple(torch.randn(2, width, 8//scale, 16//scale, 16//scale)
                           for width, scale in [(8, 1), (32, 2), (128, 4)])

    def test_matched_initialization_and_direct_path(self):
        r1, r2 = map(make_model, RADAR_CONTEXTS)
        torch.testing.assert_close(r1.scene_residuals.state_dict(), r2.scene_residuals.state_dict())
        self.assertEqual(r1.fusion.input.in_features, 147)
        self.assertFalse(any("adapter" in key for key in r1.fusion.state_dict()))
        self.assertEqual(r2.fusion.input.in_features, 276)
        old = r2.fusion.input.weight
        torch.testing.assert_close(r1.fusion.input.weight, torch.cat([old[:, :128], old[:, -19:]], 1))
        with patch("HDD_Model.fast_spconv.gather_codes", side_effect=AssertionError):
            a = radar_inputs(self.sources, self.codes, self.queries, "R1")
        self.assertEqual(a.direct.shape, (2, 0))
        b = radar_inputs(self.sources, self.codes, self.queries, "R2")
        torch.testing.assert_close(b.direct[0], torch.zeros(256))
        torch.testing.assert_close(b.direct[1], self.codes[2])
        torch.testing.assert_close(a.features, b.features)
        self.assertEqual(len(a.features), 3)

    def test_off_gate_neighbors_and_batch_isolation(self):
        context = make_model("R1").scene_residuals
        def encode(codes):
            payload = radar_inputs(self.sources, codes, self.queries, "R1")
            return context.prepare_radar(payload, self.lidar, 2)[1]
        a = encode(self.codes)
        changed = self.codes.clone()
        changed[0] *= -1
        b = encode(changed)
        for level, width in enumerate((64, 128, 256)):
            torch.testing.assert_close(a[1][level][1], b[1][level][1])
            nn.init.normal_(context.radar.adapters[str(level)][1].weight)
            idx = self.queries[:, [0, 3, 2, 1]].clone()
            idx[:, 1:] //= 2**level
            x = torch.zeros(2, width)
            y, z = (context(level, idx, m, x) for m in (a, b))
            self.assertEqual(y.shape, x.shape)
            self.assertFalse(torch.allclose(y[0], z[0]))
            torch.testing.assert_close(y[1], z[1])

    def test_one_map_build_per_rollout_and_end_to_end_gradients(self):
        for variant in RADAR_CONTEXTS:
            model = make_model(variant)
            # Residuals are zero at initialization. Simulate a first update.
            for layer in model.scene_residuals.radar.adapters.values():
                nn.init.normal_(layer[1].weight, std=.03)
            payload = radar_inputs(self.sources, self.codes, self.queries, variant)
            calls = []
            model.scene_residuals.radar_encoder.fine.register_forward_hook(lambda *_: calls.append(1))

            def backward(reuse):
                calls.clear()
                model.zero_grad(set_to_none=True)
                model.k_reuse, model.k_recompute = reuse, 4
                x = _sample(model, self.queries, torch.zeros(2, 256), torch.zeros(2, dtype=torch.bool),
                            payload, torch.linspace(.999, .00001, 1000), ["0", "1"],
                            steps=4, gradient_steps=4, seed=3, prediction_type="x0",
                            activation_checkpoint=True, training_latent=self.codes[:2],
                            site_counts=[1, 1], scene_maps=self.lidar)
                x.square().mean().backward()
                self.assertEqual(len(calls), 1)
                grads = {k: v.grad.clone() for k, v in model.named_parameters() if v.requires_grad}
                for key in ("project.1", "fine", "mid.0", "coarse.0", "scene.3"):
                    grad = grads["scene_residuals.radar_encoder." + key + ".weight"]
                    self.assertGreater(float(grad.norm()), 0.)
                return x.detach(), grads

            torch.testing.assert_close(backward(True), backward(False), atol=1e-6, rtol=1e-5)

    def test_ema_contains_radar_pyramid_and_correct_projection(self):
        def fresh(device):
            # The production factory returns the two sensor adapters before conversion.
            net = TinyContext()
            net.fusion = CommonFusion(256, 64, latent_channels=256, latent_stride=1,
                                      diffusion_channels=128, lidar_adapter=True)
            return net.to(device)

        for variant in RADAR_CONTEXTS:
            model = TinyContext()
            attach_context(model, variant, "cpu")
            opt = torch.optim.SGD(model.parameters(), lr=.1)
            with patch("HDD_Model.train.new_denoiser", side_effect=fresh):
                ema = track_ema(model, opt, "cpu", .5)
            self.assertEqual(list(dict(model.named_parameters())), list(dict(ema.named_parameters())))
            self.assertFalse(any(p.requires_grad for p in ema.parameters()))
            p = model.scene_residuals.radar_encoder.fine.weight
            before = p.detach().clone()
            p.grad = torch.ones_like(p)
            opt.step()
            torch.testing.assert_close(ema.scene_residuals.radar_encoder.fine.weight, before - .05)

    def test_overnight_queue_order_and_idempotence(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            manifest = work / "cache/manifest.json"
            manifest.parent.mkdir()
            manifest.write_text("{}")
            for split in ("train", "val", "test"):
                (work / "ssd_index" / queue.sha256(manifest) / split).mkdir(parents=True)
            for name in ("clean_lidar", "faulty_lidar_voxel", "radar_voxel", "scene_encoder"):
                base = name if name == "scene_encoder" else "t999/models/autoencoders/" + name
                folder = work / (queue.PREFIX + base)
                folder.mkdir(parents=True)
                (folder / "best.ckpt").touch()
            calls = []

            def fake(args):
                name = args[args.index("--scene-context")+1]
                calls.append(name)
                for flag, value in [("--epochs", "60"), ("--iou-patience", "5"), ("--ema-decay", "0.999"),
                                    ("--occupied-weight", "3.5"), ("--batch-size", "4"), ("--workers", "2")]:
                    self.assertEqual(args[args.index(flag)+1], value)
                self.assertNotIn("--loss-trial", args)
                self.assertIn("--report-thresholds", args)
                folder = Path(args[args.index("--output")+1]) / "spconv"
                self.assertEqual(folder, work / (queue.PREFIX + "Context_" + name) / "models/spconv")
                folder.mkdir(parents=True)
                (folder / "last.ckpt").touch()
                (folder / "best_in_gate_iou.ckpt").touch()
                score = dict(iou=.3, precision=.5, recall=.4, threshold=.52)
                (folder / "threshold_results.json").write_text(json.dumps(dict(
                    selection=dict(weights="ema", epoch=10), training=dict(scene_context=name),
                    checkpoint_epoch=10, validation=dict(fixed=score, best_grid=score, pr_auc=.4),
                    test=dict(fixed=score, validation_selected=score))))
                return SimpleNamespace(returncode=0)

            with patch.object(queue.subprocess, "run", side_effect=fake):
                queue.run(work, radar_context=True)
                queue.run(work, radar_context=True)
            self.assertEqual(calls, ["R1", "R2"])
            with (work / "radar_context_trials/summary.csv").open() as stream:
                self.assertEqual([x["trial"] for x in csv.DictReader(stream)], calls)
