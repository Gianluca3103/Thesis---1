"""Core math and stopping rules for AURA experiments I and J."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

import torch

from HDD_Model import train
from HDD_Model.train import update_wbce_stop, IJ_MAX_EPOCHS
from models.radar_lidar_stage2.sparse_residual import cosine_alpha_bars
from models.radar_lidar_stage2.radar_ground_targets import RadarReconstruction
from scripts import aura_ij as ij
from scripts import train_stage2_minkowski_completion as stage
import test_aura_ablation_h as h


class PredictionTests(unittest.TestCase):
    def test_roundtrip(self):
        a = cosine_alpha_bars()[[0, 1, 100, 500, 989, 998]].double()[:, None]
        clean, noise = torch.randn(2, 6, 8, dtype=torch.float64)
        xt = a.sqrt() * clean + (1 - a).sqrt() * noise
        v = a.sqrt() * noise - (1 - a).sqrt() * clean
        for kind, expected in (("velocity", v), ("epsilon", noise)):
            recovered, eps = ij.decode(xt, expected, a, kind, 8.)
            torch.testing.assert_close(recovered, clean)
            torch.testing.assert_close(eps, noise)

    def test_start_plan_is_paired_and_deterministic(self):
        ids = list(range(1000))
        draws = ij.forward_times(ids, 22, mixed=True)
        self.assertEqual(draws.count(ij.PURE), 500)
        self.assertEqual(draws, ij.forward_times(ids[::-1], 22, mixed=True)[::-1])
        validation = ij.forward_times(ids, 22, mixed=False)
        self.assertTrue(all(0 <= t <= 998 for t in validation))
        self.assertTrue(all(t == ij.PURE or t == v for t, v in zip(draws, validation)))
        self.assertNotEqual(draws, ij.forward_times(ids, 23, mixed=True))
        self.assertNotIn(ij.PURE, ij.forward_times(["one"], 1, mixed=True))

    def test_two_targets_and_pure_start_mask(self):
        # Two sites in each view. Change only the clean target of the pure view.
        for kind in ("epsilon", "velocity"):
            fixture = h.ConnectedTest()
            fixture.setUp()
            model = fixture.model
            noise = torch.full((4, 128), .2)
            a = fixture.alpha[401]
            expected = noise[:2]
            if kind == "velocity":
                expected = a.sqrt() * expected - (1 - a).sqrt() * fixture.target[:2, :128]
            def sample():
                return ij.rollout(model, fixture.sites, fixture.faulty, fixture.observed,
                                  fixture.radar, fixture.alpha, noise, [401, ij.PURE],
                                  prediction_type=kind, x0_clip=8., target=fixture.target,
                                  supervised_sites=2)
            final, mse = sample()
            self.assertEqual([x[1] for x in model.calls], [[401, 998], [267, 665], [134, 333], [0, 0]])
            first = model.calls[0][2]
            torch.testing.assert_close(mse, (first[:2] - expected).square().mean())
            grad = torch.autograd.grad(mse, first, retain_graph=True)[0]
            self.assertGreater(grad[:2].norm(), 0)
            self.assertEqual(grad[2:].norm(), 0)
            self.assertTrue(torch.isfinite(final).all())
            fixture.target = fixture.target.clone()
            fixture.target[2:] = 1234.
            other, other_mse = sample()
            torch.testing.assert_close(mse, other_mse)
            torch.testing.assert_close(final, other)

    def test_low_times_and_shared_gradient(self):
        for kind in ("epsilon", "velocity"):
            for t in (0, 1, 2, 511):
                fixture = h.ConnectedTest()
                fixture.setUp()
                with patch.object(stage, "decode_codes", fixture.decode), \
                        patch.object(stage, "_diffusion_regression", side_effect=AssertionError):
                    mse, wbce, _ = stage._losses(
                        fixture.rows, fixture.decoder, fixture.model, fixture.alpha, torch.device("cpu"),
                        latent_scale=1., rollout_steps=4, gradient_steps=4, connected=True, seed=3,
                        ij_plan=([t, ij.PURE], 2), generated_bce=True, deterministic_noise=False,
                        conditioner=fixture, prediction_type=kind, remove_ground=True, occupied_weight=3.5)
                self.assertEqual(len(fixture.model.calls), 4)
                self.assertEqual(len(fixture.decoded), 1)
                self.assertTrue(torch.isfinite(wbce + mse))
                if t == 511:
                    first = fixture.model.calls[0][2]
                    for loss in (mse, wbce):
                        grad = torch.autograd.grad(loss, first, retain_graph=True)[0]
                        self.assertGreater(grad[:2].norm(), 0)
                (mse + wbce).backward()
                self.assertTrue(torch.isfinite(fixture.model.bias.grad))

    def test_validation_mse_does_not_change_scoring(self):
        for kind in ("epsilon", "velocity"):
            fixture = h.ConnectedTest()
            fixture.setUp()
            fixture.occupied = lambda rows, fine, device, name: fixture.present
            args = SimpleNamespace(architecture="test", latent_scale=1., validation_steps=4,
                                   connected=True, prediction_type=kind, exact_in_gate_only=True,
                                   seed=3, x0_clip=8., ground_reconstruction=RadarReconstruction.ablation("B"))
            with patch.object(stage, "decode_codes", fixture.decode), \
                    patch.object(stage, "_clean_target_codes", return_value=(fixture.target, fixture.present)):
                def evaluate(split, losses):
                    return stage._evaluate(
                        [fixture.rows], fixture.decoder, fixture.model, fixture.alpha, torch.device("cpu"),
                        args, threshold=.5, split=split, conditioner=fixture, include_bce=losses,
                        include_forward_mse=losses)
                val = evaluate("val", True)
                self.assertIn(ij.MSE_KEYS[kind], val)
                self.assertEqual(len(fixture.model.calls), 5)
                self.assertEqual([c[1] for c in fixture.model.calls[:4]], [[t, t] for t in (998, 665, 333, 0)])
                fixture.model.calls.clear()
                test = evaluate("test", False)
                self.assertEqual(len(fixture.model.calls), 4)
                self.assertNotIn(ij.MSE_KEYS[kind], test)
                torch.testing.assert_close(fixture.decoded[0], fixture.decoded[1])
                self.assertEqual(val["missing_cell_additions"], test["missing_cell_additions"])


class PatienceTests(unittest.TestCase):
    def test_training_loop_uses_ema_and_restores_patience(self):
        class Dataset:
            epoch = None

            def set_epoch(self, epoch):
                self.epoch = epoch

            def __len__(self):
                return 1

        dataset = Dataset()
        loader = unittest.mock.MagicMock(dataset=dataset)
        loader.__len__.return_value = 1
        raw, ema = torch.nn.Linear(1, 1), torch.nn.Linear(1, 1)
        opts = SimpleNamespace(architecture="test", connected=True, prediction_type="epsilon",
                               occupied_weight=3.5, zero_latent=False, occupancy_only=False,
                               forward_min_timestep=0, bce_weight=1., mse_weight=1.)
        identity = {"training": {"ablation": "I", "early_stop_metric": "ema_val_wbce"}}
        build = (None, None, raw, opts, None, identity)
        metrics = dict(frames=1, total_loss=.7, generated_bce=.4, noise_mse=.3)

        def val(_loader, _decoder, network, *args, **kwargs):
            epoch = dataset.epoch
            # Raw loss and IoU improve throughout. Only EMA WBCE stalls after epoch 2.
            loss = .3 if network is ema and epoch >= 2 else .5 - .001 * epoch
            return dict(validation_frames=1, forward_frames=1, validation_generated_bce=loss,
                        validation_occupied_voxels=0, validation_empty_voxels=1,
                        validation_occupied_bce=None, noise_mse=.2,
                        missing_cell_additions={"frames": 1, "iou": .01 * epoch})

        with tempfile.TemporaryDirectory() as root, contextlib.redirect_stdout(io.StringIO()), \
                patch.object(train, "build_spconv", return_value=build), \
                patch.object(train, "track_ema", return_value=ema), \
                patch.object(train, "make_loader", return_value=loader), \
                patch.object(stage, "_epoch", return_value=metrics), \
                patch.object(stage, "_evaluate", side_effect=val):
            work = Path(root)
            (work / "manifest.json").write_text('{"splits": {}}')
            args = SimpleNamespace(output=work, cache=work, ssd_index=None, lr=.0001, ema_decay=.999,
                                   benchmark_frames=0, seed=3, epochs=6, forward_timestep=None,
                                   buffer_mib=1, workers=0, batch_size=4)
            def run():
                train.train_spconv(args, torch.device("cpu"))
                return [json.loads(line) for line in (work / "spconv/history.jsonl").read_text().splitlines()]
            self.assertEqual(run()[-1]["early_stop"]["stale_epochs"], 4)
            args.epochs = 40
            records = run()
            self.assertEqual(len(records), 12)
            self.assertTrue(records[-1]["early_stop"]["stopped"])
            self.assertEqual(records[-1]["best"]["epoch"], 12)
            self.assertEqual(len(run()), 12)
            self.assertEqual(torch.load(work / "spconv/best_val_wbce.ckpt", weights_only=False)["epoch"], 2)

    def test_strict_minimum_reset_and_resume(self):
        self.assertEqual(IJ_MAX_EPOCHS, 40)
        state = None
        for epoch, wbce in enumerate([.21] + [.22] * 9 + [.209] + [.209, .215] * 5, 1):
            state = update_wbce_stop(state, epoch, wbce)
            self.assertEqual(state["stopped"], epoch == 21)
            self.assertEqual(state["best_epoch"], 1 if epoch < 11 else 11)
            if epoch == 15:
                state = dict(state)
                self.assertEqual(state["stale_epochs"], 4)
        with self.assertRaises(RuntimeError):
            update_wbce_stop(state, 22, float("nan"))
