"""Regression tests for the four matched Context E objectives and the SSD2 queue."""

import copy
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from HDD_Model import run_e_losses as queue
from HDD_Model.context_e_losses import GradNorm, VARIANTS, configure
from scripts import train_stage2_minkowski_completion as stage

if __package__:
    from . import test_aura_ablation_h as fixture
else:
    import test_aura_ablation_h as fixture


class TestLossTrials(unittest.TestCase):
    def test_trial_settings(self):
        for name in VARIANTS:
            model = SimpleNamespace(supervise_each_x0=True)
            opts = SimpleNamespace()
            identity = {"training": {}}
            configure(name, model, opts, identity)
            settings = identity["training"]
            self.assertEqual(opts.gradnorm, "gradnorm" in name)
            self.assertEqual(settings["x0_mse_step_weights"], [1.25 if name == "mse5" else .25] * 4)
            self.assertEqual(settings["wbce_step_weights"], [0., .1, .2, .7] if
                             name.startswith("progressive") else [0., 0., 0., 1.])
        with self.assertRaises(ValueError):
            configure("mse5", SimpleNamespace(), opts, identity)

    def test_progressive_wbce_and_gradient_with_recomputation(self):
        t = fixture.ConnectedTest()
        t.setUp()
        t.model.supervise_each_x0 = t.model.progressive_wbce = True
        with patch.object(stage, "decode_codes", t.decode):
            mse, wbce, detail = stage._losses(
                t.rows, t.decoder, t.model, t.alpha, torch.device("cpu"),
                latent_scale=1., rollout_steps=4, gradient_steps=4, connected=True,
                forward_min_timestep=700, seed=3, generated_bce=True, deterministic_noise=False,
                conditioner=t, prediction_type="x0", remove_ground=True, occupied_weight=3.5,
                activation_checkpoint=True)
            self.assertEqual(len(t.decoded), 3)
            outputs = [c[2] for c in t.model.calls]
            codes = [t.model.latent_expander(x.clamp(-2, 2)) for x in outputs]
            terms = torch.stack([F.binary_cross_entropy_with_logits(
                x[:3, 0], t.present[:3].float(), pos_weight=torch.tensor(3.5)) for x in codes[1:]])
            reference = terms @ torch.tensor([.1, .2, .7])
            torch.testing.assert_close(detail["wbce_steps_234"], terms.detach())
            torch.testing.assert_close(wbce, reference)
            torch.testing.assert_close(mse, torch.stack([F.mse_loss(x, t.target) for x in codes]).mean())
            params = [t.model.latent_expander.weight, t.model.bias]
            grads = torch.autograd.grad(wbce, params, retain_graph=True)
            for actual, expected in zip(grads, torch.autograd.grad(reference, params)):
                torch.testing.assert_close(actual, expected)
            self.assertIsNone(t.decoder.weight.grad)

    def test_gradnorm_microbatch_signs_and_resume(self):
        shared = torch.nn.Parameter(torch.tensor([1., 1.]))
        full, split = GradNorm(), GradNorm()
        for balancer in (full, split):
            self.assertEqual(balancer.begin(), [1., 1.])
        a, b = shared.unbind()
        full.collect(shared, 2*a, 8*b)
        split.collect(shared, 3*a, 3*b)
        split.collect(shared, -a, 5*b)
        torch.testing.assert_close(split.pending, full.pending)
        for balancer in (full, split):
            balancer.advance(2., 8.)
            self.assertAlmostEqual(sum(balancer.begin()), 2., places=5)
            self.assertGreater(balancer.begin()[0], 1.)
        self.assertIsNone(shared.grad)
        resumed = GradNorm()
        resumed.load_state_dict(copy.deepcopy(split.state_dict()))
        for balancer in (resumed, full):
            balancer.begin()
            balancer.collect(shared, 9*a, 3*b)
            balancer.advance(9., 3.)
        torch.testing.assert_close(full.weights, resumed.weights)
        torch.testing.assert_close(full.initial, resumed.initial)

    def test_queue_retries_only_the_failed_run(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            manifest = work / "cache/manifest.json"
            manifest.parent.mkdir()
            manifest.write_text("{}")
            for name in ("train", "val", "test"):
                (work / "ssd_index" / queue.sha256(manifest) / name).mkdir(parents=True)
            for name in ("clean_lidar", "faulty_lidar_voxel", "radar_voxel", "scene_encoder"):
                base = (name if name == "scene_encoder" else "t999/models/autoencoders/" + name)
                folder = work / (queue.PREFIX + base)
                folder.mkdir(parents=True)
                (folder / "best.ckpt").touch()
            calls = []

            def fake(args):
                name = args[args.index("--loss-trial") + 1]
                calls.append(name)
                self.assertEqual(args[args.index("--iou-patience") + 1], "5")
                self.assertEqual(args[args.index("--epochs") + 1], "60")
                if len(calls) == 2:
                    return SimpleNamespace(returncode=1)
                folder = Path(args[args.index("--output") + 1]) / "spconv"
                folder.mkdir(parents=True)
                (folder / "last.ckpt").touch()
                (folder / "best_in_gate_iou.ckpt").touch()
                scores = dict(iou=.3, precision=.5, recall=.4, threshold=.52)
                (folder / "threshold_results.json").write_text(json.dumps(dict(
                    selection=dict(weights="ema", epoch=10), training=dict(loss_trial=name),
                    checkpoint_epoch=10, validation=dict(fixed=scores, best_grid=scores, pr_auc=.4),
                    test=dict(fixed=scores, validation_selected=scores))))
                return SimpleNamespace(returncode=0)

            with patch.object(queue.subprocess, "run", side_effect=fake):
                with self.assertRaisesRegex(SystemExit, "gradnorm"):
                    queue.run(work)
                queue.run(work)
                queue.run(work)
            self.assertEqual(calls, [*VARIANTS, "gradnorm"])
            with (work / "context_e_loss_trials/summary.csv").open() as stream:
                self.assertEqual([x["trial"] for x in csv.DictReader(stream)], list(VARIANTS))
