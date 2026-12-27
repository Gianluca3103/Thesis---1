"""Check both AURA Context C controls without GPU sparse kernels."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from HDD_Model.context_tolerance import ViewCollector
from scripts import train_stage2_minkowski_completion as stage


class Network(torch.nn.Module):
    diffusion_channels = 2

    def __init__(self, refine):
        super().__init__()
        self.deterministic_refinement = refine
        self.scene_residuals = torch.nn.Identity()
        self.scale = torch.nn.Parameter(torch.tensor(.25))
        self.calls = []

    def forward(self, parents, latent, faulty, radar, present, tags, context):
        out = latent * .5 + self.scale * radar + context
        self.calls.append((latent, tags.tolist(), out))
        return out


class NoDiffusionTest(unittest.TestCase):
    def setUp(self):
        self.parents = torch.tensor([[0, 0, 0, 0], [1, 0, 0, 0]])
        self.faulty = torch.zeros(2, 2)
        self.present = torch.tensor([False, False])
        self.radar = torch.ones(2, 2)
        self.context = torch.full((2, 2), .125)

    def sample(self, net, steps, seed=3, gradients=0, **kwargs):
        with patch.object(stage, "_frame_noise", side_effect=AssertionError), \
                patch.object(stage, "_h_start_steps", side_effect=AssertionError):
            return stage._sample(
                net, self.parents, self.faulty, self.present, self.radar, None, ["0", "1"],
                steps=steps, seed=seed, gradient_steps=gradients, prediction_type="x0",
                zero_latent=steps == 1, scene_maps=self.context, **kwargs)

    def test_direct_uses_context_and_no_noise(self):
        net = Network(False)
        result = self.sample(net, 1, gradients=1)
        self.assertEqual(len(net.calls), 1)
        self.assertEqual(net.calls[0][1], [999, 999])
        torch.testing.assert_close(net.calls[0][0], self.faulty)
        torch.testing.assert_close(result, torch.full_like(result, .375))
        torch.testing.assert_close(result, self.sample(net, 1, seed=20))

    def test_refinement_keeps_all_gradients_and_uses_only_last_prediction(self):
        net = Network(True)
        out = self.sample(net, 4, gradients=4)
        torch.testing.assert_close(net.calls[0][0], self.faulty)
        self.assertEqual([x[1] for x in net.calls], [[t, t] for t in (999, 666, 333, 0)])
        for previous, current in zip(net.calls, net.calls[1:]):
            torch.testing.assert_close(previous[2], current[0])
        torch.testing.assert_close(out, net.calls[-1][2])
        out.mean().backward()
        self.assertAlmostEqual(net.scale.grad.item(), 1 + .5 + .25 + .125)
        torch.testing.assert_close(out, self.sample(net, 4, seed=20))
        with self.assertRaises(ValueError):
            self.sample(net, 4, gradients=4, training_latent=torch.ones_like(out))

    def test_clean_target_can_change_mse_but_cannot_change_predictions(self):
        net = Network(True)
        conditioner = SimpleNamespace(prepare_fine_batch=None, scene_maps=lambda *_: self.context,
                                      occupied=lambda *_: self.present)
        rows = [dict(frame_id=str(i), fine_zyx=torch.zeros(1, 3)) for i in range(2)]

        def losses(target):
            prepared = (self.parents, self.parents, target, self.present, self.faulty, self.present,
                        self.radar, self.present, self.present)
            def decode(_, sites, codes):
                return SimpleNamespace(coordinates=sites, logits=codes[:, 0])
            with patch.object(stage, "decode_codes", decode), \
                    patch.object(stage, "_frame_noise", side_effect=AssertionError), \
                    patch.object(stage, "diffusion_to_lidar", lambda model, x: x):
                return stage._losses(
                    rows, None, net, None, torch.device("cpu"), latent_scale=1., rollout_steps=4,
                    gradient_steps=4, seed=1, generated_bce=True, deterministic_noise=False,
                    conditioner=conditioner, connected=True, prediction_type="x0", prepared=prepared)

        mse, wbce, _ = losses(self.faulty)
        other_mse, other_wbce, _ = losses(self.radar)
        self.assertNotEqual(float(mse.detach()), float(other_mse.detach()))
        torch.testing.assert_close(wbce, other_wbce)
        for a, b in zip(net.calls[:4], net.calls[4:]):
            torch.testing.assert_close(a[2], b[2])

    def test_two_cutoffs_same_scene_front_and_rear(self):
        collector = ViewCollector(.6)
        rows = [dict(frame_id=str(i), fine_zyx=torch.zeros(2, 3)) for i in range(2)]
        collector.collect(rows, torch.tensor([0, 0, 1, 1]), torch.tensor([.55, .7, .6, .5]),
                          torch.tensor([True, False, True, False]))
        self.assertEqual(collector.scene_counts({"0": "a", "1": "a"}), {"a": [4, 2, 2, 2, 1, 1]})
        with self.assertRaises(ValueError):
            collector.scene_counts({"0": "a"})
