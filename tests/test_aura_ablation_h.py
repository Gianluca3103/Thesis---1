"""CPU checks for the shared AURA H prediction, per-view starts and supervision."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from models.radar_lidar_stage2.radar_ground_targets import RadarReconstruction
from models.radar_lidar_stage2.sparse_residual import cosine_alpha_bars
from scripts import train_stage2_minkowski_completion as stage


class Denoiser(torch.nn.Module):
    diffusion_channels = 128

    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.tensor(.1))
        self.latent_compressor = torch.nn.Linear(256, 128, bias=False).requires_grad_(False)
        self.latent_expander = torch.nn.Linear(128, 256, bias=False)
        torch.nn.init.eye_(self.latent_expander.weight)
        torch.nn.init.eye_(self.latent_compressor.weight)
        self.calls = []

    def forward(self, parents, latent, faulty, radar, present, time):
        prediction = latent * .5 + self.bias * radar[:, :128]
        self.calls.append((latent, time.tolist(), prediction))
        return prediction


class ConnectedTest(unittest.TestCase):
    def setUp(self):
        self.model = Denoiser()
        self.decoder = torch.nn.Linear(256, 1, bias=False).requires_grad_(False)
        torch.nn.init.eye_(self.decoder.weight)
        self.sites = torch.tensor([[i // 2, i, 1, 1] for i in range(4)])
        self.observed = torch.tensor([False, False, False, True])
        self.present = torch.tensor([True, False, False, True])
        self.target = self.present[:, None].float().expand(-1, 256)
        self.faulty = torch.zeros_like(self.target)
        self.radar = torch.ones_like(self.target)
        self.alpha = cosine_alpha_bars()
        self.rows = [dict(frame_id=name, fine_zyx=torch.zeros(2, 3), radar_target_xyz=None)
                     for name in ("a", "b")]
        self.decoded = []

    def decode(self, decoder, sites, codes):
        self.decoded.append(codes)
        return SimpleNamespace(coordinates=sites, logits=decoder(codes).flatten())

    def prepare_fine_batch(self, rows, autoencoder, device, training_target):
        return (self.sites, self.sites, self.target if training_target else None,
                self.present if training_target else None, self.faulty, self.observed,
                self.radar, self.present if training_target else None, self.observed)

    def clean_cells(self, rows, device):
        self.assertEqual(len(self.model.calls), 4)
        self.assertEqual(len(self.decoded), 1)
        return self.sites[self.present]

    def occupied(self, rows, fine, device, name):
        self.assertEqual(name, "full_clean_xyz")
        return torch.tensor([True, True, False, True])

    def test_seeded_mixture(self):
        frames = list(range(1000))
        times = stage._h_start_steps(frames, 3103)
        self.assertEqual(times, stage._h_start_steps(frames[::-1], 3103)[::-1])
        self.assertNotEqual(times, stage._h_start_steps(frames, 3104))
        self.assertTrue(all(700 <= t <= 999 for t in times))
        self.assertTrue(400 < times.count(999) < 600)

    def test_mixed_starts_match_individual_ddim_trajectories(self):
        args = (self.model, self.sites, self.faulty, self.observed, self.radar, self.alpha, ["a", "b"])
        kwargs = dict(steps=4, seed=3, prediction_type="x0", x0_clip=8.)
        stage._sample(*args, **kwargs, gradient_steps=0)
        pure = self.model.calls[:]
        self.model.calls.clear()
        with patch.object(stage, "_h_start_steps", return_value=[700, 999]):
            stage._sample(*args, **kwargs, gradient_steps=4, training_latent=self.target)
        calls = self.model.calls
        self.assertEqual([x[1] for x in calls], [[700, 999], [467, 666], [233, 333], [0, 0]])
        for actual, ref in zip(calls, pure):
            torch.testing.assert_close(actual[0][2:], ref[0][2:])
        a = self.alpha[700]
        xt = a.sqrt() * self.target[:2, :128] + (1 - a).sqrt() * pure[0][0][:2]
        for (latent, time, pred), next_call in zip(calls, calls[1:]):
            torch.testing.assert_close(latent[:2], xt)
            a, b = self.alpha[time[0]], self.alpha[next_call[1][0]]
            eps = (xt - a.sqrt() * pred[:2]) / (1 - a).sqrt()
            xt = b.sqrt() * pred[:2] + (1 - b).sqrt() * eps
        torch.testing.assert_close(calls[-1][0][:2], xt)

    def test_two_losses_share_the_final_prediction_and_all_four_gradients(self):
        expanded = []
        self.model.latent_expander.register_forward_hook(lambda m, x, y: expanded.append(y))
        with patch.object(stage, "decode_codes", self.decode), \
                patch.object(stage, "_diffusion_regression", side_effect=AssertionError):
            mse, wbce, _ = stage._losses(
                self.rows, self.decoder, self.model, self.alpha, torch.device("cpu"),
                latent_scale=1., rollout_steps=4, gradient_steps=4, connected=True,
                forward_min_timestep=700, seed=3, generated_bce=True, deterministic_noise=False,
                conditioner=self, prediction_type="x0", remove_ground=True, occupied_weight=3.5)
        self.assertEqual(len(self.model.calls), 4)
        self.assertEqual(len(expanded), 1)
        torch.testing.assert_close(expanded[0], self.decoded[0])
        torch.testing.assert_close(mse, F.mse_loss(expanded[0], self.target))
        torch.testing.assert_close(wbce, F.binary_cross_entropy_with_logits(
            expanded[0][:3, 0], self.present[:3].float(), pos_weight=torch.tensor(3.5)))
        for loss in (mse, wbce):
            grads = torch.autograd.grad(loss, [c[2] for c in self.model.calls], retain_graph=True)
            self.assertTrue(all(g.norm() > 0 for g in grads))
        (mse + wbce).backward()
        self.assertIsNone(self.decoder.weight.grad)
        self.assertIsNone(self.model.latent_compressor.weight.grad)
        self.assertGreater(self.model.latent_expander.weight.grad.norm(), 0.)

    def test_context_e_averages_clean_estimates_and_only_decodes_the_last(self):
        self.model.supervise_each_x0 = True
        with patch.object(stage, "decode_codes", self.decode):
            mse, wbce, detail = stage._losses(
                self.rows, self.decoder, self.model, self.alpha, torch.device("cpu"),
                latent_scale=1., rollout_steps=4, gradient_steps=4, connected=True,
                forward_min_timestep=700, seed=3, generated_bce=True, deterministic_noise=False,
                conditioner=self, prediction_type="x0", remove_ground=True, occupied_weight=3.5)
        self.assertEqual(len(self.model.calls), 4)
        self.assertEqual(len(self.decoded), 1)
        codes = [self.model.latent_expander(call[2].clamp(-2, 2)) for call in self.model.calls]
        errors = torch.stack([F.mse_loss(code, self.target) for code in codes])
        torch.testing.assert_close(detail["x0_mse_steps"], errors.detach())
        self.assertFalse(detail["x0_mse_steps"].requires_grad)
        torch.testing.assert_close(mse, errors.mean())
        torch.testing.assert_close(self.decoded[0], codes[-1])
        torch.testing.assert_close(wbce, F.binary_cross_entropy_with_logits(
            codes[-1][:3, 0], self.present[:3].float(), pos_weight=torch.tensor(3.5)))
        # Verify direct as well as recurrent gradient paths against an explicit loss.
        outputs = [c[2] for c in self.model.calls] + [self.model.latent_expander.weight]
        actual = torch.autograd.grad(mse, outputs, retain_graph=True)
        expected = torch.autograd.grad(errors.mean(), outputs)
        for got, want in zip(actual, expected):
            torch.testing.assert_close(got, want)

    def test_context_e_uneven_microbatches_and_checkpointing(self):
        estimates = [torch.randn(4, 128, requires_grad=True) for _ in range(4)]
        expand = self.model.latent_expander
        full = stage._per_step_mse(self.model, estimates[:3], expand(estimates[3]), self.target)
        parts = []
        for sl in (slice(0, 1), slice(1, 4)):
            parts.append(stage._per_step_mse(
                self.model, [x[sl] for x in estimates[:3]], expand(estimates[-1][sl]), self.target[sl],
                batch_counts=(4, 3, 0, 0), activation_checkpoint=True))
        combined = sum(parts)
        torch.testing.assert_close(combined, full)
        parameters = [*estimates, expand.weight]
        for got, want in zip(torch.autograd.grad(combined.mean(), parameters),
                             torch.autograd.grad(full.mean(), parameters)):
            torch.testing.assert_close(got, want)

    def test_context_e_validation_preserves_context_c_scores(self):
        args = SimpleNamespace(architecture="test", latent_scale=1., validation_steps=4,
                               connected=True, prediction_type="x0", exact_in_gate_only=True,
                               seed=3, ground_reconstruction=RadarReconstruction.ablation("B"))
        results = []
        for supervise in (False, True):
            self.model.supervise_each_x0 = supervise
            self.model.calls.clear()
            self.decoded.clear()
            with patch.object(stage, "decode_codes", self.decode), \
                    patch.object(stage, "_clean_target_codes", return_value=(self.target, self.present)), \
                    patch.object(stage, "_h_start_steps", side_effect=AssertionError):
                results.append(stage._evaluate(
                    [self.rows], self.decoder, self.model, self.alpha, torch.device("cpu"), args,
                    threshold=.5, split="val", conditioner=self, include_bce=True, include_forward_mse=True))
        original, modified = results
        self.assertNotIn("x0_mse_steps", original)
        self.assertEqual(len(modified["x0_mse_steps"]), 4)
        self.assertAlmostEqual(modified["x0_mse_steps"][-1], original["x0_mse"])
        self.assertAlmostEqual(modified["x0_mse"], sum(modified["x0_mse_steps"]) / 4)
        self.assertEqual(modified["validation_generated_bce"], original["validation_generated_bce"])
        self.assertEqual(modified["missing_cell_additions"], original["missing_cell_additions"])

    def test_validation_scores_pure_noise_before_reading_target(self):
        args = SimpleNamespace(architecture="test", latent_scale=1., validation_steps=4,
                               connected=True, prediction_type="x0", exact_in_gate_only=True,
                               seed=3, ground_reconstruction=RadarReconstruction.ablation("B"))
        with patch.object(stage, "decode_codes", self.decode), \
                patch.object(stage, "_clean_target_codes", return_value=(self.target, self.present)), \
                patch.object(stage, "_h_start_steps", side_effect=AssertionError), \
                patch.object(stage, "_losses", side_effect=AssertionError):
            result = stage._evaluate(
                [self.rows], self.decoder, self.model, self.alpha, torch.device("cpu"), args,
                threshold=.5, split="val", conditioner=self, include_bce=True, include_forward_mse=True)
        self.assertEqual([x[1] for x in self.model.calls], [[t, t] for t in (999, 666, 333, 0)])
        self.assertEqual(result["forward_frames"], 2)
        self.assertAlmostEqual(result["x0_mse"], F.mse_loss(self.decoded[0], self.target).item())
