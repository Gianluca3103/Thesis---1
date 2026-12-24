"""Verify the zero and Gaussian inputs to the occupancy-only AURA ablations."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from scripts import train_stage2_minkowski_completion as stage
from models.radar_lidar_stage2.radar_ground_targets import RadarReconstruction


class Inputs:
    def prepare_fine_batch(self, rows, autoencoder, device, training_target):
        if training_target:
            raise AssertionError("Occupancy-only training must not encode a clean target")
        sites = torch.tensor([[0, x, 1, 1] for x in range(4)])
        observed = torch.tensor([False, False, False, True])
        faulty = torch.zeros(4, 256)
        radar = torch.ones_like(faulty)
        return sites, sites, None, None, faulty, observed, radar, None, observed

    def occupied(self, rows, fine, device, name):
        return rows[0][name]


class Model(torch.nn.Module):
    diffusion_channels = 128

    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.tensor([.2, -.4, .7, .3]))
        self.latent_expander = torch.nn.Linear(128, 256, bias=False)
        torch.nn.init.eye_(self.latent_expander.weight)
        self.calls = []

    def forward(self, parents, latent, faulty, radar, present, time):
        self.calls.append((latent, time))
        return latent + self.bias[:, None] * radar[:, :128]


class OccupancyOnlyTest(unittest.TestCase):
    def setUp(self):
        self.model = Model()
        self.decoder = torch.nn.Linear(256, 1, bias=False).requires_grad_(False)
        torch.nn.init.eye_(self.decoder.weight)
        self.rows = [dict(frame_id="a", fine_zyx=torch.zeros(4, 3),
                          radar_target_xyz=torch.tensor([True, False, False, True]),
                          full_clean_xyz=torch.tensor([True, True, False, True]))]
        self.inputs = Inputs()

    @staticmethod
    def decode(decoder, sites, codes):
        return SimpleNamespace(coordinates=sites, logits=decoder(codes).flatten())

    def check_calls(self, count):
        self.assertEqual(len(self.model.calls), count)
        for latent, time in self.model.calls:
            torch.testing.assert_close(latent, torch.zeros(4, 128))
            self.assertEqual(time.tolist(), [999])

    def test_one_pass_wbce_through_frozen_decoder(self):
        with patch.object(stage, "decode_codes", self.decode), \
                patch.object(stage, "_diffusion_regression", side_effect=AssertionError), \
                patch("torch.randn", side_effect=AssertionError):
            mse, loss, _ = stage._losses(
                self.rows, self.decoder, self.model, None, torch.device("cpu"),
                latent_scale=1., rollout_steps=1, gradient_steps=1, seed=3,
                generated_bce=True, deterministic_noise=False, conditioner=self.inputs,
                zero_latent=True, prediction_type="x0", remove_ground=True, occupied_weight=3.5)
        self.check_calls(1)
        self.assertEqual(mse.item(), 0.)
        # Occupied, ground only, empty. The fourth site was already measured.
        expected = F.binary_cross_entropy_with_logits(
            self.model.bias[:3], torch.tensor([1., 0., 0.]), pos_weight=torch.tensor(3.5))
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertIsNone(self.decoder.weight.grad)
        self.assertGreater(self.model.latent_expander.weight.grad.abs().sum().item(), 0.)
        self.assertLess(self.model.bias.grad[0].item(), 0.)
        self.assertGreater(self.model.bias.grad[1].item(), 0.)
        self.assertEqual(self.model.bias.grad[3].item(), 0.)

    def test_all_metrics_use_zero_input_and_ignore_seed(self):
        args = SimpleNamespace(architecture="test", latent_scale=1., validation_steps=1,
                               zero_latent=True, prediction_type="x0", exact_in_gate_only=True,
                               ground_reconstruction=RadarReconstruction.ablation("B"))
        with patch.object(stage, "decode_codes", self.decode), patch("torch.randn", side_effect=AssertionError):
            for args.seed, split in [(10, "val"), (11, "test")]:
                result = stage._evaluate(
                    [self.rows], self.decoder, self.model, None, torch.device("cpu"), args,
                    threshold=.5, split=split, conditioner=self.inputs, include_bce=split == "val")
                self.assertEqual(result["missing_cell_additions"]["iou"], .5)
                self.assertNotIn("x0_mse", result)
        self.check_calls(2)

    def test_gaussian_pass_matches_weighted_c_occupancy_gradient(self):
        device = torch.device("cpu")
        kwargs = dict(latent_scale=1., rollout_steps=1, gradient_steps=1, seed=3,
                      generated_bce=True, deterministic_noise=False, conditioner=self.inputs,
                      prediction_type="x0", remove_ground=True, occupied_weight=3.5, x0_clip=8.)
        # C has a separate clean-latent MSE pass. Compare just its occupancy derivative.
        prepared = list(self.inputs.prepare_fine_batch(self.rows, self.decoder, device, False))
        prepared[2] = torch.ones(4, 256)
        prepared[3] = prepared[7] = self.rows[0]["radar_target_xyz"]
        self.model.latent_compressor = torch.nn.Linear(256, 128, bias=False)
        with patch.object(stage, "decode_codes", self.decode):
            _, reference, _ = stage._losses(
                self.rows, self.decoder, self.model, torch.linspace(.999, .001, 1000), device,
                forward_timestep=999, prepared=prepared, **kwargs)
            self.assertEqual(len(self.model.calls), 2)
            expected_noise, _ = self.model.calls[-1]
            params = (self.model.bias, self.model.latent_expander.weight)
            expected_gradients = torch.autograd.grad(reference, params)
            self.model.calls.clear()
            with patch.object(stage, "_diffusion_regression", side_effect=AssertionError), \
                    patch("torch.linspace", side_effect=AssertionError):
                mse, loss, _ = stage._losses(self.rows, self.decoder, self.model, None, device,
                                             occupancy_only=True, **kwargs)
        self.assertEqual(len(self.model.calls), 1)
        noise, time = self.model.calls[0]
        self.assertEqual(time.tolist(), [999])
        self.assertEqual(noise.shape, (4, 128))
        self.assertGreater(noise.std().item(), .5)
        torch.testing.assert_close(noise, expected_noise)
        self.assertEqual(mse.item(), 0.)
        torch.testing.assert_close(loss, reference)
        torch.testing.assert_close(torch.autograd.grad(loss, params), expected_gradients)

    def test_g_reuses_frame_noise_for_metrics_and_changes_it_with_seed(self):
        args = SimpleNamespace(architecture="test", latent_scale=1., validation_steps=1,
                               occupancy_only=True, zero_latent=False, prediction_type="x0",
                               exact_in_gate_only=True, ground_reconstruction=RadarReconstruction.ablation("B"))
        with patch.object(stage, "decode_codes", self.decode):
            for args.seed, split in [(10, "val"), (10, "test"), (11, "val")]:
                result = stage._evaluate(
                    [self.rows], self.decoder, self.model, None, torch.device("cpu"), args,
                    threshold=.5, split=split, conditioner=self.inputs, include_bce=split == "val")
                self.assertNotIn("x0_mse", result)
        first, second, third = self.model.calls
        torch.testing.assert_close(first[0], second[0])
        self.assertFalse(torch.equal(first[0], third[0]))
