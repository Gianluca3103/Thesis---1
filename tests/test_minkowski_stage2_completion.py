"""CPU checks for target-free Stage II sites and calibrated selection."""

import unittest
from unittest.mock import patch

import torch

from models.radar_lidar_stage2.minkowski_completion import (
    gather_codes, gather_logits, radar_anchor_features, radar_parent_sites,
    voxelize_bxyz)
from scripts.train_stage2_minkowski_completion import _losses, _prepare, _sample, _select_threshold


class MinkowskiCompletionSitesTest(unittest.TestCase):
    def test_gate_alone_creates_parent_sites(self):
        fine, parents = radar_parent_sites(
            [torch.tensor([[1, 2, 3], [1, 2, 4]]),
             torch.tensor([[3, 8, 9]])], torch.device("cpu"))
        self.assertEqual(fine.tolist(), [[0, 3, 2, 1], [0, 4, 2, 1],
                                         [1, 9, 8, 3]])
        self.assertEqual(parents.tolist(), [[0, 2, 2, 0], [0, 4, 2, 0],
                                            [1, 8, 8, 2]])
        # The absent clean block still has a radar-derived query site.
        codes, found = gather_codes(
            torch.tensor([[0, 2, 2, 0]]), torch.ones((1, 64)), parents)
        self.assertEqual(found.tolist(), [True, False, False])
        self.assertEqual(float(codes[1:].abs().sum()), 0)

    def test_decoder_logits_cover_all_gate_cells_and_backpropagate(self):
        gate = torch.tensor([[0, 3, 2, 1], [0, 4, 2, 1]])
        logits = torch.tensor([0.2, -0.4, 0.7], requires_grad=True)
        sites = torch.tensor([[0, 4, 2, 1], [0, 0, 0, 0], [0, 3, 2, 1]])
        aligned = gather_logits(sites, logits, gate)
        self.assertTrue(torch.allclose(aligned, torch.tensor([0.7, 0.2])))
        aligned.sum().backward()
        self.assertEqual(logits.grad.tolist(), [1.0, 0.0, 1.0])
        with self.assertRaises(RuntimeError):
            gather_logits(sites[:1], logits[:1], gate)

    def test_radar_features_interpolate_to_generated_sites(self):
        parents = torch.tensor([[0, 2, 2, 0], [1, 8, 8, 2]])
        features = radar_anchor_features(
            parents, [(torch.tensor([[0.6, -15.4, -1.625]]),
                       torch.ones((1, 768))),
                      (torch.empty((0, 3)), torch.empty((0, 768)))])
        self.assertEqual(features.shape, (2, 768))
        self.assertTrue(torch.allclose(features[0], torch.ones(768)))
        self.assertEqual(float(features[1].abs().sum()), 0.0)

    def test_outside_lidar_points_do_not_enter_stage2_grid(self):
        xyz = torch.tensor([[1.0, -15.0, -1.0], [100.0, 0.0, 0.0]])
        cells = voxelize_bxyz(xyz, torch.tensor([0, 0]))
        self.assertEqual(cells.tolist(), [[0, 5, 5, 4]])

    def test_full_scene_threshold_can_choose_no_additions(self):
        def bins(tp, base_pred, target, positives, negatives):
            all_hist = torch.zeros(1001, dtype=torch.long)
            true_hist = torch.zeros(1001, dtype=torch.long)
            all_hist[500] = positives + negatives
            true_hist[500] = positives
            return {"all": all_hist, "true": true_hist,
                    "baseline_tp": tp, "baseline_predicted": base_pred,
                    "target": target, "frames": 1}
        result = _select_threshold({
            "calibration": bins(8, 8, 10, 0, 10),
            "heldout": bins(7, 7, 10, 1, 10)})
        self.assertEqual(result["threshold"], 1.001)
        self.assertEqual(result["groups"]["heldout"]["added"], 0)

    def test_noise_start_uses_frame_seed_and_no_clean_input(self):
        class FixedEpsilon(torch.nn.Module):
            def forward(self, parents, noisy, faulty, radar, present, timestep):
                self.asserted = (parents.shape, faulty.shape, radar.shape,
                                 present.shape, timestep.shape)
                return torch.zeros_like(noisy)

        model = FixedEpsilon()
        parents = torch.tensor([[0, 2, 2, 0], [1, 8, 8, 2]])
        faulty = torch.zeros((2, 64))
        present = torch.zeros(2, dtype=torch.bool)
        radar = torch.zeros((2, 768))
        alpha = torch.linspace(0.999, 0.001, 1000)
        first = _sample(model, parents, faulty, present, radar, alpha,
                        ["00001", "00002"], steps=4, seed=3103,
                        gradient_steps=0)
        second = _sample(model, parents, faulty, present, radar, alpha,
                         ["00001", "00002"], steps=4, seed=3103,
                         gradient_steps=0)
        self.assertTrue(torch.equal(first, second))
        self.assertEqual(model.asserted, ((2, 4), (2, 64), (2, 768),
                                          (2,), (2,)))

    def test_rollout_checkpoint_preserves_values_and_gradients(self):
        class TinyDenoiser(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(0.02))
                self.calls = 0

            def forward(self, parents, noisy, faulty, radar, present, timestep):
                self.calls += 1
                return self.weight * noisy

        parents = torch.tensor([[0, 0, 0, 0], [0, 2, 0, 0]])
        faulty = torch.zeros((2, 3))
        present = torch.zeros(2, dtype=torch.bool)
        radar = torch.zeros((2, 4))
        alpha = torch.linspace(0.9, 0.5, 1000)
        results = []
        for enabled in (False, True):
            model = TinyDenoiser()
            decoded = _sample(model, parents, faulty, present, radar, alpha,
                              ["00001"], steps=4, seed=3103,
                              gradient_steps=2,
                              activation_checkpoint=enabled)
            decoded.square().mean().backward()
            results.append((decoded.detach(), model.weight.grad.detach(),
                            model.calls))
        self.assertTrue(torch.allclose(results[0][0], results[1][0]))
        self.assertTrue(torch.allclose(results[0][1], results[1][1]))
        self.assertGreater(results[1][2], results[0][2])

    def test_x0_rollout_uses_clean_prediction_and_recovers_noise(self):
        class CleanDenoiser(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(0.1))
                self.inputs = []

            def forward(self, parents, noisy, faulty, radar, present, timestep):
                self.inputs.append((noisy.detach().clone(), int(timestep[0]), torch.is_grad_enabled()))
                return 0.25 + self.weight * noisy

        model = CleanDenoiser()
        parents = torch.tensor([[0, 0, 0, 0], [0, 2, 0, 0]])
        faulty = torch.zeros((2, 3))
        present = torch.zeros(2, dtype=torch.bool)
        radar = torch.zeros((2, 4))
        alpha = torch.linspace(0.999, 0.001, 1000)
        decoded = _sample(model, parents, faulty, present, radar, alpha,
                          ["00001"], steps=4, seed=3103, gradient_steps=2,
                          prediction_type="x0")
        self.assertEqual([grad_enabled for _, _, grad_enabled in model.inputs],
                         [False, False, True, True])
        for (noisy, timestep, _), (next_noisy, next_step, _) in zip(model.inputs, model.inputs[1:]):
            clean = (0.25 + model.weight.detach() * noisy).clamp(-2, 2)
            recovered_noise = (noisy - alpha[timestep].sqrt() * clean) / (1 - alpha[timestep]).sqrt()
            expected = alpha[next_step].sqrt() * clean + (1 - alpha[next_step]).sqrt() * recovered_noise
            torch.testing.assert_close(next_noisy, expected)
        torch.testing.assert_close(decoded.detach(), 0.25 + model.weight.detach() * model.inputs[-1][0])
        decoded.square().mean().backward()
        self.assertGreater(float(model.weight.grad.abs()), 0)

    def test_x0_mse_supervises_the_normalized_clean_latent(self):
        sites = torch.tensor([[0, 0, 0, 0]])
        target = torch.tensor([[2.0, -4.0]])
        present = torch.ones(1, dtype=torch.bool)
        prepared = (sites, sites, target, present, torch.zeros_like(target), present,
                    torch.zeros((1, 4)), present, ~present)
        model = lambda *inputs: target / 4
        args = {"latent_scale": 4.0, "rollout_steps": 4, "gradient_steps": 0,
                "seed": 3103, "generated_bce": False, "deterministic_noise": True}
        with patch("scripts.train_stage2_minkowski_completion._prepare", return_value=prepared):
            x0_mse, _, _ = _losses([{"frame_id": "00001"}], None, model,
                                   torch.linspace(0.999, 0.001, 1000), torch.device("cpu"),
                                   **args, prediction_type="x0")
            epsilon_mse, _, _ = _losses([{"frame_id": "00001"}], None, model,
                                        torch.linspace(0.999, 0.001, 1000), torch.device("cpu"), **args)
        self.assertEqual(float(x0_mse), 0.0)
        self.assertGreater(float(epsilon_mse), 0.0)

    def test_high_noise_forward_timesteps(self):
        rows = [{"frame_id": str(i)} for i in range(32)]
        sites = torch.zeros((len(rows), 4), dtype=torch.long)
        sites[:, 0] = torch.arange(len(rows))
        target = torch.ones(len(rows), 2)
        present = torch.ones(len(rows), dtype=torch.bool)
        prepared = (sites, sites, target, present, target, present, target, present, ~present)
        draws = []

        def model(*inputs):
            draws.append(inputs[-1])
            return target

        def forward(**options):
            _losses(rows, None, model, torch.linspace(.999, .001, 1000), torch.device("cpu"),
                    latent_scale=1., rollout_steps=1, gradient_steps=0, seed=3103,
                    generated_bce=False, deterministic_noise=True, prediction_type="x0",
                    prepared=prepared, **options)

        with patch("torch.randint", wraps=torch.randint) as sample:
            forward(forward_min_timestep=700)
            self.assertEqual(sample.call_args.args, (700, 1000, (len(rows),)))
            forward(forward_min_timestep=700)
            self.assertTrue(torch.equal(draws[0], draws[1]))
            forward()
            self.assertEqual(sample.call_args.args[:2], (0, 1000))
            forward(forward_timestep=999)
            self.assertTrue(torch.all(draws[-1] == 999))
        with self.assertRaises(ValueError):
            forward(forward_min_timestep=700, forward_timestep=999)

    def test_divisor_one_preserves_decoder_range_during_rollout(self):
        parents = torch.zeros((1, 4), dtype=torch.long)
        faulty = torch.zeros((1, 3))
        present = torch.zeros(1, dtype=torch.bool)
        radar = torch.zeros((1, 4))
        alpha = torch.linspace(0.999, 0.001, 1000)
        decoder_codes = torch.tensor([[-12.0, 3.0, 12.0]])

        def standard_model(*_):
            return decoder_codes / 4

        def divisor_one_model(*_):
            return decoder_codes

        args = dict(steps=8, seed=3103, gradient_steps=0, prediction_type="x0")
        standard = _sample(standard_model, parents, faulty, present, radar,
                           alpha, ["00001"], **args)
        divisor_one = _sample(divisor_one_model, parents, faulty, present, radar,
                              alpha, ["00001"], **args, x0_clip=8.0)
        torch.testing.assert_close(standard * 4, divisor_one)
        torch.testing.assert_close(divisor_one, torch.tensor([[-8.0, 3.0, 8.0]]))

    def test_inference_condition_does_not_read_clean_lidar(self):
        class FakeEncoder:
            def encode(self, occupied):
                latent = occupied.clone()
                latent[:, 1:] = (latent[:, 1:] // 2) * 2
                return type("Encoded", (), {
                    "C": latent, "F": torch.ones((len(latent), 64))})()

        row = {"fine_zyx": torch.tensor([[1, 2, 3]]),
               "faulty_xyz": torch.tensor([[0.7, -15.5, -1.6]]),
               "full_clean_xyz": object(),
               "learned_radar_xyz": torch.tensor([[0.7, -15.5, -1.6]]),
               "learned_radar_features": torch.ones((1, 768))}
        prepared = _prepare([row], FakeEncoder(), torch.device("cpu"),
                            training_target=False)
        self.assertIsNone(prepared[2])
        self.assertIsNone(prepared[7])
        self.assertEqual(prepared[1].tolist(), [[0, 2, 2, 0]])

    def test_structural_inference_does_not_use_clean_target_encoder(self):
        class NoCleanEncoder:
            def encode(self, occupied):
                raise AssertionError("Inference tried to encode clean LiDAR")

        class FakeConditioner:
            def __call__(self, rows, parents, faulty_xyz):
                self.asserted = faulty_xyz[0].shape
                return (torch.ones((len(parents), 768)),
                        torch.ones((len(parents), 64)),
                        torch.ones(len(parents), dtype=torch.bool))

        row = {"fine_zyx": torch.tensor([[1, 2, 3]]),
               "faulty_xyz": torch.tensor([[0.7, -15.5, -1.6]]),
               "full_clean_xyz": object()}
        conditioner = FakeConditioner()
        prepared = _prepare([row], NoCleanEncoder(), torch.device("cpu"),
                            training_target=False, conditioner=conditioner)
        self.assertEqual(conditioner.asserted, (1, 3))
        self.assertIsNone(prepared[2])
        self.assertIsNone(prepared[7])
        self.assertEqual(prepared[6].shape, (1, 768))


if __name__ == "__main__":
    unittest.main()
