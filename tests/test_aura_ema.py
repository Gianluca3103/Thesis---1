import unittest
from unittest.mock import patch

import torch

from HDD_Model.train import selected_checkpoint, track_ema


class AURAEMATest(unittest.TestCase):
    def test_update_after_optimizer_step_and_resume(self):
        def network(device):
            return torch.nn.Linear(1, 1, bias=False, device=device)

        model = network("cpu")
        model.weight.data.fill_(2.)
        optimizer = torch.optim.SGD(model.parameters(), lr=1.)
        with patch("HDD_Model.train.new_denoiser", side_effect=network):
            ema = track_ema(model, optimizer, "cpu", .75)
            self.assertFalse(ema.weight.requires_grad)
            self.assertEqual(ema.weight.item(), 2.)
            model.weight.grad = torch.full_like(model.weight, 4.)
            optimizer.step()
            self.assertEqual(model.weight.item(), -2.)
            self.assertEqual(ema.weight.item(), 1.)
            restored = network("cpu")
            resumed = torch.optim.SGD(restored.parameters(), lr=1.)
            averaged = track_ema(restored, resumed, "cpu", .75)
            restored.load_state_dict(model.state_dict())
            resumed.load_state_dict(optimizer.state_dict())
            averaged.load_state_dict(ema.state_dict())
            restored.weight.grad = torch.ones_like(restored.weight)
            resumed.step()
            self.assertEqual(averaged.weight.item(), 0.)

    def test_selection_uses_average_and_preserves_resume_state(self):
        last = {"model": "raw", "ema_model": "average", "optimizer": {}, "epoch": 5}
        self.assertEqual(selected_checkpoint(last),
                         {"model": "average", "weights": "ema", "epoch": 5})
        self.assertEqual(last["model"], "raw")
        self.assertIn("optimizer", last)
        regular = {"model": "raw", "optimizer": {}}
        self.assertIs(selected_checkpoint(regular), regular)
