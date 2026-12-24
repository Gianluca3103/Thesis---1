import math
import unittest

import torch
import torch.nn.functional as F

from HDD_Model.occupancy_diagnostics import TransferredThreshold
from HDD_Model.train import validation_bce
from scripts.train_stage2_minkowski_completion import _occupancy_bce


class OccupiedWeightTest(unittest.TestCase):
    def test_denominator_and_gradients(self):
        x = torch.zeros(4, requires_grad=True)
        y = torch.tensor([True, False, False, False])
        loss = _occupancy_bce(x, y, 3.5, "mean")
        self.assertAlmostEqual(loss.item(), 6.5 * math.log(2) / 4, places=6)
        loss.backward()
        torch.testing.assert_close(x.grad, torch.tensor([-.4375, .125, .125, .125]))

    def test_microbatch_and_plain_baseline(self):
        x = torch.tensor([-12., 1., 0., 4., 25.])
        y = torch.tensor([True, False, False, True, True])
        self.assertTrue(torch.equal(_occupancy_bce(x, y, 1., "mean"),
                                    F.binary_cross_entropy_with_logits(x, y.float())))
        parts = sum(_occupancy_bce(a, b, 3.5, "sum") for a, b in zip(x.split(2), y.split(2)))
        torch.testing.assert_close(parts / len(x), _occupancy_bce(x, y, 3.5, "mean"))

    def test_validation_retains_plain_bce(self):
        report = dict(validation_occupied_voxels=2, validation_empty_voxels=8,
                      validation_occupied_bce=2., validation_empty_bce=.125,
                      validation_generated_bce=.5)
        self.assertAlmostEqual(validation_bce(report, 3.5), 1.5)
        self.assertEqual(validation_bce(report, 1.), .5)
        report.update(validation_occupied_voxels=0, validation_occupied_bce=None,
                      validation_generated_bce=.125)
        self.assertEqual(validation_bce(report, 3.5), .125)

    def test_test_data_cannot_choose_threshold(self):
        scores = TransferredThreshold(.25, "cpu")
        scores(torch.tensor([.25, .75]), torch.tensor([True, True]))
        scores(torch.tensor([.35, .1]), torch.tensor([False, True]))
        result = scores.summarize({"missing_cell_additions": {
            "exact_tp": 1, "predicted": 1, "eligible_target": 3}})
        self.assertEqual(result["fixed"]["iou"], 1 / 3)
        self.assertEqual(result["validation_selected"]["threshold"], .25)
        self.assertEqual(result["validation_selected"]["iou"], .5)
        self.assertEqual(result["validation_selected"]["fp"], 1)


if __name__ == "__main__":
    unittest.main()
