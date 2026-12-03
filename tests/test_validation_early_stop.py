"""Validation patience is strict, finite, and stable across restarts."""

import unittest

from scripts.validation_early_stop import advance, halve_lr_on_plateau, restore


class ValidationEarlyStopTests(unittest.TestCase):
    def test_lr_halves_after_exactly_five_bad_epochs_and_resumes(self):
        class Optimizer:
            param_groups = [{"lr": 2e-4}, {"lr": 1e-4}]

        optimizer = Optimizer()
        state = restore(None, 15)
        for epoch in range(1, 7):
            state = advance(state, 1.0 if epoch == 1 else 1.1, epoch)
            changed = halve_lr_on_plateau(optimizer, state, 5)
            self.assertEqual(changed, epoch == 6)
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 1e-4)
        self.assertAlmostEqual(optimizer.param_groups[1]["lr"], 5e-5)

        # A resumed run retains both the bad-epoch count and optimizer LR.
        state = restore({"early_stop": state}, 15)
        for epoch in range(7, 12):
            state = advance(state, 1.1, epoch)
            changed = halve_lr_on_plateau(optimizer, state, 5)
            self.assertEqual(changed, epoch == 11)
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 5e-5)

        state = advance(state, 0.9, 12)
        self.assertFalse(halve_lr_on_plateau(optimizer, state, 5))
        self.assertEqual(state["bad_epochs"], 0)
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 5e-5)

    def test_lr_scheduler_disabled_and_invalid_patience(self):
        class Optimizer:
            param_groups = [{"lr": 2e-4}]

        optimizer = Optimizer()
        state = advance(restore(None, 0), 1.0, 1)
        state = advance(state, 1.1, 2)
        self.assertFalse(halve_lr_on_plateau(optimizer, state, 0))
        self.assertEqual(optimizer.param_groups[0]["lr"], 2e-4)
        with self.assertRaises(ValueError):
            halve_lr_on_plateau(optimizer, state, -1)

    def test_stops_after_consecutive_nonimprovements(self):
        state = restore(None, 3)
        for epoch, loss in enumerate((2.0, 1.0, 1.0, 1.1), 1):
            state = advance(state, loss, epoch)
        self.assertEqual(state["bad_epochs"], 2)
        state = advance(state, 1.2, 5)
        self.assertTrue(state["stopped"])
        self.assertEqual(state["best_epoch"], 2)

    def test_improvement_resets_patience_and_resume_preserves_it(self):
        state = restore(None, 2)
        for epoch, loss in enumerate((1.0, 1.1, 0.9, 0.9), 1):
            state = advance(state, loss, epoch)
        state = restore({"early_stop": state}, 2)
        self.assertEqual(state["bad_epochs"], 1)
        self.assertTrue(advance(state, 1.0, 5)["stopped"])
        with self.assertRaises(ValueError):
            restore({"early_stop": state}, 15)

    def test_disabled_never_stops_and_nonfinite_loss_fails(self):
        state = restore(None, 0)
        for epoch in range(1, 20):
            state = advance(state, 1.0, epoch)
        self.assertFalse(state["stopped"])
        with self.assertRaises(ValueError):
            advance(state, float("nan"), 20)


if __name__ == "__main__":
    unittest.main()
