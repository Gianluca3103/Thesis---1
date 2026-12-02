"""Validation patience is strict, finite, and stable across restarts."""

import unittest

from scripts.validation_early_stop import advance, restore


class ValidationEarlyStopTests(unittest.TestCase):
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
