import unittest

import numpy as np
import torch

from HDD_Model.audit_context_e import crosscheck, gradient_groups
from HDD_Model.audit_e_steps import GRID, score_steps, transitions, validation_cutoff
from HDD_Model.occupancy_diagnostics import threshold_curve


class ContextEAuditTests(unittest.TestCase):
    def test_histogram_matches_reference_with_ties(self):
        positive = np.array([0, .002, .527, .527, .97, 1], np.float32)
        negative = np.array([0, .001, .2, .4, .526, .527, .9, .92, .95, 1], np.float32)
        hist = np.stack([np.bincount(np.searchsorted(GRID, p, side="right"), minlength=len(GRID)+1)
                         for p in (positive, negative)])
        best = max(threshold_curve(positive, negative), key=lambda r: r["iou"])
        self.assertEqual(validation_cutoff(hist), best["threshold"])
        self.assertEqual(validation_cutoff(np.array([[0, 0, 1], [0, 0, 0]])), 0)

    def test_no_test_sweep_or_val_override(self):
        for split, thresholds in (("test", None), ("val", [0.2] * 4)):
            with self.assertRaisesRegex(ValueError, "validation"):
                score_steps(None, split, .527, None, 0, thresholds)

    def test_changes_are_mutually_exclusive(self):
        a, b, y = np.indices((2, 2, 2)).reshape(3, -1).astype(bool)
        self.assertEqual(transitions(a, b, y), dict(recovered_fn=1, lost_tp=1, new_fp=1, removed_fp=1))
        self.assertTrue(all(x == 0 for x in transitions(a, a, y).values()))

    def test_gradient_groups_and_disconnected_branch(self):
        names = ["scene_residuals.adapters.1.1.weight", "fusion.extra_radar_adapter.0.weight",
                 "latent_compressor.weight", "fusion.radar_adapter.0.weight"]
        x = torch.tensor([1.])
        groups = {r["group"]: r for r in gradient_groups(names, (x, x, x, x), (-x, 2*x, None, 2*x), 1, 1)}
        self.assertEqual(groups["middle_context"]["cosine"], -1)
        self.assertEqual(groups["middle_context"]["combined"], 0)
        self.assertEqual(groups["radar_adapters"]["ratio"], 2)
        self.assertIsNone(groups["latent_compressor"]["cosine"])
        self.assertEqual(groups["all"]["ratio"], 1.5)

    def test_mismatch_with_saved_score_or_final_step_is_flagged(self):
        same = dict(iou=.25)
        ref = dict(validation=dict(fixed=same, best_grid=same),
                   test=dict(fixed=same, validation_selected=same))
        final = dict(views=2, fixed=same, pooled=same)
        steps = dict(views=2, steps=[dict(fixed_iou=.25, iou=.25)])
        data = dict(val=final, test=final, val_steps=steps, test_steps=steps)
        self.assertTrue(crosscheck(ref, data))
        steps["steps"][0]["iou"] += .001
        with self.assertRaisesRegex(ValueError, "mismatch"):
            crosscheck(ref, data)
