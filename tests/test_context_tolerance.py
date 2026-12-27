"""Reference checks for the test-only AURA tolerance scorer."""
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
import torch

from HDD_Model.context_tolerance import ViewCollector, export_rows, pooled, score_view
from HDD_Model.audit_cache import SIZE


def xyz(xs):
    return np.array([[x, 0, 0] for x in xs], dtype=np.int16).reshape(-1, 3)


class ContextTolerance(unittest.TestCase):
    def test_radius_inclusive_and_vertical_spacing(self):
        for delta, expected in [([1, 0, 0], [1, 1, 1]), ([0, 0, 1], [0, 1, 1]),
                                ([0, 0, 2], [0, 1, 1]), ([3, 4, 0], [0, 0, 1]),
                                ([3, 4, 1], [0, 0, 0])]:
            result = score_view(("4", xyz([0]), np.array([delta]), 0))
            self.assertEqual([result[r] for r in ("0.2m", "0.5m", "1m")], expected)

    def test_maximum_reassigns_exact_and_prevents_reuse(self):
        r = score_view(("4", xyz([1, 2]), xyz([0, 1]), 1))
        self.assertEqual(r["0.2m"], 2)
        r = score_view(("5", xyz([1, 3]), xyz([2]), 0))
        self.assertEqual(r["1m"], 1)
        self.assertEqual(pooled([r], .524)["0.2m"]["iou"], .5)

    def test_collect_excludes_observed_and_keeps_views_separate(self):
        rows = [dict(frame_id="4", fine_zyx=torch.tensor([[0, 0, 0], [0, 0, 1]]),
                     faulty_xyz=torch.tensor([[.1, -15.9, -1.875]])),
                dict(frame_id="5", fine_zyx=torch.tensor([[0, 0, 1]]))]
        scores = ViewCollector(.524)
        scores.collect(rows, torch.tensor([0, 1]), torch.tensor([.524, .523]), torch.tensor([False, True]))
        np.testing.assert_array_equal(scores.views["4"][1], xyz([1]))
        metrics = pooled([score_view(v) for v in scores.views.values()], .524)
        self.assertEqual((metrics["1m"]["tp"], metrics["1m"]["fp"], metrics["1m"]["fn"]), (0, 1, 1))

    def test_all_radii_match_independent_assignment(self):
        rng = np.random.default_rng(42)
        points = np.indices((8, 8, 5)).reshape(3, -1).T
        for _ in range(10):
            a, b = [points[rng.choice(len(points), k, replace=False)] for k in (35, 40)]
            dist = cdist(a * SIZE, b * SIZE)
            r = score_view(("1", a, b, int((dist == 0).sum())))
            for m in (.2, .5, 1.):
                matches = maximum_bipartite_matching(csr_matrix(dist <= m + 1e-9))
                self.assertEqual(r[f"{m:g}m"], int((matches >= 0).sum()))

    def test_pooled_counts_not_averaged_iou(self):
        rows = [score_view(("1", xyz([1, 2]), xyz([1, 2]), 2)),
                score_view(("2", xyz([]), xyz([0]), 0))]
        self.assertAlmostEqual(pooled(rows, .524)["exact"]["iou"], 2/3)

    def test_view_csv_split(self):
        rows = [score_view(("1", xyz([1]), xyz([1]), 1)),
                score_view(("2", xyz([1, 3]), xyz([2]), 0)),
                score_view(("4", xyz([]), xyz([]), 0))]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            export_rows(out, rows)
            def read(name):
                with (out / name).open(newline="") as stream:
                    return list(csv.DictReader(stream))
            self.assertEqual(len(read("views.csv")), 3)
            self.assertEqual([r["view"] for r in read("rear.csv")], ["1"])
            self.assertEqual([r["iou_0.2m"] for r in read("front.csv")], ["0.5", ""])
