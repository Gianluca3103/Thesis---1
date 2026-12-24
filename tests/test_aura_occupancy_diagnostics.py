import unittest

import numpy as np

from HDD_Model.occupancy_diagnostics import calibration, distributions, ranking, threshold_curve


class AURADiagnosticsTest(unittest.TestCase):
    def test_exact_area_and_ap_match_brute_force_with_ties(self):
        rng = np.random.default_rng(42)
        for _ in range(50):
            scores = rng.integers(0, 20, size=50).astype(np.float32) / 20
            labels = rng.permutation(50) < 10
            positive = np.sort(scores[labels])
            negative = np.sort(scores[~labels])
            area, ap = ranking(positive, negative)
            p, r = 1., 0.
            expected_area = expected_ap = 0.
            for threshold in np.unique(scores)[::-1]:
                pred = scores >= threshold
                hits = (labels & pred).sum()
                precision, recall = hits / pred.sum(), hits / labels.sum()
                expected_area += (recall - r) * (precision + p) / 2
                expected_ap += (recall - r) * precision
                p, r = precision, recall
            self.assertAlmostEqual(area, expected_area)
            self.assertAlmostEqual(ap, expected_ap)

    def test_histogram_and_threshold_include_half_and_one(self):
        pos = np.array([0., .49, .5, 1.], dtype=np.float32)
        neg = np.array([0., .5, 1.], dtype=np.float32)
        sweep = threshold_curve(pos, neg)
        self.assertEqual(len(sweep), 1001)
        self.assertEqual(sweep[500]["tp"], 2)
        self.assertEqual(sweep[500]["fp"], 2)
        self.assertAlmostEqual(sweep[500]["iou"], 2/6)
        self.assertEqual(sweep[1000]["tp"], 1)
        groups, hist = distributions(pos, neg)
        self.assertEqual(groups["tn"]["count"], 1)
        self.assertEqual(sum(r["correct"] for r in hist), 3)
        self.assertEqual(sum(r["incorrect"] for r in hist), 4)
        self.assertEqual(hist[50]["tp"], 1)
        self.assertEqual(hist[99]["fp"], 1)

    def test_occupancy_ece_uses_bin_frequency_and_count(self):
        pos = np.array([.5, 1.])
        neg = np.array([0., .5, .5])
        ece, rows = calibration(pos, neg)
        self.assertAlmostEqual(ece, .1)
        self.assertAlmostEqual(rows[10]["occupied_fraction"], 1/3)
        self.assertEqual(sum(row["count"] for row in rows), 5)
