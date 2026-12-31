import csv
import io
import unittest
import numpy as np
from .extra_diagnostic import CLASSES, exact_subset, report, scan_keys
from .review import repaired_keys
from vod_a.release import append


class Extra(unittest.TestCase):
    def test_subset(self):
        centres = np.array([[12.1, .1, .125], [12.3, .1, .125], [40.1, .1, -2.625]], "f4")
        clean = np.array([[12.03, .17, .01, 42], [40.03, .17, -2.70, 31]], "f4")
        fog = np.array([[9.03, .17, .03, 99]], "f4")
        subset = exact_subset(centres, scan_keys(fog, np.eye(4)), scan_keys(clean, np.eye(4)))
        np.testing.assert_array_equal(subset, centres[[0, 2]])
        cloud = append(fog, subset)
        np.testing.assert_array_equal(cloud[:1], fog)
        np.testing.assert_array_equal(cloud[1:, 3], [0, 0])
        self.assertEqual(len(exact_subset(centres, [], [])), 0)
        self.assertEqual(len(exact_subset(centres[:0], [], [])), 0)
        with self.assertRaises(ValueError):
            exact_subset(centres, repaired_keys(centres), [])

    def test_crop_and_projection(self):
        p = np.array([[1, 15, 0], [52, 0, 0], [2, 0, 2], [2, 0, -3.1]], "f4")
        self.assertEqual(len(scan_keys(p, np.eye(4))), 0)
        inv = np.eye(4)
        inv[1, 3] = -15
        self.assertEqual(len(scan_keys(p, inv)), 1)

    def test_difference(self):
        stream = io.StringIO()
        scores = {k: dict.fromkeys((*CLASSES, "mAP"), v)
                  for k, v in (("fog", 12), ("all_added", 19), ("exact_only", 16))}
        report("test", scores, csv.writer(stream))
        self.assertEqual(stream.getvalue().splitlines()[-1], "test,all_minus_exact_pp,3,3,3,3")
