import unittest
from collections import Counter
from pathlib import Path

from HDD_Model.context_e_fit import sample_indices
from HDD_Model.recording_split import assign
from HDD_Model.compare_thresholds import scene_map


class ContextEChecks(unittest.TestCase):
    def test_recordings_are_indivisible(self):
        counts = dict(zip("abcdefghijk", [200, 190, 160, 150, 40, 60, 55, 45, 50, 20, 30]))
        plan = assign(counts)
        self.assertEqual(Counter(plan.values()), dict(train=7, val=2, test=2))
        self.assertEqual(plan, assign(dict(reversed(list(counts.items())))))
        for s in ("val", "test"):
            self.assertEqual(sum(counts[r] for r in counts if plan[r] == s), 100)

    def test_minimum_recordings(self):
        with self.assertRaises(ValueError):
            assign(dict(a=2, b=1, c=3, d=1))

    def test_same_shard_stem_in_distinct_source_folders(self):
        mapping = scene_map([(Path("train/scene-0000-00.tar"), "0"),
                             (Path("val/scene-0000-00.tar"), "2")])
        self.assertNotEqual(mapping["0"], mapping["2"])

    def test_fit_and_control_sets_are_separate_and_balanced(self):
        records = [(Path(f"train/scene-{k:04d}-00.tar"), str(10000*k + i))
                   for k in range(40) for i in range(4)]
        fit, controls = sample_indices(records, 16, 3103)
        self.assertEqual([fit, controls], sample_indices(records, 16, 3103))
        self.assertEqual(len({records[i][0] for i in fit + controls}), 32)
        for group in (fit, controls):
            self.assertEqual(len(group), 16)
            self.assertEqual(sum(int(records[i][1]) % 2 for i in group), 8)
        with self.assertRaises(ValueError):
            sample_indices(records, 24, 3103)
