import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from HDD_Model.compare_thresholds import PREFIX, SceneScores, checkpoints, paired_deltas, scene_map


class CompareThresholdsTest(unittest.TestCase):
    def test_best_checkpoint_and_export_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / "aura"
            run = work / (PREFIX + "cosine") / "models/spconv"
            run.mkdir(parents=True)
            (run / "last.ckpt").write_bytes(b"last")
            best = run / "best_in_gate_iou.ckpt"
            best.write_bytes(b"best")
            exports = root / "Gianluca"
            exports.mkdir()
            (exports / "cosineschedulerrun.ckpt").write_bytes(b"old")
            other = exports / "t999run.ckpt"
            other.write_bytes(b"original")
            self.assertEqual({name: p for name, p, _ in checkpoints(work)},
                             {"cosine": best, "t999": other})

    def test_shards_with_split_local_indices(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = {}
            for split in ("val", "test"):
                base = Path(tmp) / split
                base.mkdir()
                (base / "scene-0000.json").write_text(json.dumps({"scene": split + "|123"}))
                records = [(base / f"scene-0000-{i:02d}.tar", str(i), 0, 0) for i in range(2)]
                result[split] = scene_map(records)
            self.assertEqual(result["val"], {"0": "val|123", "1": "val|123"})
            self.assertNotEqual(result["val"], result["test"])

    def test_test_peak_does_not_change_transferred_threshold(self):
        scores = SceneScores(.25, {"a": "left", "b": "right", "c": "left"})
        scores.collect([{"frame_id": "a"}, {"frame_id": "b"}], torch.tensor([0, 0, 1]),
                       torch.tensor([.25, .6, .9]), torch.tensor([True, False, True]))
        scores.collect([{"frame_id": "c"}], torch.tensor([0, 0]), torch.tensor([.1, .05]),
                       torch.tensor([True, False]))
        with tempfile.TemporaryDirectory() as tmp:
            stats = scores.summarize(Path(tmp), {"missing_cell_additions": {
                "exact_tp": 1, "predicted": 2, "eligible_target": 3}})
        transfer = scores.transferred(stats)
        self.assertEqual(transfer["threshold"], .25)
        self.assertEqual(transfer["iou"], .5)
        self.assertEqual(stats["fixed"]["iou"], .25)
        self.assertEqual(stats["best_grid"]["iou"], .75)
        np.testing.assert_array_equal(scores.counts["left"], [4, 2, 0, 1, 1, 1])

    def test_scene_resampling_pools_counts_and_is_paired(self):
        ref = {"s1": [25, 20, 10, 0, 10, 0], "s2": [100, 80, 40, 0, 40, 0]}
        new = {"s2": [100, 80, 40, 0, 60, 0], "s1": [25, 20, 10, 0, 10, 0]}
        result = paired_deltas(ref, new)
        self.assertEqual(result["fixed"]["ci95_pp"], [0., 0.])
        self.assertAlmostEqual(result["validation_selected"]["delta_pp"], 20.)
        self.assertEqual(result["validation_selected"]["ci95_pp"], [0., 25.])
        with self.assertRaises(ValueError):
            paired_deltas(ref, {"s1": new["s1"]})
