"""Checks for matched, uncapped five-backbone visual examples."""

import json
from pathlib import Path
import tempfile
import unittest

import torch

from scripts.visualize_stage2_five_backbones_legacy import (
    ARCHITECTURES, _viewer, select_frames)


class FiveBackboneSamplesTest(unittest.TestCase):
    def test_seeded_selection_balances_the_five_frames(self):
        frames = [f"{index:05d}" for index in range(18)]
        faults = {frame: ("partial_loss_30", "partial_loss_40",
                          "partial_loss_50")[index % 3]
                  for index, frame in enumerate(frames)}
        selected = select_frames(frames, faults, count=5, seed=3103)
        self.assertEqual(selected, select_frames(frames, faults, 5, 3103))
        self.assertEqual([faults[frame] for frame in selected],
                         ["partial_loss_30", "partial_loss_40",
                          "partial_loss_50", "partial_loss_30",
                          "partial_loss_40"])
        self.assertEqual(len(set(selected)), 5)

    def test_html_contains_every_model_and_every_supplied_voxel(self):
        cells = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 1],
                              [0, 0, 0, 2]], dtype=torch.long)
        score = {"eligible_iou": 0.5, "eligible_iou_0p2m": 0.6,
                 "predicted": 1}
        record = {"frame_id": "00123", "fault": "partial_loss_40",
                  "clean": cells, "faulty": cells[:2],
                  "baseline": score,
                  "models": {name: {"epoch": 20, "threshold": 0.5,
                                    "added": cells[:1], "full": score,
                                    "missing": score}
                             for name in ARCHITECTURES}}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "00123.html"
            _viewer(path, record)
            markup = path.read_text(encoding="utf-8")
        payload = markup.split('<script id="data" type="application/json">', 1)[1]
        payload = json.loads(payload.split("</script>", 1)[0])
        self.assertEqual(len(payload["layers"][0]["points"]), 3)
        self.assertEqual(len(payload["layers"][1]["points"]), 2)
        self.assertEqual([len(layer["points"]) for layer in payload["layers"][2:]],
                         [1] * 5)
        self.assertEqual(set(payload["models"]), set(ARCHITECTURES))


if __name__ == "__main__":
    unittest.main()
