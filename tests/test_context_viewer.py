import base64
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from HDD_Model.view_context_samples import check_report, choose_pairs, render, view_data


class ContextViewerTests(unittest.TestCase):
    def test_select_whole_pairs_once_per_scene(self):
        ids = ["0", "1", "3", "10002", "10003", "10004", "10005", "20000", "30001"]
        records = [(None, fid) for fid in reversed(ids)]
        scenes = {fid: int(fid) // 10000 for fid in ids}
        result = choose_pairs(records, scenes, 2, 20)
        self.assertEqual(result, choose_pairs(records, scenes, 2, 20))
        self.assertEqual({scenes[records[i][1]] for i in result}, {0, 1})
        for front, rear in zip(result[::2], result[1::2]):
            f, r = (int(records[i][1]) for i in (front, rear))
            self.assertEqual((f % 2, r), (0, f + 1))
        with self.assertRaises(ValueError):
            choose_pairs(records, scenes, 3, 0)

    def test_exact_gate_order_and_measured_coordinates(self):
        cloud = torch.tensor([[.123456, -15.9, -1.9], [.33, -15.9, -1.9], [.55, -15.9, -1.9]])
        row = dict(frame_id="23", fault_kind="partial_loss_40", full_clean_xyz=cloud,
                   faulty_xyz=cloud[:1], non_ground_xyz=cloud[:2], filtered_radar=torch.zeros(1, 7),
                   fine_zyx=torch.tensor([[0, 0, 2], [0, 0, 0], [0, 0, 1]]))
        data = view_data(row, "abc")
        self.assertEqual(data["side"], "rear")
        self.assertEqual(data["target"], [1])
        self.assertEqual(data["sites"], 2)
        np.testing.assert_array_equal(np.frombuffer(base64.b64decode(data["measured"]), "<f4"), cloud[0])
        np.testing.assert_allclose(np.frombuffer(base64.b64decode(data["gate"]), "<f4"),
                                   [.5, -15.9, -1.875, .3, -15.9, -1.875])

    def test_validation_cutoff_only_and_checkpoint_match(self):
        training = dict(ablation="Context_E", scene_context="E", loss_trial="mse5")
        selection = dict(epoch=15, weights="ema", objective="in_gate", threshold=.5)
        saved = dict(epoch=15, identity=dict(training=training), iou_selection=selection, weights="ema")
        report = dict(checkpoint_epoch=15, validation=dict(best_grid=dict(threshold=.533)),
                      training=training, selection=selection)
        self.assertEqual(check_report("E_mse5", saved, report), .533)
        with self.assertRaises(ValueError):
            check_report("E", saved, report)
        with self.assertRaises(ValueError):
            check_report("E_mse5", saved, dict(report, checkpoint_epoch=14))

    def test_html_data_safe(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "viewer.html"
            payload = dict(scene="</script>abc")
            render(out, payload)
            data = out.read_text(encoding="utf-8").split('type="application/json">')[1].split('</script>')[0]
            self.assertEqual(json.loads(data), payload)
