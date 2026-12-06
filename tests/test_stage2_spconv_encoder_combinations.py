"""Checks the comparable SpConv result mapping and latent lineage guard."""

import json
from pathlib import Path
import tempfile
import unittest

from models.radar_lidar_stage2.benchmark_conditioning import require_lidar_lineage
from scripts.report_stage2_spconv_encoder_combinations import rows


def _report(iou):
    result = {"checkpoint_epoch": 20,
              "threshold_sweep": {"threshold": 0.46}}
    for split in ("val", "test"):
        result[split] = {
            "full_scene": {
                "faulty": {"iou": 0.6, "iou_0p2m": 0.6},
                "completed": {"iou": iou, "iou_0p2m": iou + 0.02}},
            "missing_cell_additions": {"iou": 0.2, "iou_0p2m": 0.25}}
    return result


class SpConvEncoderCombinationsTest(unittest.TestCase):
    def test_incompatible_faulty_lidar_teacher_is_rejected(self):
        saved = {"decoder_sha256": "correct",
                 "source_fault_manifest_sha256": {"train": "a", "val": "b"}}
        require_lidar_lineage(saved, "correct", {"train": "a", "val": "b"})
        with self.assertRaisesRegex(ValueError, "another LiDAR decoder"):
            require_lidar_lineage(saved, "wrong", {"train": "a", "val": "b"})
        with self.assertRaisesRegex(ValueError, "different partial-loss"):
            require_lidar_lineage(saved, "correct", {"train": "a", "val": "c"})

    def test_report_keeps_reference_and_four_distinct_combinations(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            reference = root / "reference.json"
            reference.write_text(json.dumps(_report(0.64)), encoding="utf-8")
            selected = root / "pointnet2_voxel" / "selected_val_test.json"
            selected.parent.mkdir()
            selected.write_text(json.dumps(_report(0.65)), encoding="utf-8")
            completed, pending = rows(root, reference)
        self.assertEqual(len(completed), 2)
        self.assertEqual(len(pending), 3)
        self.assertEqual(completed[0]["faulty_lidar_encoder"], "minkowski")
        self.assertEqual(completed[1]["run"], "pointnet2_voxel")
        self.assertAlmostEqual(completed[1]["test_gain_iou_pp"], 5.0)
        self.assertAlmostEqual(completed[1]["test_completed_iou_0p2m"], 0.67)


if __name__ == "__main__":
    unittest.main()
