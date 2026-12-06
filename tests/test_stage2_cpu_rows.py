"""CPU transfer reductions preserve the Stage-II gate and radar values."""

import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from models.radar_lidar_crossmodal_v1.radar_pruner import SHAPE, supported_coordinates
from models.radar_lidar_stage2.fault_only_gate import (
    fault_only_coordinates, fault_only_support)
from scripts.cache_pointnetpp_stage2_features import RadarFeatureCache, VERSION
from scripts.train_stage2_clean_denoiser import _CleanRows
from scripts.train_stage2_minkowski_completion import _CleanOnlyFixedFrames


class CPUStage2RowsTest(unittest.TestCase):
    def test_sparse_gate_matches_existing_dense_gate(self):
        rng = np.random.default_rng(23)
        mask = np.zeros(SHAPE, dtype=np.bool_)
        index = rng.choice(mask.size, 9000, replace=False)
        mask.ravel()[index] = True
        for region in ({"kind": "full_scan"}, {"kind": "empty"},
                       {"kind": "azimuth_sector", "start_rad": math.tau - 0.3,
                        "end_rad": 0.4},
                       {"kind": "azimuth_sector", "start_rad": 0.2,
                        "end_rad": 2.4}):
            expected = supported_coordinates(fault_only_support(mask, region))
            actual = fault_only_coordinates(mask, region)
            self.assertTrue(torch.equal(actual, expected))

    def test_compact_row_omits_unused_arrays_and_preserves_inputs(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            (root / "val").mkdir()
            (root / "val" / "manifest.json").write_text(json.dumps({
                "frame_faults": {"00001": "partial_loss_30"}}))
            mask = np.zeros(SHAPE, dtype=np.bool_)
            mask[0, 80, 50] = True
            mask[0, 110, 50] = True
            region = {"kind": "azimuth_sector",
                      "start_rad": math.tau - 0.2, "end_rad": 0.2}
            class Cache:
                def load(self, frame_id):
                    return mask
                def get(self, frame_id):
                    return region
            class Features:
                def get(self, frame_id, *, feature_dtype=torch.float32):
                    values = torch.tensor([[0.5, 1.0]], dtype=torch.float16)
                    return torch.tensor([[1.0, 0.0, 0.0]]), values.to(feature_dtype)
            dataset = [{"frame_id": "00001",
                        "clean_lidar": torch.tensor([[10.1, 0.1, -1.875, 1.0],
                                                     [10.3, 0.1, -1.875, 1.0]]),
                        "radar": torch.ones((3, 7))}]
            with patch("scripts.train_stage2_clean_denoiser.load_faulty",
                       return_value=torch.tensor([[10.1, 0.1, -1.875]])):
                standard = _CleanRows(dataset, Cache(), None, root, "val",
                                      include_full_clean=True, fault_regions=Cache(),
                                      radar_features=Features())[0]
                compact = _CleanRows(dataset, Cache(), None, root, "val",
                                     include_full_clean=True, fault_regions=Cache(),
                                     radar_features=Features(), stage2_compact=True)[0]
            self.assertTrue(torch.equal(compact["fine_zyx"], standard["fine_zyx"]))
            for name in ("full_clean_xyz", "faulty_xyz", "learned_radar_xyz"):
                self.assertTrue(torch.equal(compact[name], standard[name]))
            self.assertEqual(compact["fault_kind"], standard["fault_kind"])
            self.assertEqual(compact["learned_radar_features"].dtype, torch.float16)
            self.assertTrue(torch.equal(compact["learned_radar_features"].float(),
                                        standard["learned_radar_features"]))
            for name in ("clean_xyz", "radar", "support_mask"):
                self.assertNotIn(name, compact)

    def test_radar_feature_cache_can_transfer_original_fp16_values(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / "train"
            folder.mkdir()
            (folder / "manifest.json").write_text(json.dumps({
                "version": VERSION, "frame_ids": ["00001"], "anchors": 512,
                "radar_checkpoint_sha256": "abc", "feature_channels": 768}))
            values = torch.tensor([[0.5] * 768], dtype=torch.float16)
            torch.save({"version": VERSION, "frame_id": "00001",
                        "xyz": torch.zeros((1, 3)), "features": values},
                       folder / "00001.pt")
            cache = RadarFeatureCache(Path(root), "train", "abc")
            _, half = cache.get("00001", feature_dtype=torch.float16)
            _, full = cache.get("00001")
            self.assertEqual(half.dtype, torch.float16)
            self.assertTrue(torch.equal(half.float(), full))

    def test_clean_only_wrapper_never_opens_raw_radar(self):
        with tempfile.TemporaryDirectory() as root:
            class Frame:
                frame_id = "00001"
            class Base:
                frames = [Frame()]
                def path(self, frame_id, modality):
                    if modality != "clean_lidar":
                        raise AssertionError("Stage II must not load raw radar")
                    return Path(root) / "clean_lidar.pt"
            expected = torch.tensor([[1.0, 2.0, 0.0, 0.5]])
            torch.save({"version": 1, "frame_id": "00001", "points": expected},
                       Path(root) / "clean_lidar.pt")
            result = _CleanOnlyFixedFrames(Base())[0]
            self.assertEqual(set(result), {"frame_id", "clean_lidar"})
            self.assertTrue(torch.equal(result["clean_lidar"], expected))


if __name__ == "__main__":
    unittest.main()
