"""Standard-library tests for the shared Stage-II benchmark lock."""

import json
from pathlib import Path
import tempfile
import unittest

from scripts.stage2_architecture_matrix import (
    SHARED_KEYS, lock_assets, matrix, verify_lock,
)


class MatrixTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.shared = {key: str(self.root / key) for key in SHARED_KEYS}
        self.shared.update(diffusion={"steps": 1000}, latent_scale=4,
                           seed=3103, epochs=100, batch_size=4,
                           learning_rate=0.0002, early_stop_patience=15)
        for key in SHARED_KEYS[:5]:
            Path(self.shared[key]).write_bytes(b"checkpoint")
        for split in ("train", "val", "test"):
            for key in ("fixed_cache", "support_cache", "fault_cache",
                        "fault_regions", "radar_cache"):
                folder = Path(self.shared[key]) / split
                folder.mkdir(parents=True)
                manifest = {"frame_ids": ["00001", "00002"]}
                if key == "support_cache":
                    manifest.update(radius_m=1.6,
                                    min_distinct_radar_voxels=12)
                if key == "fault_cache":
                    manifest["version"] = "stage2_partial_30_40_50_xyz_v1"
                    for frame in manifest["frame_ids"]:
                        (folder / f"{frame}.npz").write_bytes(frame.encode())
                if key == "fixed_cache":
                    for modality in ("radar", "clean_lidar"):
                        (folder / modality).mkdir()
                        for frame in manifest["frame_ids"]:
                            (folder / modality / f"{frame}.pt").write_bytes(
                                f"{modality}:{frame}".encode())
                if key in ("support_cache", "radar_cache"):
                    extension = ".npz" if key == "support_cache" else ".pt"
                    for frame in manifest["frame_ids"]:
                        (folder / f"{frame}{extension}").write_bytes(
                            f"{key}:{frame}".encode())
                if key == "fault_regions":
                    (folder / "regions.json").write_text(
                        json.dumps({frame: {} for frame in manifest["frame_ids"]}))
                (folder / "manifest.json").write_text(json.dumps(manifest))

    def test_exactly_twenty_and_shared_identical(self):
        rows = matrix(self.shared)
        self.assertEqual(len(rows), 20)
        self.assertEqual(len({row["id"] for row in rows}), 20)
        self.assertEqual({row["denoiser"] for row in rows},
                         {"minkowski_unet", "spconv_unet", "trellis_transformer",
                          "voxel_mamba", "tfdm_mamba"})
        self.assertTrue(all(row["shared"] == rows[0]["shared"] for row in rows))

    def test_lock_detects_changed_fault_realization(self):
        locked = lock_assets(self.shared)
        verify_lock(locked)
        target = Path(self.shared["fault_cache"]) / "val" / "00001.npz"
        target.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Frozen fault realization changed"):
            verify_lock(locked)

    def test_wrong_gate_fails(self):
        target = Path(self.shared["support_cache"]) / "train" / "manifest.json"
        manifest = json.loads(target.read_text())
        manifest["radius_m"] = 3.2
        target.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "Wrong radar gate"):
            lock_assets(self.shared)

    def test_lock_detects_changed_support(self):
        locked = lock_assets(self.shared)
        target = Path(self.shared["support_cache"]) / "val" / "00001.npz"
        target.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Shared support_cache entry changed"):
            verify_lock(locked)

    def test_lock_detects_changed_clean_target(self):
        locked = lock_assets(self.shared)
        target = Path(self.shared["fixed_cache"]) / "test" / "clean_lidar" / "00002.pt"
        target.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Fixed clean_lidar entry changed"):
            verify_lock(locked)


if __name__ == "__main__":
    unittest.main()
