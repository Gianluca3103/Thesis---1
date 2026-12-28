import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np

from . import frame_seed, inject
from .cache import RADAR, build, load_input, load_truth, occupancy, tile_counts


class CacheTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "vod"
        self.cache = Path(tmp.name) / "cache"
        self.lidar = np.array([[5, 0, 0, 100], [5, 0, 0, 100], [28, 0, 0, 100],
                               [75, 0, 0, 100], [-1, 0, 0, 100]], dtype="<f4")
        for split, frame, partition in [("train", "00001", "training"),
                                         ("val", "00002", "training"), ("test", "00003", "testing")]:
            listing = self.source / "lidar/ImageSets" / (split + ".txt")
            listing.parent.mkdir(parents=True, exist_ok=True)
            listing.write_text(frame)
            for sensor in ("lidar", "radar"):
                name = self.source / sensor / partition / "calib" / (frame + ".txt")
                name.parent.mkdir(parents=True, exist_ok=True)
                name.write_text("Tr_velo_to_cam: 1 0 0 0 0 1 0 0 0 0 1 0\n")
            for sensor, points in [("lidar", self.lidar), (RADAR, np.ones((3, 7), dtype="<f4"))]:
                name = self.source / sensor / partition / "velodyne" / (frame + ".bin")
                name.parent.mkdir(parents=True, exist_ok=True)
                points.tofile(name)

    def generate(self, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            build(self.source, self.cache, workers=1, reserve_gib=0, **kwargs)

    def test_alignment_and_resume(self):
        self.generate()
        self.assertTrue((self.cache / "COMPLETE.json").is_file())
        for level in range(5):
            x = load_input(self.cache, "test", "00003", level)
            y = load_truth(self.cache, "test", "00003", level)
            self.assertEqual(set(x), {"lidar", "radar", "radar_from_lidar"})
            sim, echo = inject(self.lidar, level, seed=frame_seed(42, "00003", level))
            np.testing.assert_array_equal(x["lidar"], sim)
            np.testing.assert_array_equal(y["echo"], echo)
            clean, observed = (occupancy(a, np.eye(4)) for a in (self.lidar, sim))
            self.assertEqual(len(clean), 2)
            np.testing.assert_array_equal(y["missing"], np.setdiff1d(clean, observed))
            np.testing.assert_array_equal(y["extra"], np.setdiff1d(observed, clean))
            self.assertEqual(y["missing_tiles"].sum(), len(y["missing"]))
            self.assertEqual(y["extra_tiles"].sum(), len(y["extra"]))
        self.assertTrue(echo[3])  # Original ray lies outside the voxel grid.
        original = (self.cache / "test.csv").read_bytes()
        path = self.cache / "inputs/test/L3/00003.npz"
        previous = path.stat().st_mtime_ns
        self.generate()
        self.assertEqual(path.stat().st_mtime_ns, previous)
        self.assertEqual((self.cache / "test.csv").read_bytes(), original)
        path.write_bytes(b"partial")
        self.generate()
        expected = inject(self.lidar, 3, seed=frame_seed(42, "00003", 3))[0]
        np.testing.assert_array_equal(load_input(self.cache, "test", "00003", 3)["lidar"], expected)
        with self.assertRaisesRegex(ValueError, "Configuration changed"):
            self.generate(seed=15)

    def test_no_silent_radar_fallback(self):
        radar = self.source / RADAR / "testing/velodyne/00003.bin"
        radar.unlink()
        with self.assertRaisesRegex(SystemExit, "missing radar stacks"):
            self.generate()
        self.assertFalse((self.cache / "COMPLETE.json").exists())
        with self.assertRaises(FileNotFoundError):
            load_input(self.cache, "test", "00003", 2)
        self.assertEqual(len(load_input(self.cache, "test", "00003", 2, radar=False)["lidar"]), 5)
        np.ones((1, 7), dtype="<f4").tofile(radar)
        self.generate()
        self.assertEqual(len(load_input(self.cache, "test", "00003", 2)["radar"]), 1)

    def test_voxel_edges_and_split_isolation(self):
        cells = occupancy(np.array([[32, 0, 0], [1, 3, 0], [5, 0, 2], [1, 0, -2]]), np.eye(4))
        np.testing.assert_array_equal(cells, [(5*160 + 80)*16])
        self.assertEqual(tile_counts(cells)[0, 8], 1)
        (self.source / "lidar/ImageSets/test.txt").write_text("00001")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.generate()
