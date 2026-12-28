import io
from pathlib import Path
import tempfile
import unittest

import numpy as np

from aura_fog import load_input, load_truth
from aura_fog.build import View, crop, occupancy, raw_scan, read_scan, simulate
from vod_fog.cache import _verified


class FogTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        for folder in ("inputs", "ground_truth"):
            (self.out / folder / "val").mkdir(parents=True)

    def test_pcd(self):
        points = np.array([[1, 0, 0, -81], [3, 0, 0, -60], [4, 0, 0, -19]], "<f4")
        binary = (b"FIELDS x y z intensity\nSIZE 4 4 4 4\nTYPE F F F F\n"
                  b"POINTS 3\nDATA binary\n" + points.tobytes())
        path = self.out / "aeva.pcd"
        path.write_bytes(binary)
        scan = read_scan(raw_scan(path))
        np.testing.assert_array_equal(scan[:, 3], [0, 85, 255])
        import pyarrow as pa
        path.with_suffix(".pcd.zst").write_bytes(pa.compress(binary, codec="zstd").to_pybytes())
        path.unlink()
        np.testing.assert_array_equal(read_scan(raw_scan(path)), scan)

    def view(self, fid, xyz):
        stream = io.BytesIO()
        radar = np.array([[1, 2, 0, 3, 0, 0, -19]], np.float32)
        # Deliberately omit the sector fault, gate and keep masks.
        np.savez(stream, clean=xyz, frame_id=fid, radar=radar, ground=np.packbits([0]*len(xyz)))
        return View("val", "scene", fid, stream.getvalue())

    def test_coverage_and_no_label_leak(self):
        scan = np.array([[2, 0, 0, 85], [18, 0, 0, 85], [-2, 0, 0, 60],
                         [-22, 0, 0, 60], [1, 12, 0, 25], [35, 0, 0, 85]], np.float32)
        cfg = dict(lidars=["aeva"], radar_coverage=dict(azimuth_deg=50, elevation_deg=14,
                                                       near_m=0.2, far_m=301))
        geom = ({"lidar/aeva": np.eye(4)}, np.zeros(3), [[np.eye(4)], [np.diag([-1, -1, 1, 1])]])
        views = {}
        for side in (0, 1):
            rows, coords = crop(scan[:, :3], side, *geom[1:], cfg["radar_coverage"])
            np.testing.assert_array_equal(rows, [2*side, 2*side+1])
            views[side] = self.view(str(side), coords)
        simulate(views, {"aeva": scan}, cfg, geom, 42, "scene", 0)
        for side, view in views.items():
            paths = {"input": self.out / "inputs/val" / f"{side}.npz",
                     "truth": self.out / "ground_truth/val" / f"{side}.npz"}
            marker = self.out / f"{side}.json"
            view.save(paths, marker, {})
            self.assertEqual(len(_verified(marker, {}, paths)), 5)
            for level in range(5):
                x = load_input(self.out, "val", side, level)
                self.assertEqual(set(x), {"lidar", "radar", "sensor"})
                gt = load_truth(self.out, "val", side, level)
                xyz = x["lidar"][:, :3]
                np.testing.assert_array_equal(xyz[~gt["echo"]], view.clean[~gt["lost"]])
                self.assertEqual(len(x["sensor"]), len(xyz))
                np.testing.assert_array_equal(gt["extra"], np.setdiff1d(occupancy(xyz), gt["clean"]))
                if level == 0:
                    np.testing.assert_array_equal(xyz, view.clean)
                    self.assertFalse(gt["echo"].any())
            paths["input"].write_bytes(b"interrupted")
            self.assertIsNone(_verified(marker, {}, paths))

    def test_echo_can_hide_a_lost_voxel(self):
        clean = np.array([[2, 0, 0], [4, 0, 0]], dtype=np.float32)
        view = self.view("0", clean)
        signal, sensor = np.ones(3), np.zeros(3, np.uint8)
        view.add(0, np.array([0, 1]), clean, signal, sensor, np.zeros(3, bool))
        # Return 0 was replaced outside the view. A new echo from 2 lands in its voxel.
        view.add(1, np.array([1, 2]), clean[::-1].copy(), signal, sensor, np.array([True, False, True]))
        self.assertEqual(len(view.labels["L1_missing"]), 0)
        self.assertEqual(len(view.labels["L1_missing_after_removal"]), 1)
        np.testing.assert_array_equal(view.labels["L1_echo"], [False, True])
        np.testing.assert_array_equal(view.labels["L1_lost"], [True, False])


if __name__ == "__main__":
    unittest.main()
