"""CPU fixtures for the sampled inner validation viewer."""
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from vod_a import inputs
from vod_a.release import write
from . import dense, dense_review as dr, review


class DenseReview(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_find_run_by_both_metrics(self):
        args = ["match", "20", "15.297", "25.530"]
        def save(n, h, scene):
            write(dr.run_path(self.root, n, h)/"r2/history.json",
                  [dict(epoch=20, val=dict(fixed=dict(fault_area_iou=.152967, scene_iou=scene)))])
        save(5, 5, .2553)
        save(20, 10, .2671)
        self.assertEqual(dr.identify(self.root, args), (5, 5, 20))
        save(20, 5, .2553)
        with self.assertRaises(ValueError):
            dr.identify(self.root, args)
        with self.assertRaises(ValueError):
            dr.identify(self.root, ["match", "21", "15.297", "25.530"])
        self.assertEqual(dr.identify(self.root, ["20", "10", "20"]), (20, 10, 20))

    def test_inner_selection(self):
        rows = [(f"{i:05d}", 4) for i in range(682)]
        selected = dr.select(rows, 16, None)
        self.assertEqual((len(set(selected)), selected[0], selected[-1]), (16, 0, 681))
        self.assertEqual(dr.select(rows, 2, "00008,5"), [8, 5])
        for arg in ("8,8", "682"):
            with self.assertRaises(ValueError):
                dr.select(rows, 2, arg)
        with self.assertRaises(ValueError):
            dr.select([("00001", 0)], 2, None)

    def test_validation_preview(self):
        # One measured site, one recovered at exactly the threshold, one miss,
        # one extra outside the damaged column. The scan is beyond 30 metres.
        fid = "00222"
        zyx = np.array([[8, 128, x] for x in (161, 162, 163, 200)])
        keys = inputs.gate_keys(zyx)
        clean = inputs.centers(keys[:3]).astype("f4")
        radar = np.zeros((2, 7), np.float32)
        sites = np.zeros(dense.train.SHAPE, bool)
        sites[tuple(zyx.T)] = True
        parent = self.root/"old"
        (parent/"prepared").mkdir(parents=True)
        np.savez(parent/"prepared"/(fid+".npz"), radar=radar, target=keys[:3], ng=keys[1:3],
                 support=np.packbits(sites))
        np.savez(self.root/(fid+".npz"), observed=keys[:1])
        ds = SimpleNamespace(cache=self.root, parent=parent, cutoff=5000, rows=[(fid, 4)],
                             p=np.ones((1, 676), np.float32))
        scans = SimpleNamespace(scan=lambda f, level: clean if level == "clear" else clean[:1])
        def inference(rows, *args):
            row, = rows
            self.assertEqual(set(row), {"faulty_xyz", "frame_id", "fine_zyx", "filtered_radar", "fault_p"})
            self.assertEqual(row["frame_id"], "444")
            np.testing.assert_array_equal(row["fine_zyx"].numpy(), zyx)
            return [(np.array([.99, .5, .4, .75]), np.array([False, True, True, True]))], None
        with patch.object(inputs, "geometry", return_value=np.eye(4)), \
                patch.object(inputs, "region", side_effect=lambda a, inv: a), \
                patch.object(review, "raw_radar", return_value=radar), \
                patch.object(review, "boxes", return_value=[]), \
                patch.object(dense, "safe_inference", side_effect=inference):
            frame = dr.render(ds, 0, scans, 5, ())
        stats = frame["stats"]
        self.assertEqual((stats["hits"], stats["added"], stats["outsideFP"]), (1, 2, 1))
        self.assertAlmostEqual(stats["rawFault"], 1/3)
        self.assertAlmostEqual(stats["repairedFault"], 2/3)
        self.assertAlmostEqual(stats["repairedIoU"], 2/4)
        self.assertEqual(len(stats["farF"]), 2)
        (self.root/"frames").mkdir()
        (self.root/"frames"/(fid+".json.gz")).write_bytes(gzip.compress(review.encode(frame)))
        write(self.root/"index.json", dict(ids=[fid], info={"epoch": 20}))
        arm = dr.Preview(self.root, 5)
        self.assertEqual(arm.frame(0, 4), frame)
        with self.assertRaises(ValueError):
            arm.frame(0, 0)
        with self.assertRaises(ValueError):
            dr.Preview(self.root, 20).frame(0, 4)


if __name__ == "__main__":
    unittest.main()
