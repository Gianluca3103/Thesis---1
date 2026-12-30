"""CPU tests for the reviewer's saved-point, gate and metric accounting."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from . import review


class ReviewTests(unittest.TestCase):
    def test_exact_partition(self):
        # Key 0 is measured and active, 7 is measured but absent from the reference.
        # 1 is recovered, 2 is missed by R2, 3 rejected by XGB, 4 unsupported, 5 extra.
        arrays = ([0, 7], [0, 1, 2, 3, 4], [1, 3, 4], [0, 1, 2, 3, 5], [0, 1, 2, 5], [1, 5])
        data, stats = review.partition(*map(np.array, arrays))
        import base64
        result = {k: np.frombuffer(base64.b64decode(v), dtype="<u4").tolist() for k,v in data.items()}
        self.assertEqual(result, dict(locked=[0], eligible=[1, 2, 5], rejected=[3], fp=[5], hit=[1],
                                      missRadar=[4], missXgb=[3], missR2=[2], extra=[7], ng=[1, 3, 4]))
        self.assertEqual(stats["ng"], [3, 2, 1, 1])
        self.assertAlmostEqual(stats["rawIoU"], 1/6)
        self.assertAlmostEqual(stats["repairedIoU"], 2/7)

    def test_no_adding_to_protected_or_excluded_voxels(self):
        for added in ([1], [4], [3]):
            with self.assertRaises(ValueError):
                review.partition(*map(np.array, ([1], [1,2], [2], [1,2,3], [1,2], added)))

    def test_clear_control(self):
        _, s = review.partition(*[np.asarray(a,int) for a in ([1],[1],[],[2],[2],[2])])
        self.assertEqual((s["rawIoU"],s["repairedIoU"],s["missing"],s["hits"]),(1,.5,0,0))
        self.assertIsNone(s["ng"])

    def test_centres_and_invalid_additions(self):
        a = np.array([[.1,-25.5,-2.875],[51.1,25.5,1.875]], dtype="f4")
        np.testing.assert_array_equal(review.repaired_keys(a), [0,review.TOTAL-1])
        for bad in (a+.03, np.vstack([a,a]), a+[0,0,.25]):
            with self.assertRaises(ValueError):
                review.repaired_keys(bad)
        self.assertEqual(len(review.repaired_keys(a[:0])),0)

    def test_chunk_boundary_by_id_and_severity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            ids = [f"{i*2:05d}" for i in range(49)]
            np.savez(path/"00000.npz", **{"00094_4": 1})
            np.savez(path/"00048.npz", **{"00096_0": 2, "00096_4": 3})
            for i,l,v in [(47,4,1),(48,0,2),(48,4,3)]:
                self.assertEqual(review.saved_points(path,ids,i,l),v)


if __name__ == "__main__":
    unittest.main()
