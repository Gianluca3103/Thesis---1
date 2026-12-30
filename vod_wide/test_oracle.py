"""Run with python -m unittest vod_wide.test_oracle."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from . import oracle as o


class OracleTests(unittest.TestCase):
    def test_return_multiplicity_and_intensity(self):
        # 0 measured, 1 active, 2 supported but rejected, 3 unsupported,
        # 4 and 5 absent from truth (a protected echo and a prediction).
        obs, truth, radar, gate, pred = map(np.array, ([0,4], [0,1,2,3], [0,1,2,4,5], [0,1,4,5], [1,5]))
        a,b = o.masks(obs, truth, radar, gate, pred)
        self.assertEqual(np.flatnonzero(a).tolist(), [1])
        self.assertEqual(np.flatnonzero(b).tolist(), [1,2])
        clean = np.arange(24, dtype=np.float32).reshape(-1,4)
        measured = clean[[0,5]].copy()
        ids = o.select_indices(np.arange(5), np.array([0,1,2,1,3]), a)
        self.assertEqual(ids.tolist(), [1,3])
        np.testing.assert_array_equal(o.joined(measured,clean,ids), clean[[0,5,1,3]])
        self.assertEqual(o.select_indices(np.arange(5),np.array([0,1,2,1,3]),b).tolist(), [1,2,3])

    def test_reject_violations(self):
        for gate,pred in (([0,1],[0]), ([0,2],[2]), ([0],[1])):
            with self.assertRaises(ValueError):
                o.masks(*map(np.array, ([0],[0,1,2],[0,1],gate,pred)))
        for bad in ([2,1],[2,2],[-1],[3]):
            with self.assertRaises(ValueError):
                o.joined(np.empty((0,4)),np.empty((3,4)),np.array(bad))

    def test_clear_and_empty(self):
        for seen in ([0],[]):
            a,b = o.masks(*[np.array(k, int) for k in (seen, [0], [0], [], [])])
            self.assertFalse(a.any())
            self.assertEqual(int(b.sum()), 1-len(seen))

    def test_index_roundtrip_and_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/"00000.npz"
            np.savez(path, **{"00005_4_oracle_active": np.array([1],np.int32)})
            h = {path.name: o.sha(path)}
            self.assertEqual(o.load_indices(root,h,["00005"],4,"oracle_active")["00005"].tolist(), [1])
            path.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                o.load_indices(root,h,["00005"],4,"oracle_active")

    def test_restrict_experiments(self):
        with patch.dict(o.os.environ, {"LEVELS": "4", "SWEEPS":"5 20"}):
            self.assertEqual(o.plan(), ((5,20),(4,)))
            o.os.environ["LEVELS"] = "5"
            with self.assertRaises(ValueError):
                o.plan()


if __name__ == "__main__":
    unittest.main()
