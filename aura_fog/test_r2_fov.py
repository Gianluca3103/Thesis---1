"""Run with the pinned R2 model tree first on PYTHONPATH."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from .fov_localizer import calibrate, features, predict
from .fov_metrics import INPUT, KNOWN, LEARNED, area_mask, finish, pooled, score
from .r2_fov import EMPTY, GRID, check_scenes, gate_keys, inferred, known_indices, read
from vod_fog.cache import _json


def ids(*values):
    return np.asarray(values, np.int32)


class FOVTest(unittest.TestCase):
    def example(self, invalid=False):
        # Column 0 contains the visible edge and a missing cell. Column 10
        # has another missing cell outside radar support. Column 20 is intact.
        flags = {a: np.zeros(GRID.size, bool) for a in LEARNED}
        flags[LEARNED[0]][[0,2]] = True
        out = {INPUT:(EMPTY, EMPTY), KNOWN:(ids(2, 3),ids(2)),
               LEARNED[0]:(ids(2, 3, 320),ids(2, 3, 320)), LEARNED[1]:(EMPTY,EMPTY)}
        if invalid:
            out[LEARNED[0]] = (ids(1,2), ids(1))
        cols = np.zeros(160**2, bool)
        cols[[0,10]] = True
        return score(ids(1,321),ids(1,2,160,321),ids(2,160),ids(2,160),cols,
                     ids(1,2,3,320),out,flags)

    def test_scoring_independent_of_predicted_region(self):
        results = self.example()
        x = pooled(results[LEARNED[0]])
        self.assertAlmostEqual(x["scene_iou"],3/6)
        self.assertAlmostEqual(x["fault_area_iou"],2/4)
        self.assertAlmostEqual(x["fault_additions_iou"],1/3)
        self.assertAlmostEqual(x["all_additions_iou"],1/4)
        self.assertAlmostEqual(x["shared_gate_iou"],1/2)
        self.assertEqual(x["outside_fault_fp"],1)
        self.assertAlmostEqual(x["gate_recall"],.5)
        self.assertAlmostEqual(x["healthy_activation"],1.)
        self.assertAlmostEqual(x["tile_iou"],1/3)
        self.assertAlmostEqual(pooled(results[KNOWN])["shared_gate_iou"],1.)
        self.assertAlmostEqual(pooled(results[LEARNED[1]])["fault_area_iou"],1/3)
        self.assertEqual(pooled(results[LEARNED[1]])["recall"],0)
        self.assertEqual(pooled(results[LEARNED[1]])["shared_gate_iou"],0)

    def test_no_overwriting(self):
        with self.assertRaisesRegex(ValueError,"measurement"):
            self.example(invalid=True)

    def test_gate_before_sampling_and_matched_noise(self):
        sites = np.array([[0,1,1],[0,11,1],[1,11,1],[0,21,1]])
        xyz = np.array([[.3,-13.7,-1.9]],"f4")
        flags = {a:np.zeros(GRID.size,bool) for a in LEARNED}
        flags[LEARNED[0]][1] = True
        seen = []
        def dummy(fid, measured, radar, selected, eps):
            seen.append((selected.tolist(),eps.ravel().tolist()))
            return np.array([False,True]), np.ones(2,bool)
        results = inferred("10",xyz,None,sites,flags,torch.arange(4),SimpleNamespace(predict=dummy))
        self.assertEqual(seen,[(sites[1:3].tolist(),[1,2])])
        np.testing.assert_array_equal(results[LEARNED[0]][1],gate_keys(sites[2:3]))
        self.assertFalse(len(results[LEARNED[1]][0]))

    def test_wrapped_sector_and_cached_support(self):
        region = dict(kind="azimuth_sector",start_rad=2*np.pi-.2,end_rad=.2)
        cols = area_mask(region).reshape(160,160)
        self.assertTrue(cols[100,80] and cols[100,79])
        self.assertFalse(cols[100,15])
        sites = np.array([[1,15,100],[1,80,100],[3,80,100]])
        np.testing.assert_array_equal(known_indices(sites,sites[1:],region),[1,2])
        with self.assertRaisesRegex(ValueError,"disagree"):
            known_indices(sites,sites[2:],region)

    def test_feature_inputs_and_validation(self):
        xyz = np.array([[6,0,0],[6.1,.2,0]],"f4")
        radar = np.zeros((1,7),"f4")
        radar[0,0] = 8.
        np.testing.assert_allclose(features(xyz,radar,0), features(xyz[::-1],radar,0))
        model = SimpleNamespace(inplace_predict=lambda x: np.where(x[:,6] > 0, .75,.25))
        p = predict(model,xyz,radar,0)
        self.assertEqual(p.max(),7500)
        view = dict(frame_id="0", filtered_radar=torch.tensor(radar), faulty_xyz=torch.tensor(xyz),
                    full_clean_xyz=torch.tensor(np.vstack((xyz,radar[:,:3]))))
        for result in calibrate([view],model).values():
            self.assertEqual(result["threshold"],.75)
            self.assertEqual(result["tile_iou"],1.)
            self.assertEqual(result["healthy_activation"],0.)

    def test_disjoint_scenes(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            manifest = dict(splits={})
            for s in ("train","val","test"):
                (path/s).mkdir()
                (path/s/"scene-0000.json").write_bytes(_json({"scene":s}))
                manifest["splits"][s] = [{"file":"scene-0000-00.tar"}]
            self.assertEqual(check_scenes(path,manifest)["val"][0],"val")
            (path/"test/scene-0000.json").write_bytes(_json({"scene":"val"}))
            with self.assertRaisesRegex(ValueError,"Overlapping"):
                check_scenes(path,manifest)

    def test_reports(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            rows = [dict(frame=str(i), scene=str(i), side="front", fault="partial_loss_30",
                         arms=self.example()) for i in range(2)]
            finish(path,{},rows)
            report = read(path/"results.json")
            delta = report["paired_vs_known"][0]
            self.assertAlmostEqual(delta["delta_pp"],-25.)
            np.testing.assert_allclose(delta["ci95_pp"],[-25,-25])
            self.assertTrue((path/"per_view.csv").is_file() and (path/"summary.csv").is_file())
