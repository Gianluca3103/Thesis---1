"""Calibration fixtures with synthetic points, scores and detector predictions."""
import csv
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch, Mock

import numpy as np
import vod_a
from vod_a.release import write, read
from . import ap_points as pt, ap_detection as ap


class TestAP(unittest.TestCase):
    def test_grid_and_pairing(self):
        cuts = ap.grid(.148)
        self.assertEqual(len(cuts), 20)
        self.assertIn(148, cuts)
        self.assertIn(500, cuts)
        curves = dict(first={100:7., 200:1.}, second={100:3., 200:8.})
        choice = ap.select(curves)
        self.assertEqual(choice, dict(shared=100, individual=dict(first=100, second=200)))
        self.assertEqual(ap.select(dict(a={50:0., 500:0.}))["shared"], 500)
        del curves["first"][100]
        with self.assertRaises(ValueError):
            ap.select(curves)

    def test_preserve_offset_positions_and_exclude_measured(self):
        xyz = np.asarray([[1.011, 2., 3.03], [10., 4.1, 0.]], dtype="f4")
        cloud = pt.pack(xyz, np.array([.04,.05,.99,.5], "f4"), np.array([1,1,0,1],bool))
        np.testing.assert_array_equal(pt.threshold(cloud, 50), xyz)
        np.testing.assert_array_equal(pt.threshold(cloud, 500), xyz[1:])
        self.assertEqual(pt.threshold(cloud, 950).shape, (0,3))
        with self.assertRaises(ValueError):
            pt.threshold(cloud, 1)

    def test_no_overlap(self):
        ids = dict(train=["1","2"],val=["3"])
        plan = dict(train=[["1",4]], val=[["2",4]])
        self.assertEqual(pt.inner_frames(ids, plan, {"unsupported":[]}), ["2"])
        for bad in ("1","3"):
            plan["val"] = [[bad,4]]
            with self.assertRaises(ValueError):
                pt.inner_frames(ids, plan, {"unsupported":[]})

    def test_two_phase_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root/"detection_ap"
            src = root/"experiment_A_l4dr_L4_only_v1/radar5"
            write(src/"prepared/ready.json", dict(unsupported=[]))
            write(src/"assignment.json", dict(train=[["1",4]], val=[["2",4]]))
            ids = dict(train=["1","2"],val=["3"])
            for part, fid in [("inner","2"),("official","3")]:
                for arm in ap.TRIALS:
                    folder = dest/arm/part
                    write(folder/"manifest.json", dict(split=part, arm=arm, frames=[fid],
                          source=dict(threshold=.5)))
                    np.savez(folder/"00000.npz", **{fid:np.array([[1.,0.,0.,.35]],"f4")})
            det = Mock()
            det.annotations.return_value = [{"annos":{}}]
            det.trainer.predict.side_effect = lambda model,data,w,b: ([
                len(data.added[next(iter(data.added))]) if data.added else 0],None)
            names = ["L4DR","PP_lidar"]
            def run(name, part):
                def metric(gt, values):
                    score = float(values[0])*10 if name=="L4DR" else (1-float(values[0]))*2
                    return {"R40_moderate":dict.fromkeys((*ap.CLASSES,"mAP"), score)}
                det.ap.side_effect = metric
                dataset = lambda *a:NS(training=False, vod_infos=[{}])
                with patch.object(vod_a, "detectors", det, create=True), \
                        patch.object(ap, "load", return_value=(None,None,None,dataset,{})):
                    ap.evaluate(root, root, name, None, ids, None, 1, part)
            for name in names:
                run(name,"inner")
            self.assertFalse((dest/"L4DR/official").exists())
            ap.choose(dest, names)
            choice = read(dest/"selection.json")["trials"]["wbce"]
            self.assertEqual(choice["shared"],350)
            self.assertEqual(choice["individual"]["PP_lidar"],950)
            for name in names:
                run(name,"official")
            calls = det.trainer.predict.call_count
            self.assertEqual(calls, 2*19*3 + 4 + 3 + 6)
            run("PP_lidar","official")
            self.assertEqual(calls,det.trainer.predict.call_count)
            ap.report(dest)
            with (dest/"comparison.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows),6)
            self.assertEqual(rows[-1]["own_mAP"], "2.0")
            self.assertEqual(rows[-1]["shared_mAP"], "0.0")

    def test_pp_resumes_only_when_needed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/"clean_detectors_v1/detectors/PP_lidar-clean.pth"
            path.parent.mkdir(parents=True)
            path.touch()
            done = (path, {}, {"epoch":80})
            with patch.object(vod_a,"detectors",Mock(),create=True), \
                    patch("vod_wide.clean_detectors.pointpillars_state",
                          side_effect=[RuntimeError("partial"),done,done]), \
                    patch("vod_wide.clean_detectors.train_pp") as fit:
                for _ in range(2):
                    ap.ensure_pp(root,root,root,{},None,2)
                fit.assert_called_once()
