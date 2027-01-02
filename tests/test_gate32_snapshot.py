"""Test with staged L4 and scripts on PYTHONPATH. Repeat export tests with cc4f066 first."""
import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

import vod_a
import vod_gate32_snapshot as run
from vod_wide import expanded as ex, expanded_eval as ev, narrow_eval
from vod_wide.test_narrow import cloud
from vod_a.release import read, sha, write


class GateSnapshot(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.original = self.root/"training/radar5"
        self.out = self.root/"evaluation/radar5"
        self.source = self.root/"baseline/radar5"
        self.ids = {"val": ["00004"]}
        self.cache = self.source/"prepared"
        self.ready = dict(plan=dict(radar_frames=5, assignments="split"), unsupported=[], cutoff=2256)
        write(self.cache/"ready.json", self.ready)
        write(self.source/"ids.json", self.ids)
        write(self.source/"release.json", {})
        write(self.source/"repairs/policy.json", dict(threshold=.331))
        write(self.source/"r2/results.json", dict(epoch=26, threshold=.331))
        write(self.out/"ids.json", self.ids)
        write(self.out/"release.json", {})
        self.verified = patch.object(ex, "verified_source", return_value=(self.ready, {"val":[["00003",4]]}))
        self.verified.start()
        self.addCleanup(self.verified.stop)
        ex.verify(self.root, self.source, self.out, 5)
        self.gate = sha(self.out/"experiment.json")
        spec = dict(radius_m=3.2, min_voxels=6, restriction=self.gate,
                    gate_plan=sha(self.cache/"ready.json"), assignments="split")
        self.best = dict(weights="ema", epoch=7, score=.16, identity=dict(training=spec))
        (self.original/"r2").mkdir(parents=True)
        torch.save(self.best, self.original/run.BEST)
        self.digest = sha(self.original/run.BEST)

    def test_require_matched_five_sweep_ema(self):
        for change in ({"weights":"raw"}, {"epoch":0}):
            with self.assertRaises(ValueError):
                run.verify_best({**self.best, **change}, self.gate, self.ready, self.cache)
        for change in ({"radius_m":1.6}, {"restriction":"wrong"}, {"gate_plan":"changed"}):
            with patch.dict(self.best["identity"]["training"], change), self.assertRaises(ValueError):
                run.verify_best(self.best, self.gate, self.ready, self.cache)
        with patch.dict(self.ready["plan"], radar_frames=20), self.assertRaises(ValueError):
            run.verify_best(self.best, self.gate, self.ready, self.cache)

    def test_no_overwrite_or_partial_copy(self):
        with self.assertRaises(ValueError):
            run.snapshot(self.original, self.original, self.digest)
        with self.assertRaises(ValueError):
            run.snapshot(self.original, self.out, "changed")
        self.assertFalse((self.out/run.BEST).exists())
        path = run.snapshot(self.original, self.out, self.digest)
        path.write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            run.snapshot(self.original, self.out, self.digest)
        self.assertEqual(sha(self.original/run.BEST), self.digest)

    def test_calibrate_once_resume_export_and_guard_pairs(self):
        write(self.original/"gates/00003.npz", {})
        sites = np.array([[10,128,100]],np.int32) + np.arange(4)[:,None]
        xyz = cloud(sites)[:,:3]
        keys = ex.inputs.gate_keys(sites)
        np.savez(self.source/"repairs/00000.npz", **{"00004_4":xyz[1:2]})
        fake_arm = SimpleNamespace(scans=SimpleNamespace(scan=lambda *_: xyz),ids=self.ids["val"],
                                   info={"threshold":.331})
        pred = xyz[1:], keys[1:2], keys[:1], sites, np.array([True,True,False,False]), np.eye(4)
        tuning = {"best_grid":{"threshold":.372}}
        with patch.object(run,"splits",return_value=self.ids), patch.object(ex,"settings"), \
                patch.object(ex.train,"loader") as loader, patch.object(ex.train,"main") as trainer, \
                patch.object(narrow_eval,"load_net",return_value=(None,)*7), \
                patch.object(ex.train,"evaluate",autospec=True,return_value=tuning) as evaluate, \
                patch.object(ev,"Arm",return_value=fake_arm), patch.object(ev,"load_net"), \
                patch.object(ev,"infer",return_value=pred) as infer, \
                patch.object(ev.inputs,"labels",return_value=(keys,keys)):
            for _ in range(2):
                run.export(self.root,self.source,self.original,self.out,self.digest)
            trainer.assert_not_called()
            loader.assert_called_once()
            self.assertEqual(loader.call_args.args[1], "val")
            self.assertTrue(evaluate.call_args.kwargs["sweep"])
            evaluate.assert_called_once()
            infer.assert_called_once()
            self.assertEqual(infer.call_args.args[-1], .372)
        self.assertFalse((self.original/"r2/results.json").exists())
        self.assertEqual(read(self.out/"r2/results.json")["epoch"],7)
        run.detector_inputs(self.source,self.out,self.ids)
        (self.source/"repairs/00000.npz").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            run.detector_inputs(self.source,self.out,self.ids)

    def test_only_recover_validation_gates(self):
        self.ready.update(unsupported=["00001"])
        self.ready["plan"]["reuse_from"] = "previous"
        np.save(self.cache/"val.npy",np.array([[.4],[.9]]))
        with patch.object(ex, "build_one") as build:
            mask = run.calibration_gates(ex,self.root,self.source,self.original,self.out,
                                         self.ready,[["00001",4],["00002",4]],self.gate)
        build.assert_called_once()
        frame, prob = build.call_args.args[0]
        self.assertEqual((frame, float(prob[0])), ("00002", .9))
        self.assertEqual(mask.directory, self.out/"gates")

    def test_report_per_class_and_deltas(self):
        write(self.out/"reconstruction.json",{arm:dict(fault_area_iou=.21) for arm in run.ARMS})
        write(self.out/"r2/results.json",dict(epoch=7,threshold=.372))
        for det in run.DETECTORS:
            for arm, value in zip(run.ARMS, [47.,49.]):
                for suffix, score in (("0-raw",80.),("4-raw",26.),("4-repaired",value)):
                    ap = dict(Car=score-3,Pedestrian=score,Cyclist=score+3,mAP=score)
                    write(self.out.parent/"detection"/arm/f"{det}-{suffix}.json",
                          dict(AP_3d=dict(R40_moderate=ap)))
        run.report(self.source,self.out,run.DETECTORS)
        with (self.out.parent/"comparison.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows),8)
        self.assertEqual(float(rows[3]["Car_vs_1p6_pp"]),2.)
        self.assertEqual(float(rows[7]["mAP_vs_fog_pp"]),23.)
        self.assertEqual(rows[7]["epoch"],"7")

    def test_detector_order_frozen_only_and_resume(self):
        from vod_wide import score
        if not Path(score.__file__).with_name("clean_detectors.py").exists():
            self.skipTest("Use the current detector package for this test")
        from vod_wide import clean_detectors
        det = Mock()
        det.__file__ = str(Path(vod_a.__file__).with_name("detectors.py"))
        def config(upstream, folder, scans, name):
            (folder/(name+".yaml")).write_text("frozen")
            return SimpleNamespace(DATA_CONFIG=SimpleNamespace(POINT_CLOUD_RANGE=score.EXTENT))
        det.config.side_effect = config
        det.VoD.side_effect = lambda *a: SimpleNamespace(added=None)
        det.annotations.return_value = [{"annos": {}}]
        weights = self.root/"frozen.pth"
        weights.write_bytes(b"fixture")
        for i, folder in enumerate((self.source,self.out)):
            write(folder/"release.json", {"VoD_KITTI.pth":str(weights)})
            write(folder/"repairs/policy.json", {"arm": i})
            np.savez(folder/"repairs/00000.npz", **{"00004_4":np.full((1,3),i+1,"f4")})
        calls = []
        def predict(model, data, workers, batch):
            calls.append((data.beta, None if data.added is None else data.added["00004"][0,0]))
            return len(calls), {}
        det.trainer.predict.side_effect = predict
        det.ap.side_effect = lambda gt, value: {
            "R40_moderate": dict.fromkeys((*run.CLASSES,"mAP"), float(value))}
        loader = Mock(return_value=(Mock(), weights, det.VoD))
        with patch.object(run,"splits",return_value=self.ids), patch.object(run,"detector_inputs",return_value={}), \
                patch.dict(os.environ,VOD=str(self.root),DETECTOR=str(self.root)), \
                patch.object(vod_a,"detectors",det,create=True), patch.object(score,"Scans"), \
                patch.object(score,"clean",side_effect=AssertionError("training path")), \
                patch.object(clean_detectors,"frozen_loader",return_value=loader):
            for name in run.DETECTORS*2:
                run.detect(self.root,self.root,self.source,self.out,name)
        self.assertEqual(calls, [("clear",None),("0.200",None),("0.200",1),("0.200",2)]*2)
        self.assertEqual(loader.call_count,2)
        det.train_clean.assert_not_called()


if __name__ == "__main__":
    unittest.main()
