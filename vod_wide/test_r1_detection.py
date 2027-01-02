import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from . import r1_detection as r


class Paired(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.xyz = np.array([[1.,2.,3.]],"f4")
        self.xyzi = np.array([[1.,2.,3.,79.]],"f4")
        self.ids = {"val":["00001"]}
        for arm in r.ARMS:
            src = self.root/arm
            r.write(src/"ids.json",self.ids)
            r.write(src/"release.json",{})
            plan = dict(direct_radar=False, input_channels=148,loss_variant="wbce",
                        radar_frames=5,support=[6,1.6],supervision="full_clean_single_scan",gate="same")
            if arm==r.ARMS[1]:
                plan.update(arm=arm,intensity_weight=.1)
            r.write(src/"experiment.json",plan)
            r.write(src/"r2/results.json",dict(epoch=5,threshold=.3))
            (src/"r2/best_fault_area.ckpt").write_bytes(b"test")
            r.write(src/"repairs/policy.json",dict(r2=r.sha(src/"r2/best_fault_area.ckpt"),
                experiment=r.sha(src/"experiment.json"),frames=r.sha(src/"ids.json"),
                level=4,threshold=.3,epoch=5))
            fields = {"00001_4":self.xyz}
            if arm==r.ARMS[1]:
                fields["00001_4_xyzi"] = self.xyzi
            np.savez(src/"repairs/00000.npz",**fields)

    def test_paired(self):
        r.verify(self.root,self.ids,{})
        raw = np.array([[7.,6.,5.,90.]],"f4")
        scans = object.__new__(r.DetectorScans)
        with patch.object(r.Scans,"scan",return_value=raw):
            for name,intensity in zip(r.ARMS,[0,79]):
                scans.extras = r.additions(self.root/name,self.ids["val"])
                cloud = scans.scan("00001","0.200")
                np.testing.assert_array_equal(cloud[:1],raw)
                np.testing.assert_array_equal(cloud[1:,:3],self.xyz)
                self.assertEqual(cloud[1,3],intensity)
                with self.assertRaises(ValueError):
                    scans.scan("00001","clear")
            scans.extras = None
            self.assertIs(scans.scan("00001","clear"),raw)

    def test_reject_stale(self):
        src = self.root/r.ARMS[1]
        (src/"r2/best_fault_area.ckpt").write_bytes(b"other")
        with self.assertRaises(ValueError):
            r.verify(self.root,self.ids,{})

    def test_reject_misaligned(self):
        src = self.root/r.ARMS[1]
        np.savez(src/"repairs/00000.npz",**{"00001_4":self.xyz,"00001_4_xyzi":self.xyzi+1})
        with self.assertRaises(ValueError):
            r.additions(src,self.ids["val"])

    def test_report(self):
        meta = r.verify(self.root,self.ids,{})
        for i,k in enumerate(("clean","fog",*r.ARMS)):
            r.write(self.root/"det"/(k+".json"),dict(R40_moderate=dict.fromkeys((*r.CLASSES,"mAP"),float(i))))
        r.report(self.root,["det"],meta)
        with (self.root/"comparison.csv").open() as f:
            a,b = list(csv.DictReader(f))
        self.assertEqual(float(b["vs_r1_wbce_mAP_pp"]),1)
        self.assertEqual(float(b["gain_Car_pp"]),2)
