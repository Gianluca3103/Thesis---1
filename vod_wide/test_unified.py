"""Run with the private VoD overlay and wide model first on PYTHONPATH."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from models.radar_lidar_stage2.radar_ground_targets import RadarReconstruction
from vod_a import inputs, train
from vod_a.release import write, sha
from . import unified as u
from .run import grid_check


class Unified(unittest.TestCase):
    def setUp(self):
        grid_check()
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.site = np.array([[5,128,x] for x in (100,110,180,185)],"i4")
        self.k = inputs.gate_keys(self.site)
        self.xyz = u.pm.centers(self.k).astype("f4")
        self.active = np.zeros(u.TOTAL,bool)
        self.active[self.k[:3]]=True

    def test_only_targets_change(self):
        cache = self.root/"prepared"
        cache.mkdir()
        write(self.root/"assignment.json",dict(train=[["00001",4]],val=[["00001",4]]))
        write(cache/"ready.json",dict(cutoff=300,unsupported=[],plan={}))
        mask = np.zeros((20,256,256),bool)
        mask[tuple(self.site.T)] = True
        np.savez(cache/"00001.npz",target=self.k,ng=self.k[:2],observed=self.k[:1],
                 support=np.packbits(mask),radar=np.ones((3,7),"f4"))
        for split in ("train","val"):
            np.save(cache/(split+".npy"),np.ones((1,676),"f4"))
            old = train.FogRows(cache,split)[0]
            new = train.FogRows(cache,split,include_ground=True)[0]
            for key in ("fine_zyx","fault_p","filtered_radar","faulty_xyz"):
                self.assertTrue(torch.equal(old[key],new[key]))
            self.assertEqual(len(old["radar_target_xyz"]),2)
            self.assertTrue(torch.equal(new["radar_target_xyz"],train.xyz(self.k)))
            if split=="val":
                self.assertEqual(new["labels"][0],old["labels"][0])
                self.assertEqual(new["labels"][0]["missing_ng"],1)

    def test_ground_configuration(self):
        opt = SimpleNamespace(ground_reconstruction=RadarReconstruction.ablation("B"))
        identity = dict(training=dict(ground_ablation="B"))
        train.enable_ground(opt,identity,"experiment")
        self.assertFalse(opt.ground_reconstruction.remove_ground_from_target)
        self.assertEqual(opt.ground_reconstruction.active_penalty,0)
        self.assertEqual(identity["training"]["ground_ablation"],"A")

    def test_coverage(self):
        clean = self.xyz
        stats = u.counts(clean,clean[:1],dict(epoch26=clean[1:2],dual=clean[1:]),
                         self.active,np.array([False,False,True,True]))
        self.assertEqual(stats["measured"]["ground_missing"],2)
        self.assertEqual(stats["measured"]["ground_covered"],1)
        self.assertEqual(stats["epoch26"]["ground_hit"],0)
        self.assertEqual(stats["epoch26"]["non_ground_hit"],1)
        self.assertEqual(stats["dual"]["ground_hit"],2)
        with self.assertRaises(ValueError):
            u.counts(clean,clean[:1],dict(unified_fixed=clean[3:]),self.active,None)

    def test_comparison(self):
        src,out,dual = [self.root/x for x in ("src","out","dual")]
        for d in (src,out):
            (d/"repairs").mkdir(parents=True)
            write(d/"r2/results.json",dict(threshold=.5))
        write(src/"repairs/policy.json",{})
        write(dual/"source.json",dict(policy=sha(src/"repairs/policy.json")))
        write(dual/"selection.json",dict(epoch=23))
        write(dual/"export.json",dict(frames=1))
        np.save(dual/"00001.npy",self.xyz[1:])
        np.savez(src/"repairs/00000.npz",**{"00001_4":self.xyz[1:2]})
        np.savez(out/"repairs/00000.npz",**{"00001_4":self.xyz[1:3],
                 "00001_fixed":self.xyz[1:3],"00001_active":np.packbits(self.active)})
        scans = Mock()
        scans.scan.side_effect = lambda fid,beta: self.xyz if beta=="clear" else self.xyz[:1]
        with patch.object(inputs,"geometry",return_value=np.eye(4)),patch.object(
                inputs.raw,"clean_ground_mask",return_value=np.array([False,False,True,True])):
            u.compare(scans,src,out,["00001"],dual)
        with (out/"comparison.csv").open() as f:
            table = list(csv.DictReader(f))
        self.assertEqual(len(table),15)
        iou = {x["policy"]:float(x["iou"]) for x in table if x["region"]=="scene"}
        self.assertEqual(iou["epoch26"],.5)
        self.assertEqual(iou["unified_calibrated"],.75)
        self.assertEqual(iou["dual"],1.)
