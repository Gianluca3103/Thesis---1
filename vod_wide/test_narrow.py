"""Run with the L4-only staged model first on PYTHONPATH."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from aura_fog.radius_model import paired_noise
from aura_fog.r2_compare import core
from vod_a.release import read, write
from vod_a.train import FogRows
from . import narrow as n, narrow_eval as ev, narrow_report as rep


def cloud(zyx):
    points = np.zeros((len(zyx),7),np.float32)
    points[:,:3] = n.inputs.raw.LOW + (zyx[:,::-1]+.5)*n.inputs.raw.VOXEL
    return points


class NarrowGate(unittest.TestCase):
    def setUp(self):
        n.grid_check()
        self.site = np.array([[10,128,100]],np.int32)
        self.radar = cloud(self.site + [[0,0,0],[1,0,0],[0,1,0],[0,0,1],[0,0,2],[0,0,4]])

    def test_radius_distinct_cells_and_boundary(self):
        self.assertTrue(n.narrow_mask(self.radar,self.site)[0])
        self.assertFalse(n.narrow_mask(np.repeat(self.radar[:5],10,axis=0),self.site)[0])
        self.assertFalse(n.narrow_mask(self.radar[:0],self.site)[0])
        further = self.radar.copy()
        further[-1,0] += .2
        self.assertFalse(n.narrow_mask(further,self.site)[0])
        self.assertEqual(len(n.narrow_mask(self.radar,self.site[:0])),0)
        footprint = np.zeros(n.DIMS[::-1],bool)
        footprint[7:14,120:136,92:108] = True
        raw = n.inputs.raw
        wide = raw.gate_coordinates(self.radar,{"kind":"full_scan"},footprint)
        with patch.object(raw,"RADIUS",.8):
            direct = raw.gate_coordinates(self.radar,{"kind":"full_scan"},footprint)
        np.testing.assert_array_equal(wide[n.narrow_mask(self.radar,wide)],direct)
        self.assertGreater(len(wide),len(direct))

    def test_paired_noise_and_probability(self):
        row = dict(frame_id="6",fine_zyx=torch.arange(12).reshape(4,3),fault_p=torch.arange(4))
        net = SimpleNamespace(diffusion_channels=3)
        def noise(k):
            a = torch.empty((k,0))
            return core._frame_noise(net,a,a,["6"],3103,[k])
        base = noise(4)
        n.restrict(row,np.array([False,True,False,True]))
        with paired_noise([row]):
            torch.testing.assert_close(noise(2),base[[1,3]])
        self.assertEqual(row["fault_p"].tolist(),[1,3])

    def test_train_cache_and_labels(self):
        for history in (5,20):
            with TemporaryDirectory() as d:
                base = Path(d)
                folder, source = base/"gates",base/"L4"
                folder.mkdir()
                old = base/"original/prepared"
                old.mkdir(parents=True)
                active = source/"prepared"
                active.mkdir(parents=True)
                fid = "00015"
                write(source/"run.json",dict(reuse_from=str(old.parent)))
                write(source/"assignment.json",dict(train=[[fid,4]],val=[[fid,4]]))
                write(active/"ready.json",dict(cutoff=300,unsupported=[],plan=dict(reuse_from=str(old.parent))))
                radar = self.radar.copy()
                radar[0,6] = 1-history
                folder_name = "radar_5frames" if history==5 else "radar_20frames_verified_doppler_radial"
                scans = SimpleNamespace(vod=base,radar=base/"radar_5frames/training")
                files = base/folder_name/"training/velodyne"
                files.mkdir(parents=True)
                radar.tofile(files/(fid+".bin"))
                filtered, wide = n.inputs.support(scans,fid,np.eye(4),history)
                mask = np.zeros(n.DIMS[::-1],bool)
                mask[tuple(wide.T)] = True
                ng = n.inputs.gate_keys(self.site)
                np.savez(old/(fid+".npz"),support=np.packbits(mask),ng=ng,target=ng,radar=filtered)
                np.savez(active/(fid+".npz"),observed=ng+10000)
                p = np.ones((1,n.inputs.GRID.size),np.float32)
                with patch.object(n.inputs,"source",return_value=scans), patch.object(n.inputs,"geometry",return_value=np.eye(4)):
                    def build():
                        return n.build_one((fid,p[0]),vod=base,source=source,folder=folder,n=history,cutoff=300)
                    c = build()
                    self.assertEqual(build(),c)
                self.assertGreater(c["wide"],c["narrow"])
                self.assertEqual(c["narrow_ng"],1)
                for split in ("train","val"):
                    np.save(active/(split+".npy"),p)
                    row = FogRows(active,split,n.Restriction(folder,"test"))[0]
                    self.assertEqual(len(row["fault_p"]),len(row["fine_zyx"]))
                    np.testing.assert_array_equal(row["fine_zyx"].numpy(),wide[n.narrow_mask(radar,wide)])
                    np.testing.assert_array_equal(row["filtered_radar"].numpy(),filtered)
                    if split=="val":
                        self.assertEqual(row["labels"][0]["covered_ng"],1)
                with self.assertRaises(ValueError):
                    n.Restriction(folder,"test").apply(row,fid)

    def test_shared_denominator_and_measurement_lock(self):
        sites = self.site+np.arange(4)[:,None]
        keys = n.inputs.gate_keys(sites)
        keep = np.array([True,True,False,False])
        def run(pred):
            return ev.compare(keys[:1],keys[:3],keys[:3],sites,keep,keys[1:],pred)
        c = run(keys[1:2])
        old, clip, fit = [ev.metrics(c[k]) for k in ev.ARMS]
        self.assertAlmostEqual(old["in_gate_ng_iou"],2/3)
        self.assertEqual(clip,fit)
        self.assertEqual(fit["in_gate_ng_iou"],1)
        self.assertEqual(fit["reference_1p6_ng_iou"],.5)
        self.assertEqual(fit["ng_gate_coverage"],.5)
        self.assertEqual(fit["additions_iou"],.5)
        for k in (0,2):
            with self.assertRaises(ValueError):
                run(keys[k:k+1])
        keep[:] = False
        miss = ev.metrics(run(keys[:0])[ev.ARMS[2]])
        self.assertIsNone(miss["in_gate_ng_iou"])
        self.assertEqual(miss["reference_1p6_ng_iou"],0)
        self.assertEqual(miss["counts"]["views"],1)

    def test_held_out_resume_and_table(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out,source = root/"radar5",root/"original/radar5"
            write(out/"ids.json",{"val":["1"]})
            write(out/"release.json",{})
            write(out/"r2/results.json",{"threshold":.35})
            write(out/"r2/best_fault_area.ckpt",{})
            write(source/"repairs/policy.json",{})
            wide = self.site+np.arange(4)[:,None]
            xyz = cloud(wide)[:,:3]
            keys = n.inputs.gate_keys(wide)
            np.savez(source/"repairs/00000.npz",**{"1_4":xyz[1:]})
            arm = SimpleNamespace(scans=SimpleNamespace(scan=lambda *_: xyz),ids=["1"],info={"threshold":.4})
            data = (xyz[1:2],keys[:1],wide,np.array([True,True,False,False]),np.eye(4))
            with patch.object(ev,"Arm",return_value=arm), patch.object(ev,"load_net"), \
                 patch.object(ev,"infer",return_value=data) as infer, \
                 patch.object(ev.inputs,"labels",return_value=(keys,keys)):
                for _ in range(2):
                    ev.evaluate(root,source,out,5,None,"test")
                self.assertEqual(infer.call_count,1)
            def scores(*args,score_dirs,levels,**kwargs):
                self.assertEqual(levels,(4,))
                for folder in score_dirs.values():
                    for tag in ("raw","repaired"):
                        write(folder/f"L4DR-4-{tag}.json",dict(AP_3d=dict(R40_moderate={"mAP":43.})))
            with patch.object(rep,"score",side_effect=scores):
                rep.report(root,source.parent,[5])
            self.assertEqual(len((root/"comparison_radar5.csv").read_text().splitlines()),4)
            self.assertEqual(read(out/"reconstruction.json")[ev.ARMS[1]]["counts"]["hit"],1)
