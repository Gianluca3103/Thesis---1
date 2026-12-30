"""Exercise full-range gate preparation, training loader, held-out scoring and resume on CPU."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from vod_a.release import read, write
from vod_a.train import FogRows
from . import expanded as ex, expanded_eval as ev, expanded_report as rep
from .test_narrow import cloud
from .run import grid_check


class ExpandedGate(unittest.TestCase):
    def setUp(self):
        grid_check()
        self.site = np.array([[10,128,100]],np.int32)
        # Only the first cell lies exactly 3.2 m away from x=116.
        self.radar = cloud(self.site+[[0,0,0],[1,0,1],[1,1,1],[1,0,2],[1,0,3],[1,0,4]])
        self.p = np.ones(ex.inputs.GRID.size,np.float32)

    def test_radius_distinct_cells_coverage_and_probabilities(self):
        raw = ex.inputs.raw
        visible = np.zeros(ex.SHAPE,bool)
        visible[5:15,118:140,70:131] = True
        sites = np.argwhere(visible).astype(np.int32)
        tiles = ex.inputs.GRID.tile(ex.inputs.gate_keys(sites))
        def query(points, prob):
            return ex.expand(points,np.eye(4),[5],prob,5000,filtered_count=6,with_reference=True)
        with patch.object(ex,"candidates",return_value=(sites,tiles)):
            self.assertFalse(len(query(np.repeat(self.radar[:5],10,axis=0),self.p)[0]))
            wide, old = query(self.radar,self.p)
            direct = raw.gate_coordinates(self.radar,{"kind":"full_scan"},visible)
            np.testing.assert_array_equal(wide[old],direct)
            with patch.object(raw,"RADIUS",3.2):
                direct = raw.gate_coordinates(self.radar,{"kind":"full_scan"},visible)
            np.testing.assert_array_equal(wide,direct)
            self.assertGreater(len(wide),int(old.sum()))
            self.assertTrue(np.any((wide==[10,128,116]).all(1)))
            self.assertFalse(np.any((wide==[10,128,117]).all(1)))
            prob = self.p.copy()
            prob[::2] = .12
            subset,_ = query(self.radar,prob)
            np.testing.assert_array_equal(subset,ex.inputs.select_sites([5],wide,prob,5000)["fine_zyx"])
            self.assertEqual(len(query(self.radar,prob*0)[0]),0)
            self.assertEqual(len(ex.expand(self.radar,np.eye(4),[],self.p,0,filtered_count=6)),0)

    def test_both_cached_histories_and_measured_lock(self):
        for n in (5,20):
            with TemporaryDirectory() as name:
                root = Path(name)
                folder,source = root/"gates",root/"study"
                folder.mkdir()
                parent,cache = root/"mild",source/"prepared"
                (parent/"prepared").mkdir(parents=True)
                cache.mkdir(parents=True)
                fid = "00222"
                write(source/"assignment.json",dict(train=[[fid,4]],val=[[fid,4]]))
                write(cache/"ready.json",dict(cutoff=300,unsupported=[],plan=dict(reuse_from=str(parent))))
                radar = self.radar.copy()
                radar[0,6] = 1-n
                label = "radar_5frames" if n==5 else "radar_20frames_verified_doppler_radial"
                scans = SimpleNamespace(vod=root,radar=root/"radar_5frames/training")
                files = root/label/"training/velodyne"
                files.mkdir(parents=True)
                radar.tofile(files/(fid+".bin"))
                filtered,old = ex.inputs.support(scans,fid,np.eye(4),n)
                mask = np.zeros(ex.SHAPE,bool)
                mask[tuple(old.T)] = True
                ng = ex.inputs.gate_keys(self.site+[[0,0,0],[0,0,12]])
                np.savez(parent/"prepared"/(fid+".npz"),support=np.packbits(mask),ng=ng,target=ng,radar=filtered)
                np.savez(cache/(fid+".npz"),observed=ng[:1])
                with patch.object(ex.inputs,"source",return_value=scans),patch.object(ex.inputs,"geometry",return_value=np.eye(4)):
                    def build():
                        return ex.build_one((fid,self.p),vod=root,source=source,folder=folder,n=n,cutoff=300,parent=parent)
                    c = build()
                    self.assertEqual(build(),c)
                    self.assertGreater(c["eligible"],c["original"])
                    self.assertEqual((c["original_hits"],c["covered"]),(0,1))
                for split in ("train","val"):
                    np.save(cache/(split+".npy"),self.p[None])
                    row = FogRows(cache,split,ex.Expanded(folder,"test"))[0]
                    self.assertEqual(len(row["fine_zyx"]),c["sites"])
                    self.assertEqual(len(row["fault_p"]),c["sites"])
                    np.testing.assert_array_equal(row["filtered_radar"],filtered)
                    if split=="val":
                        fixed,valid,_ = row["labels"]
                        self.assertEqual((fixed["covered"],fixed["missing"]),(1,1))
                        self.assertEqual(int(valid.sum()),c["eligible"])

    def test_held_out_resume_and_table(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            out,source = root/"radar5",root/"original/radar5"
            write(out/"ids.json",{"val":["1"]})
            write(out/"release.json",{})
            write(out/"r2/results.json",{"threshold":.35})
            write(out/"r2/best_fault_area.ckpt",{})
            write(source/"repairs/policy.json",{})
            sites = self.site+np.arange(4)[:,None]
            xyz = cloud(sites)[:,:3]
            keys = ex.inputs.gate_keys(sites)
            np.savez(source/"repairs/00000.npz",**{"1_4":xyz[1:2]})
            arm = SimpleNamespace(scans=SimpleNamespace(scan=lambda *_: xyz),ids=["1"],info={"threshold":.4})
            data = (xyz[1:],keys[1:2],keys[:1],sites,np.array([True,True,False,False]),np.eye(4))
            with patch.object(ev,"Arm",return_value=arm),patch.object(ev,"load_net"), \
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
            self.assertEqual(len((root/"comparison_radar5.csv").read_text().splitlines()),3)
            results = read(out/"reconstruction.json")
            old,control,new = (results[k] for k in ev.ARMS)
            self.assertEqual(old["fault_area_iou"],control["fault_area_iou"])
            self.assertEqual(new["counts"]["extra_hit"],2)
            self.assertEqual(new["fault_area_iou"],1.)
            self.assertEqual(new["fault_gain_pp"],75.)
            with self.assertRaises(ValueError):
                ev.compare(keys[:1],keys,keys,sites,data[4],(keys[:1],keys[1:],keys[1:]))

    def test_oom_retry_before_optimizer_step(self):
        model = torch.nn.Linear(1,1)
        model.k_reuse = False
        calls = []
        def backward(rows,decoder,net,microbatch_size):
            calls.append(rows)
            x = net(torch.ones(1,1)).sum()
            x.backward()
            if len(calls)==1:
                raise torch.cuda.OutOfMemoryError("synthetic")
            return 42
        rows = [dict(frame_id="4"),dict(frame_id="5")]
        self.assertEqual(ex.memory_fallback(backward)(rows,None,model,microbatch_size=1),42)
        self.assertEqual(calls,[rows,rows])
        self.assertEqual(model.weight.grad.item(),1.)


if __name__=="__main__":
    unittest.main()
