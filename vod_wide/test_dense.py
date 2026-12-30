"""CPU tests against the staged full-range R2 source."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock

import numpy as np
import torch

from aura_fog import experiment_b_eval as ev
from vod_a import inputs, train
from vod_a.release import read, write
from . import dense, future as f, point_metrics as pm
from .run import grid_check


class Future(unittest.TestCase):
    def setUp(self):
        grid_check()

    def test_clip_pose_gaps_and_split(self):
        ids = {f"{i:05d}" for i in range(544,1320)}
        poses = {i:np.eye(4) for i in ids}
        self.assertEqual(f.window("01310",ids,poses),(["01311"],"clip"))
        self.assertEqual(f.window("00544",ids-{"00546"},poses),(["00545"],"split"))
        self.assertEqual(f.window("00544",ids,poses)[0], [f"{i:05d}" for i in range(545,555)])
        poses["00545"][0,3] = 4
        self.assertEqual(f.window("00544",ids,poses),([],"pose_jump"))
        poses["00545"] = None
        self.assertEqual(f.window("00544",ids,poses),([],"future_pose"))
        self.assertEqual(f.window("00545",ids,poses),([],"anchor_pose"))

    def test_odom_direction_and_label_rotation(self):
        with TemporaryDirectory() as name:
            path = Path(name)/"00001.txt"
            extrinsic = np.eye(4)
            extrinsic[1,3] = 1
            odom = np.eye(4)
            odom[0,3] = 1
            write(path,dict(odomToCamera=odom.ravel().tolist()))
            # pose files have one JSON object per line
            import json
            path.write_text(json.dumps(read(path))+"\n{}")
            np.testing.assert_array_equal(f.pose(path,extrinsic),odom@extrinsic)
            path.write_text("Car 1 0 0 0 0 0 0 2 2 4 2 1 5 -1.57079632679")
            box, = f.boxes(path,extrinsic,True)
            np.testing.assert_allclose(box.origin,[2,0,6])
            np.testing.assert_allclose(box.rotation,np.eye(3),atol=1e-10)
            path.write_text("")
            self.assertIsNone(f.pose(path,extrinsic))

    def test_moving_and_static_alignment(self):
        def box(x,token):
            return f.Box(token,np.array([x,0,0]),np.eye(3),np.ones(3))
        xyz = np.array([[10.5,0,0],[20.5,0,0],[28.,0,0],[7,0,0]])
        current = f.partition(xyz,[box(8,1)])
        future = f.partition(xyz,[box(10,1),box(20,2)])
        relative = np.eye(4)
        relative[0,3]=1
        result,count = f.align(future,current,relative,1)
        # Discard new object and background now within the anchor box.
        np.testing.assert_allclose(result,[[29,0,0],[8.5,0,0]])
        self.assertEqual(count,1)
        future = f.partition(xyz,[box(10,None),box(20,None)])
        np.testing.assert_allclose(f.align(future,current,relative,1)[0],[[29,0,0]])

    def test_visible_full_range_and_no_duplicates(self):
        origin = np.array([[1.,0,0]],"f4")
        clouds = [np.array([[11,0,0],[3,1,0],[42,1,0],[52,0,0],[5,1,-1.5]],"f4")]*5
        clouds += [np.array([[43,2,0]],"f4")]
        with patch.object(f,"plane_support",return_value=(np.array([0,0,-1.5]),None)):
            d,hidden,ok = f.additions(origin,clouds,np.eye(4),1)
        self.assertTrue(ok)
        self.assertEqual(hidden,5)
        self.assertEqual([len(d[k]) for k in ("ng5","ng10","full5","full10")],[2,3,3,4])
        self.assertTrue(set(d["ng5"]) < set(d["ng10"]))
        self.assertTrue(set(d["full5"]) < set(d["full10"]))

    def test_supervision_isolation(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            cache = folder/"prepared"
            cache.mkdir()
            fid = "00544"
            site = np.array([[10,128,100],[10,128,104]],"i4")
            mask = np.zeros((20,256,256),bool)
            mask[tuple(site.T)] = True
            k = inputs.gate_keys(site)
            write(folder/"assignment.json",dict(train=[[fid,4]],val=[[fid,4]]))
            write(cache/"ready.json",dict(cutoff=300,unsupported=[],plan={}))
            np.savez(cache/(fid+".npz"),target=k[:1],ng=k[:1],observed=k[:1],support=np.packbits(mask),
                     radar=np.ones((3,7),"f4"))
            for split in ("train","val"):
                np.save(cache/(split+".npy"),np.ones((1,inputs.GRID.size),"f4"))
            np.savez(folder/(fid+".npz"),full5=k[1:],ng5=k[1:])
            dense_labels = f.ExtraTargets(folder,5)
            base = train.FogRows(cache,"train")[0]
            modified = train.FogRows(cache,"train",extra_targets=dense_labels)[0]
            for field in ("fine_zyx","filtered_radar","faulty_xyz","fault_p"):
                self.assertTrue(torch.equal(base[field],modified[field]))
            for field in ("full_clean_xyz","radar_target_xyz"):
                self.assertEqual((len(base[field]),len(modified[field])),(1,2))
            with self.assertRaises(ValueError):
                train.FogRows(cache,"val",extra_targets=dense_labels)
            self.assertEqual(len(train.FogRows(cache,"val")[0]["radar_target_xyz"]),1)


class Geometry(unittest.TestCase):
    def test_distances_and_direction(self):
        clean = np.array([[0,0,0],[1,0,0]],float)
        pred = np.array([[.2,0,0],[1.3,0,0],[9,0,0]])
        r = pm.summarize(pm.compare(clean,pred,{})["measured"])
        self.assertAlmostEqual(r["accuracy_0p2"],1/3)
        self.assertAlmostEqual(r["completeness_0p2"],1/2)
        self.assertAlmostEqual(r["fscore_0p2"],.4)
        self.assertAlmostEqual(r["fscore_0p4"],.8)
        self.assertAlmostEqual(r["chamfer_m"],(.25+8.5/3)/2)
        m = pm.compare(clean,pred[:0],{"fixed":clean})
        self.assertIsNone(pm.summarize(m["measured"])["chamfer_m"])
        self.assertEqual(pm.summarize(m["fixed"])["fscore_0p2"],1.)

    def test_single_scan_metrics_and_off_gate_errors(self):
        xyz = pm.centers(np.array([100001,300004,805002])).astype("f4")
        extra = {"r2":xyz[1:]}
        totals = dense.exact(xyz[:2],xyz[:1],extra)
        self.assertEqual(totals["r2"]["outside_fp"],1)
        self.assertEqual(totals["r2"]["area_hit"],totals["r2"]["area_union"])
        scores = pm.regions(xyz[:2],xyz[:1],extra)
        self.assertEqual(pm.summarize(scores["fault"]["r2"])["fscore_0p2"],1.)
        self.assertLess(pm.summarize(scores["scene"]["r2"])["fscore_0p2"],1.)

    def test_geometry_uses_existing_predictions(self):
        site = np.array([[10,128,100],[10,128,101],[10,128,102]],"i4")
        k = inputs.gate_keys(site)
        row = dict(frame_id="10",fine_zyx=torch.from_numpy(site),level=4,
                   labels=ev.describe(k[:1],k,k,site))
        class Items(list):
            split = "val"
        class Loader(list):
            dataset = Items([row])
        observer = Mock()
        observer.finish.return_value = []
        values = [(np.array([.9,.499,.5],"f4"),np.array([False,True,True]))]
        with patch.object(ev,"safe_inference",return_value=(values,(.1,.2,2,2))) as call:
            result = ev.evaluate(Loader([[row]]),Mock(),None,None,None,None,None,point_metrics=observer)
            call.assert_called_once()
            self.assertEqual(result["wbce"],.1)
            np.testing.assert_array_equal(observer.observe.call_args.args[1],k[2:])
            observer.finish.assert_called_once_with(1)

    def test_best_checkpoint_and_validation_cadence(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            args = SimpleNamespace(cache=folder,out=folder,settings=SimpleNamespace(lr=.01,ema_decay=.999),
                                   work=None,sites=1,extra_targets=True,target_digest="train-only")
            write(folder/"ready.json",dict(cutoff=500,plan=dict(radar_frames=5,assignments="a")))
            opt = SimpleNamespace(mse_weight=1.,bce_weight=1.)
            decoder = torch.nn.Linear(1,1)
            calls = []
            args.geometry = lambda i: calls.append(i) or i
            score = dict(fixed=dict(fault_area_iou=.3,scene_iou=.5,input_fault_area_iou=.25,
                                    counts=Counter(views=1,missing=2),groups={}),
                         wbce=.25,x0_mse=.125,best_grid=dict(threshold=.5))
            def build(*args):
                return decoder,decoder,decoder,opt,None,dict(training={},dataset="abc")
            def empty(*args):
                yield from ()
            class Loader(list):
                sampler = SimpleNamespace(generator=torch.Generator())
            with patch.object(train.torch.cuda,"is_available",return_value=True), \
                 patch.object(train,"build_spconv",side_effect=build), \
                 patch.object(train,"ProbabilityR2",side_effect=lambda x:x), \
                 patch.object(train,"FaultInputs"),patch.object(train,"ema_copy",return_value=decoder), \
                 patch.object(train,"loader",return_value=Loader()),patch.object(train,"batches",side_effect=empty), \
                 patch.object(train.core,"_epoch",return_value=dict(total_loss=.5,generated_bce=.4,x0_mse=.1)), \
                 patch.object(train,"evaluate",return_value=score) as val:
                train.main(args)
                train.main(args)
                self.assertEqual(val.call_count,7)
                self.assertEqual(calls,[5,"best"])
                self.assertEqual(read(folder/"results.json")["epoch"],1)
                self.assertEqual([e["val"]["total_loss"] for e in read(folder/"history.json")],[.375]*6)

    def test_official_report_restart_and_matching_baseline(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            source = root/"prior"
            out = root/"radar5/future5"
            fid = "00001"
            xyz = pm.centers(np.array([300004,805002])).astype("f4")
            for p in (out,source):
                write(p/"ids.json",dict(val=[fid]))
                write(p/"r2/results.json",dict(threshold=.4,epoch=9 if p==out else 4))
            write(source/"release.json",{})
            write(out/"r2/best_fault_area.ckpt",{})
            write(source/"prepared/ready.json",{})
            write(source/"repairs/policy.json",dict(threshold=.4,ready=dense.sha(source/"prepared/ready.json"),
                  frames=dense.sha(source/"ids.json")))
            np.savez(source/"repairs/00000.npz",**{fid+"_4":xyz[1:]})
            scans = Mock()
            scans.scan.side_effect = lambda fid,beta: xyz if beta=="clear" else xyz[:1]
            with patch.object(dense,"Scans",return_value=scans),patch.object(dense,"load_net"), \
                 patch.object(dense,"settings"),patch.object(inputs,"geometry",return_value=np.eye(4)), \
                 patch.object(dense.Fusion,"load",return_value=(None,Mock())), \
                 patch.object(dense,"setup",return_value=({"cutoff":500},{},"digest")), \
                 patch.object(dense,"predict",return_value=(xyz[:0],xyz[1:])) as infer:
                for _ in range(2):
                    dense.evaluate(None,source,out,root,5,5)
                infer.assert_called_once()
            rows = {r["policy"]:r for r in read(out/"official.json") if r["region"]=="fault"}
            self.assertEqual(rows["fixed"]["fault_area_iou"],0.)
            self.assertEqual(rows["calibrated"]["fault_area_iou"],1.)
            self.assertEqual(rows["single_calibrated"]["selected_epoch"],4)
            self.assertEqual(rows["calibrated"]["selected_epoch"],9)
            dense.results(root)
            self.assertTrue((root/"comparison.csv").is_file())

    def test_official_predictions_no_clean_or_future_data(self):
        scans = Mock()
        scans.scan.return_value = np.ones((3,4),"f4")
        sites = np.array([[10,128,100],[10,128,102]],"i4")
        k = inputs.gate_keys(sites)
        with patch.object(inputs,"geometry",return_value=np.eye(4)), \
             patch.object(inputs,"support",return_value=(np.ones((6,7),"f4"),sites)), \
             patch.object(inputs,"measurement",return_value=(k[:1],np.ones(1))), \
             patch.object(inputs,"predict",return_value=np.ones((1,inputs.GRID.size),"f4")), \
             patch.object(dense,"safe_inference",return_value=(
                 [(np.array([1.,.51]),np.array([False,True]))],None)):
            fixed,tuned = dense.predict(scans,"00001",20,(),500,(),.6)
            self.assertEqual((len(fixed),len(tuned)),(1,0))
            scans.scan.assert_called_once_with("00001","0.200")
