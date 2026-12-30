"""CPU tests for the independent REL implementation and the matched benchmark."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import zipfile

import numpy as np
import torch

from vod_a.release import EVAL, FILES, read, sha, write
from .model import (Backbone, InitialFusion, VirtualFusion, indices,
                    pack, unpack, voxelize, knn)
from .protocol import best_epoch, local_inputs, matched_ids, measurements
from .report import collect


class FusionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_cells(self):
        shape = (8, 16, 16)
        p = torch.tensor([[0., 0., -25.6, -3., .2], [0., 0., -25.6, -3., .4],
                          [1., 0., -25.6, -3., .5], [0., 51.2, 0., 0., .3]])
        c, f = voxelize(p, shape)
        self.assertEqual(c.tolist(), [[0,0,0,0], [1,0,0,0]])
        self.assertTrue(torch.allclose(f[:,3], torch.tensor([.3,.5])))
        self.assertTrue(torch.equal(c, unpack(pack(c, shape), shape)))
        _, valid = indices(torch.tensor([[-.1,0.,0.], [51.19,25.59,1.99], [1.,1.,2.]]),shape)
        self.assertEqual(valid.tolist(), [False, True, False])

    def test_initial_fusion_has_local_support(self):
        q = torch.tensor([[0,1,1,1], [0,1,1,20]])
        r = torch.tensor([[0,1,1,4]])
        layer = InitialFusion(2)
        with torch.no_grad():
            layer.value.weight.copy_(torch.eye(2))
        out = layer(q, torch.zeros(2,2), r, torch.ones(1,2), 1)
        self.assertEqual(out.tolist(), [[1.,1.], [0.,0.]])
        ids, mask = knn(q.float(), r.float(), 64, radius=8)
        self.assertEqual(ids.shape, (2,1))
        self.assertEqual(mask.tolist(), [[True], [False]])

    def test_aff_merges_duplicates_and_does_not_mix_scenes(self):
        fusion = VirtualFusion(2, 8)
        with torch.no_grad():
            for param in fusion.parameters():
                param.zero_()
        c = torch.tensor([[0,1,2,3], [1,1,2,3]])
        r = torch.tensor([[0,1,2,3], [0,1,2,3], [0,1,2,4]])
        out, feat = fusion.merge(c, torch.ones(2,2), r,
                                 torch.tensor([[2.,2.],[4.,4.],[7.,7.]]), (8,8,8), 2)
        self.assertEqual(out.tolist(), [[0,1,2,3], [0,1,2,4], [1,1,2,3]])
        self.assertEqual(feat[:,0].tolist(), [1.,3.5,.5])

    @staticmethod
    def points(n, channels):
        data = torch.rand(n, channels+1)
        data[:,0] = torch.arange(n)%2
        data[:,1:4] = data[:,1:4]*torch.tensor([45.,45.,4.])+torch.tensor([2.,-22.,-2.5])
        return data

    def test_backprop_both_stages(self):
        net = Backbone((16,32,32), (4,8,16), 4)
        output = net(self.points(180,4), self.points(80,7), 2)
        self.assertEqual(output.shape, (2,24,16,16))
        output.square().mean().backward()
        for v in net.virtual:
            grad = v.vlg[-1].weight.grad
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(float(grad[:3].norm()), 0.)
            self.assertGreater(float(grad[3:].norm()), 0.)

    def test_empty_and_separate_inference(self):
        net = Backbone((16,32,32), (4,8,16), 4).eval()
        lidar, radar = self.points(150,4), self.points(35,7)
        with torch.no_grad():
            for l,r in [(lidar, radar), (lidar, radar[:0]), (lidar[:0], radar),
                        (lidar[:0], radar[:0])]:
                together = net(l, r, 2)
                single = net(l[l[:,0]==0], r[r[:,0]==0], 1)
                self.assertTrue(torch.isfinite(together).all())
                self.assertTrue(torch.allclose(together[:1], single, atol=1e-5, rtol=1e-4))


class ProtocolTests(unittest.TestCase):
    def test_training_is_only_L4_and_five_radar_sweeps(self):
        scans = Mock()
        scans.radar5.return_value = np.zeros((5,7), dtype="f4")
        scans.radar5.return_value[:,6] = np.arange(-4,1)
        for beta in EVAL[:4]:
            with self.assertRaises(ValueError):
                measurements(scans, "00001", beta, True)
        scans.scan.assert_not_called()
        _, r = measurements(scans, "00001", "0.200", True)
        scans.scan.assert_called_once_with("00001", "0.200")
        self.assertEqual(r.shape, (5,7))
        scans.radar5.return_value[0,6] = -5
        with self.assertRaises(ValueError):
            measurements(scans, "00001", EVAL[4], True)

    def test_unsupported_buffer_and_official(self):
        ids = dict(train=list("abcd"), val=["e"])
        plan = dict(train=[["a",4],["b",4]], val=[["d",4]], buffer=["c"])
        self.assertEqual(matched_ids(ids, plan, ["b"]),
                         dict(train=["a"], tune=["d"], official=["e"], excluded=["b"], buffer=["c"]))
        for bad in ([["e",4]], [["a",4]], [["d",0]], [["d",4],["d",4]]):
            with self.assertRaises(ValueError):
                matched_ids(ids, dict(plan, val=bad), [])

    def test_selection_only_uses_tune(self):
        self.assertEqual(best_epoch([dict(epoch=i, tune={"mAP":s}, official={"mAP":100-s})
                                     for i,s in enumerate([20.,38.,38.,30.],1)]), 2)

    def test_local_zip_read_and_radar_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/"experiment_A"/"radar5"
            ids = dict(train=["00001","00080"], val=["00200"])
            plan = dict(train=[["00001",4]], val=[["00080",4]], buffer=[])
            for sensor,width in (("lidar",4),("radar_5frames",7)):
                folder = root/sensor/"training/velodyne"
                folder.mkdir(parents=True)
                for fid in ids["train"]+ids["val"]:
                    np.zeros((1,width), dtype="<f4").tofile(folder/(fid+".bin"))
            files, meta = {}, {}
            for beta in EVAL[1:]:
                folder = "_CVL_beta_"+beta
                path = root/(folder+".zip")
                with zipfile.ZipFile(path, "w") as archive:
                    for fid in ids["train"]+ids["val"]:
                        archive.writestr(folder+"/"+fid+".bin", np.ones(4, dtype="<f4").tobytes())
                files[path.name] = str(path)
                meta[path.name] = (path.stat().st_size, sha(path))
            write(source/"release.json", files)
            write(source/"assignment.json", plan)
            write(source/"ids.json", ids)
            run = dict(sweeps=5, beta=[EVAL[4]], geometry=[0,-25.6,-3,51.2,25.6,2],
                       release=sha(source/"release.json"), assignments=sha(source/"assignment.json"),
                       eval_beta=list(EVAL), buffer=19)
            write(source/"run.json", run)
            ready = dict(run=sha(source/"run.json"), assignments=run["assignments"], support=[6,1.6],
                         radar_frames=5, source=str(root), train_beta=[EVAL[4]])
            path = source/"prepared/ready.json"
            write(path,dict(plan=ready,unsupported=[]))
            with patch("vod_rel.protocol.splits", return_value=ids), patch.dict(FILES,meta):
                scans, groups = local_inputs(root,source)
                self.assertEqual(groups["train"], ["00001"])
                self.assertTrue(measurements(scans,"00001","0.200",True)[0].all())
                from vod_a.release import archive
                archive(files["_CVL_beta_0.200.zip"], os.getpid()).close()
                archive.cache_clear()
                write(path,dict(plan=dict(ready,radar_frames=20),unsupported=[]))
                with self.assertRaises(ValueError):
                    local_inputs(root,source)

    def test_matched_comparison_and_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)/"B"
            old = Path(tmp)/"A/radar5"
            write(base/"split.json", dict(official=["e"]))
            write(old/"ids.json", dict(val=["e"]))
            write(old/"run.json", {})
            write(old/"release.json", {})
            write(old/"repairs/policy.json", {})
            scoring = sha(Path(__file__).parents[1]/"vod_a/scores.py")
            common = dict(config="test", scoring=scoring, frames=1296, ids=sha(old/"ids.json"))
            for arm, level in [("rel",60), ("l4dr",55)]:
                folder = base/arm/"seed42"
                write(folder/"experiment.json", dict(config="test",scoring=scoring,seed=42,arm=arm,
                      split=sha(base/"split.json"), source=sha(old/"run.json"), epochs=1,
                      workers=4, batch=8, code={}, detector="test",
                      release=sha(old/"release.json"), training_beta="0.200", sweeps=5))
                write(folder/"history.json", [dict(epoch=1, tune=dict(mAP=level))])
                (folder/"best.pth").write_bytes(b"test")
                for i, beta in enumerate(EVAL):
                    write(folder/f"L{i}.json", dict(**common, arm=arm, seed=42, beta=beta, epoch=1,
                        checkpoint=sha(folder/"best.pth"), AP_3d=self.values(level)))
            for i, beta in enumerate(EVAL):
                for mode in ("raw", "repaired"):
                    p = old/"scores"/f"L4DR-{i}-{mode}.json"
                    write(p, dict(**common, arm=mode, detector="L4DR", beta=beta,
                        checkpoint=FILES["VoD_KITTI.pth"][1], AP_3d=self.values(40),
                        repairs=sha(old/"repairs/policy.json") if mode=="repaired" else None))
            rows = collect(base, old, 42)
            self.assertEqual(len(rows),20)
            self.assertEqual(rows[-2]["minus_R2_5_frozen_L4DR_pp"],20.)
            self.assertEqual(rows[-2]["minus_L4DR_retrained_pp"],5.)
            write(p, dict(read(p), ids="other"))
            with self.assertRaisesRegex(ValueError, "ids"):
                collect(base, old, 42)

    @staticmethod
    def values(value):
        return dict(R40_moderate=dict(Car=value, Pedestrian=value, Cyclist=value, mAP=value))


if __name__ == "__main__":
    unittest.main()
