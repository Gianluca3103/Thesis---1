"""CPU tests for the private transfer and isolated 5090 benchmark."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock

from . import benchmark as b, files as f


class Pod(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.ssd = self.folder/"ssd"
        self.src = self.ssd/f.SOURCE
        self.vod = self.ssd/f.VOD
        (self.vod/"radar_5frames/training/velodyne").mkdir(parents=True)
        for path, state in {
            "prepared/ready.json":dict(plan=dict(source=str(self.vod),reuse_from=str(self.ssd/f.PARENT),
                train_beta=["0.200"],radar_frames=5,support=[6,1.6]),unsupported=["00001"]),
            "r2/results.json":dict(epoch=26),
            "assignment.json":dict(train=[["00000",4],["00001",4]],val=[["00002",4]]),
            "ids.json":dict(train=["00000","00001","00002"],val=[f"{i:05d}" for i in range(10,1306)])
        }.items():
            (self.src/path).parent.mkdir(parents=True,exist_ok=True)
            (self.src/path).write_text(json.dumps(state))

    def test_required(self):
        files = set(f.required(self.ssd))
        self.assertIn(f.VOD/"lidar/training/velodyne/00002.bin",files)
        self.assertNotIn(f.VOD/"lidar/training/velodyne/00000.bin",files)
        self.assertIn(f.VOD/"radar_5frames/training/velodyne/00010.bin",files)
        self.assertIn(f.PARENT/"prepared/00000.npz",files)
        self.assertNotIn(f.SOURCE/"prepared/00001.npz",files)
        self.assertEqual(len([s for s in files if s.parent.name=="repairs" and s.suffix==".npz"]),27)
        self.assertEqual(len([s for s in files if s.suffix==".ckpt"]),5)
        self.assertFalse(any("image_2" in str(s) or s.suffix==".zip" or "radar20" in str(s) for s in files))

    def test_reject_modified(self):
        with patch.object(f,"required",return_value=[f.SOURCE/"assignment.json"]):
            f.manifest(self.ssd,self.folder)
            f.verify(self.ssd,self.folder/"manifest.json")
            (self.src/"assignment.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"Transfer mismatch"):
                f.verify(self.ssd,self.folder/"manifest.json")
        with self.assertRaises(FileNotFoundError):
            f.checked(self.ssd,Path("../escape"))

    def test_inventory(self):
        with patch.object(f,"required",return_value=[f.SOURCE/"assignment.json"]):
            f.inventory(self.ssd)
            (self.src/"assignment.json").write_text("")
            with self.assertRaisesRegex(ValueError,"Empty transfer"):
                f.inventory(self.ssd)

    def test_wrong_checkpoint(self):
        (self.src/"r2/results.json").write_text('{"epoch": 25}')
        with self.assertRaisesRegex(ValueError,"epoch 26"):
            list(f.required(self.ssd))

    def test_only_finite_qualified(self):
        rows = [dict(ok=False,fps=100),dict(ok=True,fps=float("nan")),dict(ok=True,fps=0)]
        with self.assertRaises(RuntimeError):
            b.fastest(rows)
        self.assertEqual(b.fastest(rows+[dict(ok=True,fps=20),dict(ok=True,fps=30)])["fps"],30)

    def test_benchmark_grid_and_reuse(self):
        import torch
        with patch.object(b,"workload",return_value=(Mock(),(self.vod,self.src,self.folder,{},{},"identity"))), \
             patch("aura_fog.localization.Fusion.load",return_value=(None,Mock())), \
             patch.object(torch.cuda,"get_device_name",return_value="test"), \
             patch.object(torch.cuda,"get_device_properties",return_value=SimpleNamespace(total_memory=32<<30)), \
             patch.object(b.os,"sched_getaffinity",create=True,return_value=set(range(32))), \
             patch.object(b,"stress_indices",return_value=[0,1,2,3]), \
             patch.object(b.subprocess,"run") as call:
            def test(cmd,**kwargs):
                spec = json.loads(cmd[-3])
                b.write(Path(cmd[-2]),dict(**spec,ok=True,reason="",train_frames=4248,
                          fps=spec["workers"]+1,peak_gib=10,stress_gib=15))
                return SimpleNamespace(returncode=0)
            call.side_effect=test
            b.sweep()
            path = self.folder/"benchmark/winner.json"
            self.assertEqual(b.read(path)["workers"],32)
            self.assertEqual(b.read(path)["val_workers"],0)
            seen={json.loads(c.args[0][-3])["workers"] for c in call.call_args_list}
            self.assertEqual(seen,{1,2,4,8,16,24,32})
            call.reset_mock()
            b.sweep()
            call.assert_not_called()

    def test_isolated_probe(self):
        import torch
        from vod_a import train
        from vod_a.release import write
        from models.radar_lidar_stage2.radar_ground_targets import RadarReconstruction
        from aura_fog.radius_model import ProbabilityR2
        write(self.src/"prepared/ready.json",dict(cutoff=300,plan=dict(radar_frames=5,assignments="a")))
        opt = SimpleNamespace(ground_reconstruction=RadarReconstruction.ablation("B"))
        args = SimpleNamespace(out=self.folder/"empty",cache=self.src/"prepared",sites=123,
                settings=SimpleNamespace(lr=.0001,ema_decay=.999),recompute=2,
                include_ground=True,ground_digest="test",speed_probe=Mock(),baseline={})
        fake = (Mock(),Mock(),torch.nn.Linear(8,4),opt,None,dict(training={},dataset="src"))
        with patch.object(torch.cuda,"is_available",return_value=True), \
             patch.object(train,"build_spconv",return_value=fake),patch.object(train,"compare_baseline"), \
             patch.object(train,"ProbabilityR2",side_effect=lambda base:base), \
             patch.object(train,"FaultInputs"), patch.object(train,"ema_copy"), \
             patch.object(train,"loader",return_value="fit"),patch.object(train,"atomic_checkpoint") as save:
            train.main(args)
            save.assert_not_called()
        self.assertFalse(args.out.exists())
        self.assertEqual(args.speed_probe.call_args.args[0],"fit")
        self.assertFalse(args.speed_probe.call_args.args[1].ground_reconstruction.remove_ground_from_target)
        self.assertEqual(args.speed_probe.call_args.args[3].k_recompute,2)
        self.assertEqual(ProbabilityR2.k_recompute,4)
