"""CPU tests with the launcher's pinned R2 source first on PYTHONPATH."""
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from vod_fog.cache import _archive, _json, _sha
from . import experiment_b_data as data, experiment_b_eval as ev, train_experiment_b as run
from . import l4_pairs as l4, l4_encoders as enc, l4_report as report
from .l4_train import L4Rows
from .localization import keys
from .test_radius import TinyBase


class Paired(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        self.out = root/"study"
        (root/"cache").mkdir()
        cfg = dict(lidar_family="aeva", sweeps=20, source_index=_sha(b"a"), source_availability=_sha(b"b"))
        (root/"dataset.json").write_bytes(b"a")
        (root/"available_data.json").write_bytes(b"b")
        manifest = _json(dict(splits={s:[dict(count=4)] for s in data.SPLITS}))
        (root/"cache/manifest.json").write_bytes(manifest)
        config = _json(dict(config=cfg, alpha=data.ALPHAS, manifest_sha256=_sha(manifest),
                            format=2, dataset="FZI-AURA"))
        (root/"config.json").write_bytes(config)
        (root/"complete.json").write_bytes(_json(dict(config=_sha(config), views=12, conditions=60)))
        csv = "split,frame,scene,side,level\n" + "".join(
            f"{s},{i*10000+j},{s}-{i},{side},{level}\n"
            for s in data.SPLITS for i in range(2) for j,side in enumerate(("front","rear"))
            for level in range(5))
        (root/"views.csv").write_text(csv)
        self.args = SimpleNamespace(work=root,data=root,fog=root,out=self.out)

    def test_assignment(self):
        a,b = l4.plan(self.args)
        self.assertEqual((a,b),l4.plan(self.args))
        self.assertTrue(all(v[3]==4 for rows in a.values() for v in rows))
        path = self.root/"views.csv"
        path.write_text(path.read_text().replace("val-0","train-0"))
        with self.assertRaisesRegex(ValueError, "crosses"):
            l4.plan(self.args)

    def test_distinct_and_nested_raw_voxels(self):
        raw = l4.raw
        coverage = np.zeros(l4.SHAPE,bool)
        coverage[8,80,40:55] = True
        xyz = raw.LOW + (np.array([[40+i,80,8] for i in range(6)])+.5)*raw.VOXEL
        radar = np.zeros((6,7), "f4")
        radar[:,:3] = xyz
        radar[:,6] = [0,-1,-2,-3,-4,-5]
        for clouds in (radar, np.repeat(radar,5,axis=0)):
            packed = l4.supports(clouds,coverage)
            self.assertFalse(packed["wide5"].any())
            self.assertTrue(packed["narrow20"].any())
            wide = np.argwhere(np.unpackbits(packed["wide20"]).reshape(l4.SHAPE))
            expected = raw.gate_coordinates(clouds,{"kind":"full_scan"},coverage)
            np.testing.assert_array_equal(wide,expected)
            self.assertLess(np.unpackbits(packed["narrow20"]).sum(), len(wide))
        radar[-1,6] = -4
        m = l4.supports(radar,coverage)
        np.testing.assert_array_equal(m["narrow5"],m["narrow20"])

    def test_healthy_profile_and_cutoff(self):
        rows = [("train",str(i),"a",4) for i in range(6)]
        x = np.zeros((6,256,8), "f4")
        ref = x.copy()
        ref[:,:,0] = 2.
        ref[4:,:,0] = 1e5
        with patch.object(data,"Fusion"):
            healthy, _ = data.fit(rows,x,np.zeros((6,256),bool),np.arange(4),1,ref)
        np.testing.assert_array_equal(healthy.n,[2,2])
        self.assertEqual(healthy.expected.max(),2.)
        self.assertEqual(data.tile_cutoff(np.array([.125,.75]),np.array([False,True]),
                                          np.zeros(2,bool)),7500)

    def fixture(self):
        splits, plan = l4.plan(self.args)
        for s,rows in splits.items():
            for folder in (self.out/"frames",self.root/"inputs",self.root/"ground_truth"):
                (folder/s).mkdir(parents=True)
            for _,fid,_,_ in rows:
                observed = np.zeros(l4.TOTAL, bool)
                observed[0] = True
                gate = np.zeros(l4.SHAPE, bool)
                gate[:3,0,0] = True
                radar = np.zeros((6,7),"f4")
                _archive(self.root/"inputs"/s/(fid+".npz"),radar=radar)
                _archive(self.root/"ground_truth"/s/(fid+".npz"),clean=np.array([0,1]),non_ground=np.array([1]))
                _archive(self.out/"frames"/s/(fid+".npz"), observed=np.packbits(observed),
                         radar5=radar if int(fid)%2==0 else radar[:0],
                         **{k+str(n):np.packbits(gate) for n in (5,20) for k in ("wide","narrow")})
            for n in l4.HISTORIES:
                out = self.out/f"radar{n}"/"prepared"
                np.save(out/(s+".npy"),np.ones((4,256),"f4"))
                (out/"ready.json").write_bytes(_json(dict(plan=dict(plan,radar_sweeps=n),cutoff=5000)))
                (out/"nonempty.json").write_bytes(_json(dict(train=dict(faulty=["0"],radar=["0"]))))
        return splits

    def test_loaders_and_empty(self):
        self.fixture()
        report.validation_gates(self.out,self.root)
        self.assertEqual(len((self.out/"validation_gates.csv").read_text().splitlines()),5)
        row = enc.View(self.out,"train","faulty",1)[0]
        self.assertEqual(row["cells"].tolist(),[[0,0,0]])
        with self.assertRaises(ValueError):
            enc.View(self.out,"test","radar",1)
        a = L4Rows(self.root,self.out/"radar5/prepared","test")
        b = L4Rows(self.root,self.out/"radar20/prepared","test")
        self.assertNotIn("radar_target_xyz",a[0])
        self.assertEqual(a[0]["noise_index"].tolist(),b[0]["noise_index"].tolist())
        np.testing.assert_array_equal(keys(a[0]["faulty_xyz"].numpy()),[0])
        self.assertEqual(a[0]["labels"][1].tolist(),[False,True,True])
        self.assertEqual(a[1]["labels"][0]["empty_gate"],1)
        self.assertEqual(b[1]["labels"][0]["empty_gate"],0)
        self.assertEqual(a[1]["labels"][0]["common_ng"],1)
        self.assertEqual(len(a[1]["fine_zyx"]),0)
        self.assertEqual(b[0]["labels"][0]["wide_covered_ng"],1)

    def test_encoder_bundles_and_five_fallback(self):
        self.fixture()
        parent = l4.sha256(self.root/"cache/manifest.json")

        def fake(path,digest,epoch=5):
            path.parent.mkdir(parents=True,exist_ok=True)
            torch.save(dict(identity=dict(manifest_sha256=digest),epoch=epoch),path)

        def lidar(root,workers,device):
            shared = root/"shared"
            digest = l4.sha256(shared/"cache/manifest.json")
            fake(shared/enc.ENC/enc.FAULTY,digest)
            fake(shared/enc.train_scene_context.TAG/"best.ckpt",digest)

        def radar(args,device):
            self.assertEqual(args.encoder_epochs,100)
            fake(args.output/"autoencoders"/enc.RADAR,l4.sha256(args.cache/"manifest.json"),100)

        fake(self.root/enc.ENC/enc.CLEAN,parent)
        fake(self.root/enc.ENC/enc.RADAR,parent,100)
        with patch.object(enc,"fit_lidar",lidar), patch.object(enc.encoders,"train_radar",radar):
            enc.pretrain(self.root,self.out,0)
        five,twenty = [enc.settings(self.out,n).encoders for n in (5,20)]
        for path in (enc.CLEAN,enc.FAULTY):
            self.assertEqual(l4.sha256(five/path),l4.sha256(twenty/path))
        self.assertNotEqual(l4.sha256(five/enc.RADAR),l4.sha256(twenty/enc.RADAR))
        fake(five/enc.RADAR,parent)
        with self.assertRaisesRegex(ValueError,"Wrong encoder"):
            enc.settings(self.out,5)

    def test_select_calibrate_resume_and_pair(self):
        self.fixture()

        def predict(rows,*args):
            self.assertTrue(all(len(r["fine_zyx"]) for r in rows))
            return [(np.array([.9,.45,.1],"f4"),r["labels"][1].numpy()) for r in rows], (1.,1.,10,9)

        def train(stream,decoder,net,optimizer,*args,**kwargs):
            for batch in stream:
                self.assertTrue(all(len(r["fine_zyx"]) for r in batch))
                optimizer.zero_grad()
                net.net.out.weight.square().sum().backward()
                optimizer.step()
            return dict(total_loss=.2, generated_bce=.18, x0_mse=.02)

        with ExitStack() as stack:
            for module, key, value in (
                (torch.cuda,"is_available",lambda:True),
                (run,"build_spconv",lambda *a:(torch.nn.Identity(),torch.nn.Identity(),
                    TinyBase(),SimpleNamespace(),None,{"training":{}})),
                (run,"FaultInputs",lambda *a,**k:None),
                (run,"ema_copy",lambda model,*a:deepcopy(model)),
                (ev,"safe_inference",predict),(run.core,"_epoch",train)):
                stack.enter_context(patch.object(module,key,value))
            for n in l4.HISTORIES:
                arm = self.out/f"radar{n}"
                args = SimpleNamespace(cache=arm/"prepared",out=arm/"models/spconv",workers=0,
                    fog=self.root,dataset=L4Rows,sites=10,settings=SimpleNamespace(
                        activation_checkpoint=True,lr=.0001,ema_decay=.999))
                run.main(args)
                run.main(args)
                self.assertEqual(len(l4.read(args.out/"history.json")),6)
            report.compare(self.out)
            r = l4.read(self.out/"comparison.json")
            self.assertEqual(r["test_views"],4)
            self.assertEqual(r["test_scenes"],2)
            self.assertEqual(r["delta_20_minus_5"]["validation_selected"]["fault_area_iou"]["delta_pp"],25.)
            self.assertEqual(len(r["rows"]),12)


if __name__=="__main__":
    unittest.main()
