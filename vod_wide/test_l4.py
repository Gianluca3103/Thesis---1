"""L4-only training tests. Run with the isolated --l4 R2 sources first on sys.path."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch, Mock

import numpy as np
import torch

from HDD_Model import encoders, train_scene_context
from vod_a import inputs
from vod_a.release import SEED, TRAIN, EVAL, write, read, sha
from vod_a.train import FogRows
from . import l4, pretrain, run, score


class HeavyFog(unittest.TestCase):
    def test_levels(self):
        plan = run.paired([f"{i:05d}" for i in range(5139)])
        dense = l4.assign(plan)
        self.assertEqual(EVAL[4], "0.200")
        self.assertNotEqual(EVAL[4], TRAIN[4])
        for key in ("train","val"):
            self.assertEqual(dense[key], [[f,4] for f,_ in plan[key]])
        self.assertEqual(plan["buffer"], dense["buffer"])
        self.assertTrue(any(l==0 for _,l in plan["train"]))

    def test_frozen_sources(self):
        with tempfile.TemporaryDirectory() as d:
            old,out = Path(d)/"old",Path(d)/"L4"
            manifest = old/"cache/manifest.json"
            write(manifest,{"original":True})
            for name in ("clean_lidar","radar_voxel"):
                path = old/"models/autoencoders"/name/"best.ckpt"
                path.parent.mkdir(parents=True)
                meta = dict(manifest_sha256=sha(manifest),seed=SEED,encoder_width=256,
                            stage2_cropped_radar=True,fine_grid=True)
                torch.save(dict(identity=meta,grid=asdict(l4.GRID),model=dict(width=64,levels=0),epoch=3),path)
            write(out/"run.json",dict(reuse_from=str(old),parent_manifest=sha(manifest),
                                      frozen=l4.verify_encoders(old)))
            self.assertEqual(l4.source_digest(out),sha(manifest))
            self.assertEqual(l4.frozen(out,"radar_voxel"),path)
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                l4.frozen(out,"radar_voxel")
            write(manifest,{"changed":True})
            with self.assertRaises(ValueError):
                l4.source_digest(out)
            with self.assertRaises(ValueError):
                l4.verify_encoders(old)

    def test_paired_setup_rejects_wrong_history(self):
        ids = {"train":[f"{i:05d}" for i in range(5139)],"val":["09999"]}
        with tempfile.TemporaryDirectory() as d:
            old,out,vod = (Path(d)/k for k in ("old","new","vod"))
            name = "_CVL_beta_0.200.zip"
            path = Path(d)/name
            path.write_bytes(b"fixture")
            write(old/"release.json",{name:str(path)})
            write(old/"ids.json",ids)
            write(old/"assignment.json",run.paired(ids["train"]))
            a = sha(old/"assignment.json")
            write(old/"run.json",dict(assignments=a,sweeps=20,seed=SEED,model=l4.REV,
                  geometry=list(l4.EXTENT),voxels=list(l4.DIMS),beta=list(TRAIN),release=sha(old/"release.json")))
            write(old/"prepared/ready.json",dict(plan=dict(source=str(vod),radar_frames=20,buffer=19,
                  support=[6,1.6],shape=list(l4.DIMS[::-1]),assignments=a)))
            write(old/"cache/manifest.json",dict(plan=sha(old/"run.json"),ready=sha(old/"prepared/ready.json")))
            with patch.object(l4,"splits",return_value=ids), patch.object(l4,"verify_encoders",return_value={}), \
                    patch.dict(l4.FILES,{name:(7,"fixture")}):
                l4.setup(vod,old,out,20)
                with self.assertRaises(ValueError):
                    l4.setup(vod,old,out,5)
            self.assertEqual(read(out/"run.json")["beta"],["0.200"])
            self.assertEqual(read(out/"assignment.json"),l4.assign(read(old/"assignment.json")))

    def test_only_fault_dependent_pretraining(self):
        with patch.object(encoders,"train_encoders") as voxel, patch.object(train_scene_context,"train") as scene:
            pretrain.fit(Path("L4"),2,faulty_only=True)
            voxel.assert_called_once()
            args = voxel.call_args.args[0]
            self.assertEqual((args.phase,args.encoder_epochs),("faulty",5))
            scene.assert_called_once()
            self.assertEqual(scene.call_args.kwargs["epochs"],5)
            self.assertTrue(scene.call_args.kwargs["skip_test"])

    def test_detector_never_retrained(self):
        with tempfile.TemporaryDirectory() as d:
            old,shared = Path(d)/"old",Path(d)/"new"
            cfg = SimpleNamespace(OPTIMIZATION=SimpleNamespace(NUM_EPOCHS=80))
            det = Mock()
            with self.assertRaises(FileNotFoundError):
                score.clean(det,cfg,None,"PP_lidar",old,shared,{},0,reuse=old)
            det.train_clean.assert_not_called()

    def test_end_to_end_cache(self):
        run.grid_check()
        with tempfile.TemporaryDirectory() as d:
            parent,out = Path(d)/"mild",Path(d)/"dense"
            split = dict(train=[[f"{i*100:05d}",0] for i in range(12)],
                         val=[["03000",1],["03100",0]],buffer=[])
            write(parent/"assignment.json",split)
            write(out/"assignment.json",l4.assign(split))
            write(out/"run.json",dict(sweeps=5))
            (parent/"prepared").mkdir()
            # Simulate intact and missing tiles, with some losses beyond the old 32 m range.
            clear = np.array([[x,y,0,1] for x in range(9,51,2) for y in range(-9,10,2)],"f4")
            fog = clear[:30]
            radar = np.zeros((len(clear),7),"f4")
            radar[:,:3] = clear[:,:3]
            target,_ = inputs.measurement(clear,np.eye(4),radar,5)
            observed,_ = inputs.measurement(fog,np.eye(4),radar,5)
            gate = np.zeros(l4.DIMS, bool)
            gate[np.unravel_index(target,l4.DIMS)] = True
            for fid,_ in split["train"]+split["val"]:
                # Vary missing targets among equally radar-supported tiles. The
                # reference scans are healthy, not identical across recordings.
                rng = np.random.default_rng(int(fid)+SEED)
                keep = np.isin(target,observed) | (rng.random(len(target))<.70)
                reference = target[keep]
                _,features = inputs.measurement(clear[keep],np.eye(4),radar,5)
                inputs.save_npz(parent/"prepared"/(fid+".npz"),observed=reference,target=reference,
                                ng=reference,support=np.packbits(gate.T),radar=radar,measured=features)
            src = Mock()
            src.scan.return_value = fog
            with patch.object(inputs,"source",return_value=src), patch.object(inputs,"geometry",return_value=np.eye(4)), \
                    patch.object(l4,"ProcessPoolExecutor",ThreadPoolExecutor):
                l4.prepare(Path(d),parent,out,1,5)
                l4.prepare(Path(d),parent,out,1,5)
            self.assertEqual(src.scan.call_count,14)
            self.assertEqual({c.args[1] for c in src.scan.call_args_list},{"0.200"})
            run.audit(out)
            with np.load(out/"prepared/00000.npz") as delta:
                self.assertFalse({"radar","target","ng","support"}.intersection(delta.files))
            train = FogRows(out/"prepared","train")
            val = FogRows(out/"prepared","val")
            self.assertEqual(val[0]["level"],4)
            self.assertEqual(len(train[0]["faulty_xyz"]),len(observed))
            self.assertGreater(len(train[0]["full_clean_xyz"]),len(observed))
            self.assertTrue(len(train[0]["fine_zyx"])>0)
            np.testing.assert_array_equal(train[0]["filtered_radar"].numpy(),radar)
            view = pretrain.View(out/"cache","train","faulty",SEED)
            self.assertEqual(len(view[0]["cells"]),len(observed))
            self.assertEqual(len(read(out/"cache/manifest.json")["nonempty"]["train"]["target"]),12)
