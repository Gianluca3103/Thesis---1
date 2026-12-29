"""CPU contract tests, run with the staged L4DR-range R2 copy first on sys.path."""
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock
import torch
import unittest
from pathlib import Path
import numpy as np

from aura_fog.experiment_b_eval import ratios, NAMES
from aura_fog.localization import centers, keys, Fusion
from aura_fog.r2_compare import gate_keys
from HDD_Model import encoders, train_scene_context
from HDD_Model.scene_context import SceneAutoencoder
from HDD_Model.fast_spconv import _point_keys, _cells
from models.radar_lidar_crossmodal_v1.radar_self_autoencoder import collate_filtered_radar
from vod_a.inputs import (GRID, TOTAL, SCALE, fit, predict, measurement, support, region,
                          save_npz, fold_indices)
from vod_a.repair import additions
from vod_a.release import SEED, Scans, assignment, write, read
from vod_a.train import FogRows
from .pretrain import make_loader
from .score import clean
from vod_a.release import sha
from .run import BUFFER, DIMS, audit, grid_check, paired


class Wide(unittest.TestCase):
    def test_domain(self):
        grid_check()
        k = np.arange(TOTAL, dtype="i4")
        np.testing.assert_array_equal(keys(centers(k)), k)
        tiles = GRID.tile(k)
        self.assertEqual((tiles.min(),tiles.max()), (0,675))
        self.assertEqual(len(np.unique(tiles)), 676)
        self.assertEqual(GRID.bands,15)
        u = np.array([[51.1,25.5,1.9],[51.2,0,0],[40,-25.6,-3],[40,25.6,0],[40,0,2]],"f4")
        np.testing.assert_array_equal(region(u,np.eye(4)),u[[0,2]])
        self.assertEqual(tuple(SceneAutoencoder().shape),DIMS[::-1])

    def test_split(self):
        ids = [f"{i:05d}" for i in range(5139)]
        s = paired(ids)
        orig = assignment(ids)
        self.assertEqual(orig["val"],s["val"])
        self.assertTrue(dict(s["train"]).items() <= dict(orig["train"]).items())
        blocked = {int(f)+d for f,l in s["val"] for d in range(-19,20)}
        self.assertFalse(blocked.intersection(int(f) for f,l in s["train"]))
        seen = []
        for fit_idx,held in fold_indices(s["train"],BUFFER):
            banned = {int(s["train"][i][0])+d for i in held for d in range(-19,20)}
            self.assertFalse(banned.intersection(int(s["train"][i][0]) for i in fit_idx))
            seen.extend(held)
        self.assertEqual(sorted(seen),list(range(len(s["train"]))))

    def test_radar_and_gate(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            for n,folder in [(5,"radar_5frames"),(20,"radar_20frames_verified_doppler_radial")]:
                p = base/folder/"training/velodyne"
                p.mkdir(parents=True)
                cloud = np.zeros((n*8,7),dtype="f4")
                cloud[:,6] = -(np.arange(len(cloud))//8)
                cloud[:,:3] = [49.,3.,-2.25]
                cloud[:,0] += .2*(np.arange(len(cloud))%8)
                cloud.tofile(p/"00010.bin")
                radar, sites = support(Scans(base,{}),"00010",np.eye(4),n)
                self.assertEqual(radar[:,6].min(),1-n)
                self.assertGreater(len(sites),0)
                self.assertGreater(sites[:,2].min(),160)
                self.assertLess(sites[:,0].min(),4)
                _, x = measurement(cloud[:1,:4],np.eye(4),radar,n)
                self.assertAlmostEqual(float(x[:,2].max()),1.)

    def test_xgb(self):
        rng = np.random.default_rng(SEED)
        radar = np.zeros((250,7),"f4")
        radar[:,:3] = centers(rng.integers(TOTAL,size=250))
        radar[:,6] = rng.integers(-19,1,size=250)
        x,y = [],[]
        for i in range(24):
            cloud = np.ones((200,4),"f4")
            cloud[:,:3] = centers(rng.integers(TOTAL,size=200))
            k,a = measurement(cloud,np.eye(4),radar,20)
            x.append(a)
            y.append(GRID.count(k)>0 if i%2 else np.zeros(GRID.size,bool))
        x = np.stack(x)
        profile,model = fit([[str(i),i%2] for i in range(24)],x,np.stack(y),np.arange(20),1)
        scores = predict(profile,model,x[20:])
        with tempfile.TemporaryDirectory() as d:
            model.save(Path(d),profile)
            np.testing.assert_allclose(scores,predict(*Fusion.load(d),x[20:]))
        self.assertEqual(scores.shape,(4,676))

    def test_cache_encoder_and_repair(self):
        self.assertIs(encoders.make_loader, make_loader)
        self.assertIs(train_scene_context.make_loader, make_loader)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            base = out/"prepared"
            write(out/"assignment.json",dict(train=[["00001",1]],val=[["00401",1]]))
            write(out/"run.json",dict(sweeps=20))
            write(base/"ready.json",dict(cutoff=SCALE//2,unsupported=[]))
            sites = np.array([[0,1,210],[10,230,200],[19,255,255]],"i4")
            k = gate_keys(sites)
            mask = np.zeros(DIMS[::-1],bool)
            mask[tuple(sites.T)] = True
            for split,fid in [("train","00001"),("val","00401")]:
                np.save(base/(split+".npy"),np.ones((1,GRID.size),"f4"))
                save_npz(base/(fid+".npz"),target=k[:2],ng=k[:2],observed=k[:1],
                         radar=np.ones((2,7),"f4"),support=np.packbits(mask))
            audit(out)
            self.assertEqual(read(out/"cache/manifest.json")["counts"]["val"]["all"]["gated_ng"],1)
            self.assertEqual(read(out/"cache/manifest.json")["counts"]["val"]["all"]["outside_old_box"],1)
            for view in ("clean","faulty","radar"):
                collate = collate_filtered_radar if view=="radar" else encoders.clean_collate
                data = make_loader(out/"cache","train",2,workers=0,seed=3103,view=view,collate=collate)
                data.dataset.set_epoch(1)
                b = next(iter(data))
                if view=="radar":
                    self.assertEqual(b["radar"].shape,(1,2,7))
                else:
                    self.assertEqual(b["coordinates"][0].tolist(),[0,210,1,0])
                    self.assertEqual(len(b["coordinates"]),2 if view=="clean" else 1)
            row = FogRows(base,"val")[0]
            self.assertEqual(_cells(_point_keys([row],"faulty_xyz","cpu")).tolist(),[[0,210,1,0]])
            fixed,allowed,flags = row["labels"]
            c = {**fixed, **{k:int(a.sum()) for k,a in zip(NAMES,flags)}}
            self.assertAlmostEqual(ratios(c)["in_gate_ng_iou"],.5)
            add = additions(row,k[:1],np.ones(3),allowed.numpy(),.5)
            np.testing.assert_array_equal(keys(add),k[1:])
            with self.assertRaises(ValueError):
                additions(row,k[:1],np.ones(3),np.ones(3,bool),.5)

    def test_completed_clean_detector_is_frozen(self):
        with tempfile.TemporaryDirectory() as d:
            old,shared = Path(d)/"old",Path(d)/"shared"
            old.mkdir()
            write(shared/"ids.json", {"train":["00001"],"val":["00401"]})
            path = old/"PP_lidar-clean.pth"
            identity = dict(training="clean",detector="PP_lidar",split=sha(shared/"ids.json"),epochs=80)
            torch.save(dict(identity=identity,epoch=80,model={}),path)
            det = Mock()
            cfg = SimpleNamespace(OPTIMIZATION=SimpleNamespace(NUM_EPOCHS=80))
            m,f = clean(det,cfg,None,"PP_lidar",old,shared,{},0)
            det.train_clean.assert_not_called()
            self.assertEqual(f,path)
            m.load_state_dict.assert_called_once_with({},strict=True)
            write(shared/"ids.json", {"train":[],"val":[]})
            with self.assertRaises(ValueError):
                clean(det,cfg,None,"PP_lidar",old,shared,{},0)
