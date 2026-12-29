import tempfile
from pathlib import Path
import unittest
import zipfile

import numpy as np
from aura_fog.localization import centers, Fusion
from .release import assignment, append, Scans, EVAL, TRAIN, read_repairs, archive
from .inputs import (TOTAL, fit, predict, measurement, select_sites, fold_indices, save_npz,
                     SCALE, GRID, SEED, region)
from .repair import additions
from .scores import rows, NAMES
from .train import FogRows
from .release import write


class ExperimentA(unittest.TestCase):
    def test_isolation(self):
        frames = [f"{i:05d}" for i in range(5139)]
        split = assignment(frames)
        self.assertEqual(split,assignment(frames[::-1]))
        self.assertEqual(sorted(split["buffer"]+[f for f,l in split["train"]+split["val"]]),frames)
        t = {int(i) for i,l in split["val"]}
        self.assertTrue(all(not t.intersection(range(int(i)-4,int(i)+5)) for i,l in split["train"]))
        self.assertEqual(set(TRAIN[1:])&set(EVAL[1:]),{"0.030"})
        grouped = []
        train = split["train"]
        for fit_idx,hold in fold_indices(train):
            grouped.extend(hold.tolist())
            seen = set(int(train[i][0]) for i in fit_idx)
            for i in hold:
                self.assertFalse(seen.intersection(range(int(train[i][0])-4,int(train[i][0])+5)))
        self.assertEqual(sorted(grouped),list(range(len(train))))

    def test_inputs(self):
        clear = np.array([[8,0,0,99],[36,0,0,20],[0,9,0,5],[0,-9,0,7]],"f4")
        self.assertEqual(len(region(clear,np.eye(4))),1)
        fog = clear*0.9
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"lidar/training/velodyne").mkdir(parents=True)
            (root/"radar_5frames/training/velodyne").mkdir(parents=True)
            name = "_CVL_beta_0.030"
            with zipfile.ZipFile(root/(name+".zip"),"w") as z:
                z.writestr(name+"/00001.bin",fog.tobytes())
                z.writestr(name+"/ignore.pkl",b"untrusted")
            s = Scans(root,{name+".zip":root/(name+".zip")})
            try:
                # The clean file does not exist when processing fog.
                raw = s.scan("00001",EVAL[1])
                np.testing.assert_array_equal(raw,fog)
                add = np.ones((2,3),"f4")
                (root/"repairs").mkdir()
                save_npz(root/"repairs/00000.npz",**{"00001_1":add})
                repaired = append(raw,read_repairs(root,["00001"],1)["00001"])
                self.assertEqual(repaired[:4].tobytes(),fog.tobytes())
                self.assertTrue((repaired[4:,3]==0).all())
            finally:
                archive.cache_clear()

    def test_xgb(self):
        rng = np.random.default_rng(SEED)
        radar = np.zeros((200,7),"f4")
        radar[:,:3] = centers(rng.integers(TOTAL,size=200))
        radar[:,6] = rng.integers(-4,1,size=200)
        x,y = [],[]
        for i in range(24):
            cloud = np.ones((200,4),"f4")
            cloud[:,:3] = centers(rng.integers(TOTAL,size=200))
            k,a = measurement(cloud,np.eye(4),radar)
            x.append(a)
            y.append(GRID.count(k)>0 if i%2 else np.zeros(GRID.size,bool))
        x = np.stack(x)
        y = np.stack(y)
        profile,model = fit([[str(i),i%2] for i in range(24)],x,y,np.arange(20),1)
        scores = predict(profile,model,x[20:])
        with tempfile.TemporaryDirectory() as d:
            model.save(Path(d),profile)
            self.assertTrue(np.allclose(scores,predict(*Fusion.load(d),x[20:])))
        self.assertEqual(scores.shape,(4,256))
        self.assertTrue(np.isfinite(scores).all())

    def test_measured(self):
        sites = np.array([[0,0,0],[0,0,1],[0,0,60]],"i4")
        p = np.zeros(GRID.size,"f4")
        p[0]=.9
        obs = np.array([0])
        row = select_sites(obs,sites,p,SCALE//2)
        self.assertEqual(len(row["fine_zyx"]),2)
        res = additions(row,obs,np.array([.99,.51]),np.array([False,True]),.5)
        np.testing.assert_allclose(res,centers(np.array([2560])))
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            additions(row,obs,np.ones(2),np.ones(2,bool),.5)
        self.assertEqual(len(select_sites([],sites,p,0)["fine_zyx"]),0)

    def test_training_rows(self):
        with tempfile.TemporaryDirectory() as d:
            cache = Path(d)/"prepared"
            write(cache/"ready.json",dict(cutoff=SCALE//2,unsupported=["00002"]))
            write(cache.parent/"assignment.json",dict(train=[["00002",0],["00003",1]],val=[["00003",1]]))
            np.save(cache/"train.npy",np.vstack([np.zeros(256),np.ones(256)]).astype("f4"))
            np.save(cache/"val.npy",np.ones((1,256),"f4"))
            mask = np.zeros((16,160,160),bool)
            mask[0,0,:2] = True
            save_npz(cache/"00003.npz",observed=np.array([0]),target=np.array([0,2560]),
                     ng=np.array([2560]),radar=np.zeros((1,7),"f4"),support=np.packbits(mask))
            train = FogRows(cache,"train")
            self.assertEqual(len(train),1)
            self.assertEqual(train[0]["fine_zyx"].tolist(),[[0,0,0],[0,0,1]])
            self.assertIn("full_clean_xyz",train[0])
            sample = FogRows(cache,"val")[0]
            self.assertNotIn("full_clean_xyz",sample)
            self.assertEqual(sample["labels"][0]["covered"],1)

    def test_pairs(self):
        s = {}
        for detector in NAMES:
            for i in range(5):
                for arm in ("raw","repaired"):
                    a = 70 if detector=="L4DR" else (64 if arm=="raw" else 67)
                    ap = dict(Car=a,Pedestrian=a,Cyclist=a,mAP=a)
                    s[detector,i,arm] = dict(frames=1296,checkpoint=detector,AP_3d={"R40_moderate":ap})
        stats = rows(s)
        self.assertEqual(len(stats),15)
        self.assertEqual(stats[0]["gain_mAP_pp"],3)
        self.assertEqual(stats[1]["repaired_minus_raw_L4DR_pp"],-3)
        s["SVEFusion",3,"raw"]["checkpoint"]="wrong"
        with self.assertRaises(ValueError):
            rows(s)


if __name__=="__main__":
    unittest.main()
