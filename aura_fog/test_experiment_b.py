"""Run with the pinned R2 source first on PYTHONPATH."""
from pathlib import Path
from copy import deepcopy
from contextlib import ExitStack
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from vod_fog.cache import _json, _sha
from . import experiment_b_data as data
from . import experiment_b_eval as ev
from . import train_experiment_b as run
from .localization import keys
from .r2_metrics import ARMS, score, pooled
from .radius_data import SEED, SHAPE, mapped
from .train_experiment_b import FogRows, loader
from .test_radius import TinyBase


class FixedConditions(unittest.TestCase):
    def test_balanced_paired_and_single_views(self):
        views = [("train",str(10000*s+i),f"scene-{s}") for s in range(300)
                 for i in range(72) if i != 51 or s >= 178]
        rows = data.assign(views, SEED)
        self.assertEqual(len(rows), 21422)
        self.assertEqual(rows, data.assign(views[::-1], SEED))
        self.assertEqual(sorted(np.bincount([r[3] for r in rows])), [4284]*3+[4285]*2)
        self.assertEqual(set(views), {r[:3] for r in rows})
        timestamps = {}
        for _,fid,scene,level in rows:
            self.assertEqual(timestamps.setdefault((scene,int(fid)//2),level), level)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            data.assign(views[:5]+views[:1], SEED)

    def test_manifest_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"cache").mkdir()
            cfg = dict(lidar_family="aeva", sweeps=20, source_index=_sha(b"a"), source_availability=_sha(b"b"))
            (root/"dataset.json").write_bytes(b"a")
            (root/"available_data.json").write_bytes(b"b")
            manifest = _json(dict(splits={s:[dict(count=12)] for s in data.SPLITS}))
            (root/"cache/manifest.json").write_bytes(manifest)
            config = _json(dict(config=cfg, alpha=data.ALPHAS, manifest_sha256=_sha(manifest),
                                format=2, dataset="FZI-AURA"))
            (root/"config.json").write_bytes(config)
            (root/"complete.json").write_bytes(_json(dict(config=_sha(config), views=36, conditions=180)))
            csv = "split,frame,scene,side,level\n" + "".join(
                f"{s},{fid},scene-{s},{('front','rear')[fid%2]},{level}\n"
                for s in data.SPLITS for fid in range(12) for level in range(5))
            (root/"views.csv").write_text(csv)
            args = SimpleNamespace(work=root, data=root, fog=root, out=root/"prepared")
            splits, identity = data.plan(args)
            self.assertEqual(data.plan(args), (splits, identity))
            path = args.out/"assignments.csv"
            self.assertEqual(len(path.read_text().splitlines()),37)
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Cannot change"):
                data.plan(args)
            (root/"views.csv").write_text(csv.replace("scene-test","scene-val"))
            with self.assertRaisesRegex(ValueError, "crosses"):
                data.plan(args)
            (root/"views.csv").write_text(csv.rsplit("\n",2)[0]+"\n")
            with self.assertRaisesRegex(ValueError, "five levels"):
                data.plan(args)

    def test_only_assigned_training_views_for_reference(self):
        rows = [("train",str(i),"a",l) for i,l in enumerate([0,0,1,1,0,0])]
        x = np.zeros((6,256,8), np.float32)
        y = np.zeros((6,256), bool)
        with patch.object(data, "Fusion") as fusion, patch.object(data, "features") as features:
            healthy, _ = data.fit(rows, x, y, np.arange(4), 1)
            np.testing.assert_array_equal(healthy.n, [1,1])
            np.testing.assert_array_equal(features.call_args.args[-1], np.arange(4))
            self.assertEqual(fusion.return_value.fit_xgboost_only.call_args.args[1].size, 4*256)

    def test_loader_uses_selected_mask_and_all_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = data.assign([("train",str(i),"a") for i in range(11)], SEED)
            for d in ("train","inputs/train","ground_truth/train"):
                (root/d).mkdir(parents=True)
            (root/"views.json").write_bytes(_json(dict(train=rows)))
            (root/"ready.json").write_bytes(_json(dict(cutoff=5000)))
            p = np.zeros((len(rows),256),"f4")
            p[:,0] = .5
            data.save_array(root/"train.npy",p)
            with (root/"train/0.bin").open("wb") as stream:
                for _,fid,_,level in rows:
                    np.savez(root/"inputs/train"/(fid+".npz"), radar=np.zeros((1,7),"f4"))
                    np.savez(root/"ground_truth/train"/(fid+".npz"), clean=np.array([1]), non_ground=np.array([1]))
                    bits = np.zeros((2,*SHAPE),bool)
                    bits[0].flat[level] = True
                    bits[1,2,0,[0,20]] = True
                    stream.write(np.packbits(bits).tobytes())
            try:
                ds = FogRows(root, root,"train")
                for i,row in enumerate(ds):
                    self.assertNotIn("level",row)
                    np.testing.assert_array_equal(keys(row["faulty_xyz"].numpy()), [rows[i][3]])
                    np.testing.assert_array_equal(row["fine_zyx"], [[2,0,0]])
                    np.testing.assert_array_equal(row["fault_p"], [.5])
                batches = loader(SimpleNamespace(cache=root, fog=root, workers=0),"train")
                for epoch in range(2):
                    batches.sampler.generator.manual_seed(SEED+epoch)
                    ids = [r["frame_id"] for batch in batches for r in batch]
                    self.assertCountEqual(ids, [r[1] for r in rows])
                del ds, batches
            finally:
                mapped.cache_clear()


class FogScores(unittest.TestCase):
    def test_select_then_test_and_resume(self):
        class Samples(list):
            sampler = SimpleNamespace(generator=torch.Generator())

        calls = []

        def examples(args, split):
            calls.append(split)
            samples = Samples()
            samples.dataset = Samples(range(5))
            samples.dataset.split = split
            batch = []
            for level in range(5):
                clean = np.array([0,1])
                observed = clean if not level else clean[:1]
                sites = np.array([[1,0,0],[2,0,0]])
                batch.append(dict(frame_id=str(level), level=level,
                                  labels=ev.describe(observed, clean, clean, sites)))
            samples.append(batch)
            return samples

        def predict(rows, *args):
            predictions = [(np.array([.45,.1], "f4"), r["labels"][1].numpy()) for r in rows]
            return predictions, (1., 1., 10, 9) if args[-1] else (0.,0.,0,0)

        def train(stream, decoder, net, optimizer, *args, **kwargs):
            optimizer.zero_grad()
            net.net.out.weight.square().sum().backward()
            optimizer.step()
            return dict(total_loss=.2, generated_bce=.18, x0_mse=.02)

        with tempfile.TemporaryDirectory() as name, ExitStack() as stack:
            path = Path(name)
            (path/"cache").mkdir()
            (path/"cache/manifest.json").write_text("{}")
            ready = dict(cutoff=3000, plan=dict(assignments="fixed"))
            (path/"ready.json").write_bytes(_json(ready))
            args = SimpleNamespace(work=path, out=path, cache=path, workers=0, sites=32)
            for module, key, value in (
                (torch.cuda, "is_available", lambda:True),
                (run, "build_spconv", lambda *a:(torch.nn.Identity(), torch.nn.Identity(),
                      TinyBase(), SimpleNamespace(), None, {"training":{}})),
                (run, "FaultInputs", lambda *a, **k:None),
                (run, "ema_copy", lambda model,*a:deepcopy(model)),
                (run, "loader", examples), (ev, "safe_inference", predict),
                (run.core, "_epoch", train)):
                stack.enter_context(patch.object(module, key, value))
            run.main(args)
            self.assertEqual(calls, ["train","val","test"])
            self.assertEqual(len(run.read(path/"history.json")), 6)
            result = run.read(path/"results.json")
            self.assertEqual(result["epoch"], 1)
            self.assertEqual(result["test"]["validation_selected"]["threshold"], .45)
            self.assertEqual(result["test"]["validation_selected"]["scene_iou"], 1.)
            run.main(args)
            self.assertEqual(calls.count("test"), 1)
            ready["plan"]["assignments"] = "different"
            (path/"ready.json").write_bytes(_json(ready))
            with self.assertRaisesRegex(ValueError, "assignment changed"):
                run.main(args)

    def test_echoes_and_new_false_positives(self):
        observed = np.array([0,3])
        clean = np.array([0,1,2])
        lost = np.array([1,2])
        sites = np.array([[0,0,0],[1,0,0],[4,0,0],[0,20,0]])
        c, allowed, flags = ev.describe(observed,clean,lost,sites)
        self.assertEqual(allowed.tolist(), [False,True,True,True])
        c.update({k:int(a.sum()) for k,a in zip(ev.NAMES,flags)})
        eligible = np.array([1,4,320])
        expected = score(observed,clean,lost,lost,{k:(eligible,eligible) if k!="fog_input"
            else (eligible[:0],eligible[:0]) for k in ARMS})
        r = ev.ratios(c)
        for k in ("scene_iou","fault_area_iou","precision","recall"):
            self.assertEqual(r[k], pooled(expected["R2"])[k])
        self.assertEqual(r["input_scene_iou"], .25)
        self.assertEqual(r["false_additions"], 2)

    def test_no_gate_and_clear_controls(self):
        x = np.array([0])
        for clean in (x, np.array([0,1])):
            c, valid, flags = ev.describe(x, clean, clean, np.empty((0,3), int))
            c.update({k:0 for k in ev.NAMES})
            self.assertEqual(c["empty_gate"],1)
            self.assertEqual(ev.ratios(c)["scene_iou"],1/len(clean))
            if len(clean)==1:
                self.assertIsNone(ev.ratios(c)["fault_area_iou"])

    def test_calibration_only_on_val(self):
        hist = np.zeros((4,1001),int)
        hist[0,450], hist[1,400] = 3, 10
        self.assertEqual(ev.calibrate(hist,dict(area_hit=1,area_union=4)),450)
        with self.assertRaisesRegex(ValueError, "validation only"):
            ev.evaluate(SimpleNamespace(dataset=SimpleNamespace(split="test")), *([None]*6), sweep=True)


if __name__ == "__main__":
    unittest.main()
