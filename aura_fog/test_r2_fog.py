"""Run with the e07530f model source first on PYTHONPATH. No trained data required."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from .r2_compare import ARMS, EMPTY, Reconstructor, compare, core, gate_keys, read
from .r2_metrics import combine, finish, pooled, score


def arr(*ids):
    return np.array(ids, dtype=np.int32)


class MetricTests(unittest.TestCase):
    def example(self):
        # The true area contains two separate damaged columns. The fog echo in
        # key 4 must remain, while missing key 160 counts against both methods.
        p = dict(zip(ARMS, [(EMPTY,EMPTY), (arr(2,3,320),arr(2,3,320)),
                            (arr(2),arr(2)),(arr(2,3),arr(2,3))]))
        return score(arr(1,4,321),arr(1,2,160,321),arr(2,160),arr(2),p)

    def test_matched_reference(self):
        d = self.example()
        a,b,c = [pooled(d[name]) for name in ARMS[:3]]
        self.assertAlmostEqual(a["scene_iou"],2/5)
        self.assertAlmostEqual(b["scene_iou"],3/7)
        self.assertAlmostEqual(c["scene_iou"],3/5)
        self.assertAlmostEqual(b["fault_area_iou"],2/5)
        self.assertAlmostEqual(c["fault_area_iou"],2/4)
        self.assertAlmostEqual(c["fault_additions_iou"],1/2)
        self.assertAlmostEqual(b["all_additions_iou"],1/4)
        self.assertEqual(b["intact_tile_fp"],1)
        self.assertEqual(c["non_ground_recall"],1)
        self.assertEqual(c["recall"],.5)
        self.assertEqual(c["gate_recall"],.5)
        self.assertAlmostEqual(b["shared_gate_iou"],1/3)
        self.assertEqual(c["shared_gate_iou"],1)

    def test_excluded_target_still_counts(self):
        d = score(arr(3),arr(1,2,3),arr(1,2),arr(1,2),
                  dict(zip(ARMS, [(EMPTY,EMPTY),(arr(1,2),arr(1,2)),
                                  (arr(1),arr(1)),(arr(1),arr(1))])))
        self.assertAlmostEqual(pooled(d[ARMS[2]])["shared_gate_iou"],.5)

    def test_clear_control_and_empty_gates(self):
        p = {arm:(EMPTY,EMPTY) for arm in ARMS}
        p["R2"] = (arr(2,3),arr(2,3))
        d = score(arr(1),arr(1),EMPTY,EMPTY,p)
        self.assertIsNone(pooled(d["R2"])["fault_area_iou"])
        self.assertEqual(d["R2"]["outside_fault_fp"],2)
        self.assertEqual(pooled(d[ARMS[-1]])["scene_iou"],1)
        self.assertEqual(pooled(d["R2"])["scene_iou"],1/3)

    def test_guardrails(self):
        for sites,added in [(arr(1),EMPTY),(arr(2),arr(3)),(arr(2),arr(2,2))]:
            with self.assertRaises(ValueError):
                score(arr(1),arr(1,2),arr(2),arr(2),{arm:(sites,added) for arm in ARMS})
        p = {arm:(EMPTY,EMPTY) for arm in ARMS}
        p[ARMS[2]] = (arr(2),arr(2))
        with self.assertRaisesRegex(ValueError,"expanded"):
            score(arr(1),arr(1,2),arr(2),arr(2),p)

    def test_reports(self):
        d = self.example()
        records = [dict(level=4,scene=str(i),side="front",frame=str(i),arms=d) for i in range(2)]
        self.assertEqual(combine(records)[0]["views"],2)
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            finish(path,{},records)
            data = read(path/"results.json")
            a = data["paired_vs_R2"][0]
            self.assertAlmostEqual(a["delta_pp"],100*(3/5-3/7))
            np.testing.assert_allclose(a["ci95_pp"], [a["delta_pp"]]*2)

    def test_gate_before_denoising(self):
        seen = []
        def predict(fid, xyz, radar, sites, noise):
            seen.append(noise.flatten().tolist())
            return np.ones(len(sites),bool), np.ones(len(sites),bool)
        # Sorted ZYX keys fall in tiles 0,16,32. The baseline uses all sites.
        sites = np.array([[0,0,0],[0,0,10],[0,0,20]])
        np.testing.assert_array_equal(gate_keys(sites),[0,25600,51200])
        probs = np.zeros(256)
        probs[[0,16,32]] = [20,4000,8000]
        _, p = compare("42",np.array([[10.,0.,0.,0.]],"f4"),None,sites,probs,
                       {"healthy_1pct":.5,"iou":.3},SimpleNamespace(predict=predict),
                       torch.arange(3)[:,None])
        self.assertEqual(seen,[[0,1,2],[2],[1,2]])
        self.assertEqual(len(p[ARMS[2]][1]),1)


class RolloutTests(unittest.TestCase):
    def test_shared_noise_and_native_rollout(self):
        # Exercise the pinned four-step sampler with a tiny deterministic stand-in.
        calls = []
        class Denoiser:
            diffusion_channels = 2
            def __call__(self, parents, xt, faulty, radar, present, t):
                calls.append((t.item(), xt.clone()))
                return (xt*.001).tanh()
        class Fast:
            def prepare_fine_batch(self,rows,decoder,device,training_target):
                self.assert_no_labels(rows[0], training_target)
                cols = rows[0]["fine_zyx"].int().flip(1)
                coords = torch.cat([torch.zeros((len(cols),1),dtype=torch.int32),cols],1)
                observed = torch.zeros(len(cols),dtype=torch.bool)
                return coords,coords,None,None,torch.zeros(len(cols),2),observed,None,None,observed
            def assert_no_labels(self,row,training_target):
                if training_target or set(row)!={"frame_id","faulty_xyz","filtered_radar","fine_zyx"}:
                    raise AssertionError("Unexpected labels")
        from unittest.mock import patch
        r = Reconstructor.__new__(Reconstructor)
        r.device = torch.device("cpu")
        r.opt = SimpleNamespace(seed=3103,validation_steps=4,prediction_type="x0",x0_clip=8.,latent_scale=1.)
        r.model,r.fast,r.decoder,r.cutoff = Denoiser(),Fast(),None,.5
        r.alpha = core.cosine_alpha_bars(device=r.device)
        noise = r.noise("123",5)
        def decode(decoder, parents, codes):
            return SimpleNamespace(coordinates=parents,logits=codes[:,0])
        with patch.object(core,"decode_codes",decode):
            r.predict("123",np.ones((2,3),"f4"),np.ones((1,7),"f4"),
                      np.array([[0,1,2],[1,2,3]]),noise[[1,4]])
        self.assertEqual([v for v,_ in calls],[999,666,333,0])
        torch.testing.assert_close(calls[0][1],noise[[1,4]])
        torch.testing.assert_close(r.noise("123",5),noise)


if __name__ == "__main__":
    unittest.main()
