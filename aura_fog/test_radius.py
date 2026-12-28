"""Run with the e07530f R2 tree first on PYTHONPATH."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from HDD_Model.fast_spconv import RadarSites
from models.radar_lidar_stage2.benchmark_backbones import CommonFusion, SharedGridSpConvUNet
from .radius_data import (SHAPE, GRID, SEED, FOLDS, CUTOFF, RadiusRows, active, dual_gate,
                          raw, scene_folds, mapped)
from .radius_eval import calibrate, ratios, describe, count
from .radius_model import ProbabilityR2, paired_noise, core
from .run_radius import Trial
from . import run_radius
from .r2_compare import gate_keys


class TestGate(unittest.TestCase):
    def test_radius_logic(self):
        points = np.array([[10.,i*.28,0.] for i in range(6)],"f4")
        coverage = np.zeros(SHAPE,bool)
        coverage[8,80,40:73] = True
        p = np.ones(256,"f4")
        small,wide = np.unpackbits(dual_gate(points,coverage,p),axis=1).reshape(2,*SHAPE)
        np.testing.assert_array_equal(np.argwhere(small),raw.gate_coordinates(
            points,dict(kind="full_scan"),coverage))
        self.assertTrue(small.any() and (wide>small).any())
        self.assertFalse((wide<small).any())
        self.assertFalse(dual_gate(points,coverage,p*0).any())
        self.assertFalse(dual_gate(np.repeat(points[:5],10,axis=0),coverage,p).any())
        self.assertFalse(active(np.array([.357299]))[0])
        self.assertTrue(active(np.array([CUTOFF]))[0])

    def test_cross_fit(self):
        names = [str(i) for i in range(17)] * 2
        folds = scene_folds(names)
        self.assertEqual(len(folds),17)
        self.assertEqual(set(folds.values()),set(range(FOLDS)))
        self.assertEqual(folds,scene_folds(reversed(names)))

    def test_saved_order_and_paired_noise(self):
        packed = np.zeros((2,*SHAPE),bool)
        packed[:,2,1,16] = True
        packed[:,0,22,12] = True
        packed[1,0,9,142] = True
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)/"paired.bin"
            path.write_bytes(np.packbits(packed).tobytes())
            noise = []
            for arm in (0,1):
                ds = RadiusRows.__new__(RadiusRows)
                ds.split,ds.arm = "train",arm
                ds.rows = [dict(frame_id="0",fine_zyx=None)]
                ds.p = np.linspace(.4,.99,256,dtype="f4")[None,:]
                ds.address = [(path,0)]
                row = ds[0]
                k = gate_keys(row["fine_zyx"].numpy())
                np.testing.assert_array_equal(ds.p[0,GRID.tile(k)],row["fault_p"].numpy())
                n = len(k)
                with paired_noise([row]):
                    a = torch.empty(n,0)
                    noise.append(core._frame_noise(SimpleNamespace(diffusion_channels=3),a,a,["0"],42,[n]))
            torch.testing.assert_close(noise[0],noise[1][[1,2]])
            mapped.cache_clear()

    def test_missed_views_count(self):
        clean = torch.tensor([[1.,0.,0.],[3.,1.,0.],[2.,-1.,0.]])
        row = dict(frame_id="2",full_clean_xyz=clean,non_ground_xyz=clean,
                   faulty_xyz=clean[:2],fault_kind="partial_loss_30",
                   fine_zyx=torch.empty(0,3,dtype=torch.int32),
                   reference_gate=torch.tensor([[8,75,10]],dtype=torch.int32))
        stats,valid,flags = describe(row,"val",SEED)
        c = count(stats,flags.numpy(),valid.numpy())
        self.assertAlmostEqual(ratios(c)["scene_iou"],2/3)
        self.assertEqual(ratios(c)["coverage"],0)
        self.assertEqual(c["empty_gate"],1)

    def test_calibration(self):
        hist = np.zeros((5,1001),int)
        hist[0,299],hist[1,279],hist[2,800] = 9,5,50
        self.assertEqual(calibrate(hist,dict(measured_inside=1,missing=13)),299)

    def test_limits(self):
        trial = Trial.__new__(Trial)
        trial.best = dict(epoch=10)
        trial.history = [0]*14
        self.assertFalse(trial.done())
        trial.history.append(0)
        self.assertTrue(trial.done())
        trial.best = dict(epoch=40)
        trial.history = [0]*40
        self.assertTrue(trial.done())


class TinyContext(nn.Module):
    variant = "R2"
    def prepare_radar(self, radar, maps, n):
        return radar.direct, (maps, None)


class TinyBase(nn.Module):
    diffusion_channels = 128
    prepare_radar_rollout = SharedGridSpConvUNet.prepare_radar_rollout

    def __init__(self):
        super().__init__()
        self.scene_residuals = TinyContext()
        self.fusion = CommonFusion(radar_channels=256,latent_channels=256,latent_stride=1,
                                   output_channels=64,lidar_adapter=True,diffusion_channels=128)
        self.fusion.use_radar_pair()
        self.latent_compressor = nn.Linear(256,128)
        self.out = nn.Linear(64,128)

    def forward_sites(self,parents,features,n,compact,scene_maps):
        return self.out(features)


class TestProbability(unittest.TestCase):
    def test_matched_start_and_independent_resume(self):
        from copy import deepcopy
        from contextlib import ExitStack

        def build(settings, device):
            return (nn.Identity(), nn.Identity(), TinyBase(), SimpleNamespace(), None,
                    {"training": {"seed": settings.seed}})

        def train(stream, decoder, net, optimizer, *args, **kwargs):
            optimizer.zero_grad()
            net.net.out.weight.square().sum().backward()
            optimizer.step()
            return dict(total_loss=.2, generated_bce=.18, x0_mse=.02)

        with tempfile.TemporaryDirectory() as name, ExitStack() as stack:
            path = Path(name)
            (path/"ready.json").write_text("{}")
            (path/"cache").mkdir()
            (path/"cache/manifest.json").write_text("{}")
            args = SimpleNamespace(work=path, out=path, cache=path, workers=0, sites=32)
            def replace(name, fn):
                stack.enter_context(patch.object(run_radius, name, fn))
            replace("build_spconv", build)
            replace("ema_copy", lambda net, *args: deepcopy(net))
            replace("FaultInputs", lambda *args, **kwargs: None)
            class Samples(list):
                sampler = SimpleNamespace(generator=torch.Generator())
            replace("loader", lambda *args: Samples([1]))
            replace("evaluate", lambda *args: dict(wbce=.2, x0_mse=.02,
                    fixed=dict(scene_iou=.62, fault_area_iou=.22, known_gate_iou=.30,
                               counts=dict(outside_fp=40))))
            stack.enter_context(patch.object(core, "_epoch", train))
            small = Trial(args, 1.6)
            start = small.net.net.out.weight.clone()
            small.step()
            wide = Trial(args, 3.2)
            torch.testing.assert_close(start, wide.net.net.out.weight)
            self.assertFalse(torch.equal(start, small.net.net.out.weight))
            self.assertEqual(wide.epoch, 0)
            resumed = Trial(args, 1.6)
            self.assertEqual(resumed.epoch, 1)
            self.assertEqual(resumed.best["epoch"], 1)
            self.assertEqual(len(resumed.optimizer.state), 1)
            torch.testing.assert_close(resumed.net.net.out.weight, small.net.net.out.weight)

    def test_four_pass_feature_and_gradients(self):
        model = ProbabilityR2(TinyBase())
        seen = []
        model.net.fusion.input.register_forward_pre_hook(lambda module,x:seen.append(x[0].detach()))
        coords = torch.tensor([[0,1,2,3],[0,2,3,4]],dtype=torch.int32)
        direct = torch.zeros(2,256)
        radar = RadarSites(coords,direct,direct)
        prob = torch.tensor([[.43],[.72]])
        def sample(train):
            return core._sample(model,coords,direct,torch.zeros(2,dtype=torch.bool),
                radar,core.cosine_alpha_bars(device="cpu"),["123"],steps=4,
                seed=SEED,gradient_steps=4 if train else 0,activation_checkpoint=train,
                prediction_type="x0",scene_maps=(None,prob),site_counts=[2],
                training_latent=direct if train else None)
        generated = sample(True)
        self.assertEqual(len(seen),4)
        generated.square().mean().backward()
        self.assertGreater(float(model.net.fusion.input.weight.grad[:,-1].abs().sum()),0)
        seen.clear()
        sample(False)
        self.assertEqual(len(seen),4)
        for x in seen:
            self.assertEqual(x.shape,(2,277))
            torch.testing.assert_close(x[:,-1:],prob)


if __name__=="__main__":
    unittest.main()
