"""Lightweight tests for the three-loss suite, run with its private R2 overlay."""
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from aura_fog import radius_eval
from aura_fog.r2_compare import core
from vod_a import inputs, repair, train
from . import loss_trials as lt
from .run import grid_check


class LossRuns(unittest.TestCase):
    def setUp(self):
        grid_check()
        self.sites = np.array([[5,128,x] for x in (100,110,180,185)], "i4")
        self.ids = inputs.gate_keys(self.sites)
        self.center = lt.centers(self.ids)
        # One measured voxel, one missing positive with two returns, two negatives.
        xyz = self.center[[0,1,1]].copy()
        xyz[1:,0] += [.02,.06]
        hits, offsets = lt.offset_labels(xyz,self.ids[:2],self.ids[:1],self.ids)
        self.row = dict(frame_id="2", fine_zyx=torch.from_numpy(self.sites),
                        offset_hits=torch.from_numpy(hits), offset_target=torch.from_numpy(offsets))
        self.fine = torch.tensor([[0,x,y,z] for z,y,x in self.sites])
        self.labels = torch.tensor([True,True,False,False])
        self.seen = torch.tensor([True,False,False,False])
        self.latent = torch.ones((4,128), requires_grad=True)
        self.net = torch.nn.Module()
        self.net.diffusion_channels = 128
        self.net.supervise_each_x0 = True
        self.net.latent_expander = torch.nn.Identity()
        lt.attach(self.net, "cpu")

    def test_loss_weights(self):
        for name, weight, delta in (("wbce",3.5,0), ("bce",1.,0), ("wbce_offset",3.5,.2)):
            opt = SimpleNamespace(occupied_weight=3.5, point_offset_weight=0.,
                                  mse_weight=1., bce_weight=1.)
            lt.configure(name,opt,dict(training={}))
            loss = core._occupancy_bce(torch.zeros(2),torch.tensor([0,1]),opt.occupied_weight,"mean")
            self.assertAlmostEqual(float(loss), math.log(2)*(weight+1)/2, places=6)
            total = train.validation_loss(opt,dict(wbce=2.,x0_mse=1.,point_offset_loss=.3))
            self.assertAlmostEqual(total,3.+delta*.3)

    def test_labels_and_order(self):
        target = lt.targets([self.row],self.fine[1:2],"cpu")
        np.testing.assert_allclose(target.numpy(),[[.4,0.,0.]],atol=1.e-5)
        with self.assertRaises(ValueError):
            lt.targets([self.row], self.fine[:1],"cpu")

    def test_placement(self):
        self.row["predicted_offsets"] = np.full((4,3),.5)
        result = repair.additions(self.row,self.ids[:1], np.array([1.,.6,.1,.2]),
                                  (~self.seen).numpy(),.5)
        np.testing.assert_array_equal(lt.keys(result),self.ids[1:2])
        np.testing.assert_allclose(result,self.center[1:2]+lt.STEP/4,atol=1.e-5)
        with self.assertRaises(ValueError):
            lt.place(self.ids, np.ones((4,3))*2)

    def test_joint_gradient_and_validation(self):
        def sample(*args, **kwargs):
            kwargs["intermediate_x0"].extend([self.latent]*3)
            return self.latent
        decoder_out = SimpleNamespace(coordinates=self.fine, logits=self.latent[:,0])
        data = (self.fine,self.fine,torch.zeros_like(self.latent),self.labels,
                self.latent,self.seen,None,self.labels,self.seen)
        fast = SimpleNamespace(prepare_fine_batch=lambda *a:data, occupied=None,scene_maps=lambda *a:None)
        self.row.update(faulty_xyz=None, filtered_radar=None, radar_target_xyz=None, fault_p=None)
        with patch.object(core,"_sample",sample), patch.object(core,"decode_codes",return_value=decoder_out), \
             patch.object(core,"diffusion_to_lidar",lambda m,x:x), patch.object(core,"_scene_maps",return_value=None):
            mse, bce, detail = core._losses([self.row],None,self.net,None,"cpu",
                latent_scale=1.,rollout_steps=4,gradient_steps=4,seed=1,generated_bce=True,
                deterministic_noise=False,conditioner=fast,prepared=data,connected=True,
                prediction_type="x0",point_offset_weight=.2,occupied_weight=3.5)
            self.assertAlmostEqual(float(detail["point_offset_loss"].detach()),.1,places=5)
            (mse+bce+.2*detail["point_offset_loss"]).backward()
            self.assertGreater(float(self.net.point_offset_head.layers[-1].bias.grad.abs().sum()),0.)
            radius_eval.inference([self.row],self.net,None,fast,None,
                                  SimpleNamespace(seed=1,x0_clip=8.,occupied_weight=3.5),"cpu",True)
            self.assertEqual(self.row["offset_stats"][1],3)
            self.assertAlmostEqual(self.row["offset_stats"][0],.3,places=5)
            self.assertEqual(self.row["predicted_offsets"].shape,(4,3))
