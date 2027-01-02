"""Run in the staged intensity training environment."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import torch

from aura_fog import radius_eval
from aura_fog.r2_compare import core
from vod_a import train
from . import intensity as it, loss_trials as lt


class Intensity(unittest.TestCase):
    def setUp(self):
        self.sites = np.array([[5,128,x] for x in (100,110,180,185)], "i4")
        self.ids = it.inputs.gate_keys(self.sites)
        self.center = lt.centers(self.ids).astype("f4")
        points = np.column_stack((self.center[[0,1,1]],np.array([9,2,6],"f4")))
        ids,values = it.labels(points,self.ids[:2],self.ids[:1],self.ids)
        np.testing.assert_array_equal(ids,self.ids[1:2])
        np.testing.assert_array_equal(values,[4])
        self.row = dict(frame_id="2", fine_zyx=torch.from_numpy(self.sites),
                        intensity_ids=torch.from_numpy(ids),intensity_values=torch.from_numpy(values/10),
                        faulty_xyz=None,filtered_radar=None, radar_target_xyz=None, fault_p=None)
        self.fine = torch.tensor([[0,x,y,z] for z,y,x in self.sites])
        self.labels = torch.tensor([True,True,False,False])
        self.seen = torch.tensor([True,False,False,False])
        self.latent = torch.ones((4,128), requires_grad=True)
        self.net = torch.nn.Module()
        self.net.diffusion_channels = 128
        self.net.supervise_each_x0 = True
        self.net.latent_expander = torch.nn.Identity()
        it.attach(self.net,dict(scale=10,mean=.7),"cpu")

    def test_loss(self):
        pos = self.labels & ~self.seen
        args = self.net,self.latent,[self.row],self.fine,pos,"cpu"
        mean = it.loss(*args,None)
        torch.testing.assert_close(mean,it.loss(*args,(10,6,2,0))*2)
        mean.backward()
        self.assertGreater(self.latent.grad[1].abs().sum().item(),0)
        self.assertFalse(self.latent.grad[[0,2,3]].any())
        with self.assertRaises(ValueError):
            it.expected([self.row],self.fine[0:1],"cpu")

    def test_staged_training_and_validation(self):
        def sample(*args,**kwargs):
            kwargs["intermediate_x0"].extend([self.latent]*3)
            return self.latent
        decoder_out = SimpleNamespace(coordinates=self.fine, logits=self.latent[:,0])
        data = (self.fine,self.fine,torch.zeros_like(self.latent),self.labels,
                self.latent,self.seen,None,self.labels,self.seen)
        fast = SimpleNamespace(prepare_fine_batch=lambda *a:data, occupied=None,scene_maps=lambda *a:None)
        with patch.object(core,"_sample",sample), patch.object(core,"decode_codes",return_value=decoder_out), \
             patch.object(core,"diffusion_to_lidar",lambda m,x:x), patch.object(core,"_scene_maps",return_value=None):
            mse, bce, detail = core._losses([self.row],None,self.net,None,"cpu",
                latent_scale=1.,rollout_steps=4,gradient_steps=4,seed=1,generated_bce=True,
                deterministic_noise=False,conditioner=fast,prepared=data,connected=True,
                prediction_type="x0",intensity_weight=.1,occupied_weight=3.5)
            (mse+bce+.1*detail["intensity_loss"]).backward()
            self.assertGreater(float(self.net.intensity_head[-2].bias.grad.abs().sum()),0.)
            opt = SimpleNamespace(seed=1,x0_clip=8.,occupied_weight=3.5,mse_weight=1.,
                                  bce_weight=1.,intensity_weight=.1,point_offset_weight=0.)
            radius_eval.inference([self.row],self.net,None,fast,None,opt,"cpu",True)
            value,_,count = self.row["intensity_stats"]
            self.assertEqual(count,1)
            self.assertAlmostEqual(value,float(detail["intensity_loss"].detach()))
            self.assertAlmostEqual(train.validation_loss(opt,dict(x0_mse=1.,wbce=2.,intensity_loss=value)),
                                   3+.1*value)

    def test_export(self):
        from .intensity_pp import merge
        p = np.array([.99,.9,.45,.2],"f4")
        self.row["predicted_intensity"] = np.array([5,4,3,2],"f4")
        a,b = it.export_pair(self.row,(p,~self.seen.numpy()),(self.center[1:2],self.center[1:3]),.4)
        np.testing.assert_array_equal(a[:,3],[4])
        np.testing.assert_array_equal(b[:,3],[4,3])
        np.testing.assert_array_equal(b[:,:3],self.center[1:3])
        measured = np.array([[1,2,3,7]],"f4")
        for zero in (True,False):
            output = merge(measured,b,zero)
            np.testing.assert_array_equal(output[:1],measured)
            np.testing.assert_array_equal(output[1:,:3],b[:,:3])
            np.testing.assert_array_equal(output[1:,3],[0,0] if zero else [4,3])
