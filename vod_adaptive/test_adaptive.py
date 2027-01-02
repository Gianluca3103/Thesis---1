"""Use the staged wide-grid overlay as the Ubuntu launcher does."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from aura_fog.localization import centers, keys
from aura_fog.r2_compare import core
from vod_a import inputs, train
from vod_a.release import write
from vod_wide.run import grid_check
from vod_wide.loss_trials import attach, offset_labels
from . import ops, cache, geometry, model, run


class Targets(unittest.TestCase):
    def setUp(self):
        grid_check()
        self.cfg = model.config("D")
        self.ids = inputs.gate_keys(np.array([[5,128,i] for i in range(10,110,15)]))
        xyz = centers(self.ids)
        self.clean = xyz.copy()
        self.clean[:,0] += [.02,.2,.4,.6,.8,.9,.13]
        self.clean = np.vstack([self.clean, xyz[0]+[.06,0,0]])
        self.seen = keys(self.clean[6:7])
        self.data = cache.correspondence(self.ids, self.clean, self.seen, self.cfg.radii)

    def test_bands_centroids_and_measured_exclusion(self):
        np.testing.assert_array_equal(self.data["band"],[0,1,2,3,4,-1,-1])
        np.testing.assert_allclose(self.data["delta"][:,0],[.04,.2,.4,.6,.8,0,0],atol=1e-6)
        np.testing.assert_array_equal(cache.reband(self.data,model.config("B")),[0,1,2,-1,-1,-1,-1])
        np.testing.assert_array_equal(self.data["occupied"], self.data["band"]==0)
        with self.assertRaises(ValueError):
            cache.correspondence(self.seen,self.clean,self.seen,self.cfg.radii)

    def test_empty_sets(self):
        for ids in (self.ids,self.ids[:0]):
            data = cache.correspondence(ids,self.clean[:0],self.seen,self.cfg.radii)
            self.assertFalse(data["valid"].any())
            self.assertEqual(len(data["delta"]),len(ids))

    def test_cache(self):
        with TemporaryDirectory() as root:
            file = Path(root)/"x.npz"
            inputs.save_npz(file, stamp="a", **self.data)
            loaded = cache.read_frame(file,"a",self.ids)
            np.testing.assert_array_equal(loaded["delta"],self.data["delta"])
            for name,dtype in zip(("ids","delta","band","valid"),("i4","f4","i1","?")):
                self.assertEqual(loaded[name].dtype,np.dtype(dtype))
            for stamp,ids in (("b",self.ids),("a",self.ids[::-1])):
                with self.assertRaises(ValueError):
                    cache.read_frame(file,stamp,ids)

    def test_baseline(self):
        cfg = model.config("baseline")
        net = torch.nn.Module()
        net.diffusion_channels = 128
        attach(net,"cpu")
        head = net.point_offset_head
        torch.nn.init.normal_(head.layers[-1].weight, std=.1)
        x = torch.randn(len(self.ids),128)
        cells = torch.tensor([[0,k//5120,k//20%256,k%20] for k in self.ids])
        logits = torch.randn(len(x))
        labels = cache.targets([dict(adaptive=dict(**self.data,missing=self.ids[:1],measured=self.seen))],
                               cfg,"cpu")
        loss,delta,*_ = ops.objective(x,logits,cells,head,labels,torch.tensor(.7),cfg)
        _, target = offset_labels(self.clean,np.unique(keys(self.clean)),self.seen,self.ids)
        old = (.7+core._occupancy_bce(logits,labels[1]==0,3.5,"mean")+
               .2*torch.nn.functional.smooth_l1_loss(head(x[:1]),torch.from_numpy(target),beta=.2))
        torch.testing.assert_close(loss,old)
        np.testing.assert_array_equal(keys(centers(self.ids)+delta.detach().numpy()), self.ids)

    def test_independent_means(self):
        p = torch.full((5,3),.2,requires_grad=True)
        loss,detail = ops.regression(p,p.detach()*0,torch.tensor([0,1,1,1,-1]),self.cfg)
        self.assertAlmostEqual(float(loss.detach()),.9*1.8,places=5)
        self.assertEqual(detail[0].tolist(),[1,3,0,0,0])
        loss.backward()
        self.assertEqual(p.grad[-1].abs().sum(),0)


class Gradients(unittest.TestCase):
    def test_head(self):
        cfg = model.config("D")
        head = ops.AdaptiveHead(cfg)
        x = torch.randn(4,128)
        y = head(x)
        self.assertEqual(y.abs().sum(),0)
        y.sum().backward()
        torch.testing.assert_close(head.layers[-1].bias.grad,torch.full((3,),3.2))
        torch.nn.init.constant_(head.layers[-1].bias,1000.)
        self.assertLessEqual(head(x).norm(dim=1).max().item(),.800001)

    def test_weights_and_bounds(self):
        xyz = torch.tensor([[2.04,.16,-1.23],[-.001,0.,0.],[51.2,0.,0.]])
        valid,hard,_,weights,inside = ops.splats(xyz, torch.zeros(3,dtype=torch.long))
        self.assertEqual(valid.tolist(),[True,False,False])
        self.assertTrue(inside.all())
        torch.testing.assert_close(weights.sum(1),torch.ones(1))
        self.assertEqual(hard.item(),keys(xyz[:1].numpy())[0])

    def test_union_and_ste(self):
        for variant in ("classic","gradient_separated"):
            x = torch.tensor([[1.12,.12,-.83]]*3,requires_grad=True)
            b = torch.tensor([0,0,1])
            k = torch.tensor(int(keys(x.detach().numpy())[0]))
            logits = torch.zeros(3,requires_grad=True)
            empty = b[:0]
            domain,h,y = ops.voxelize(x,b,logits.sigmoid(),empty,k[None]+5120,empty,variant)
            self.assertEqual(h[domain==k].item(),.75)
            self.assertEqual(h[domain==k+ops.SIZE].item(),.5)
            self.assertEqual(int((h>0).sum()),2)
            loss = ops.wbce(h,y,3.5,1e-4)
            loss.backward()
            for grad in (x.grad,logits.grad):
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(float(grad.abs().sum()),0)
            if variant=="gradient_separated":
                self.assertAlmostEqual(logits.grad[0].item(), .125*(1-2e-4)/(.25+.5e-4)/len(h),
                                       places=5)

    def test_measured_exclusion_and_out_of_gate(self):
        p = torch.tensor([[1.33,.1,-.8],[1.13,.1,-.8]])
        k = torch.from_numpy(keys(p.numpy())).long()
        d,h,y = ops.voxelize(p,torch.zeros_like(k),torch.ones(2),k[1:],k,k[1:],"classic")
        self.assertNotIn(k[1], d)
        self.assertEqual(h[d==k[0]].item(),1)
        self.assertEqual(y.sum(),1)

    def test_empty_positive_gradient(self):
        p = torch.tensor([0.,1.],requires_grad=True)
        loss = ops.wbce(p,torch.tensor([1.,0.]),3.5,.0001)
        loss.backward()
        torch.testing.assert_close(p.grad,torch.tensor([-17496.5,4999.]))
        self.assertTrue(torch.isfinite(loss))

    def test_saturated_union(self):
        p = torch.tensor([1.,.75,1.,1.],requires_grad=True)
        result = ops.union(torch.tensor([0,0,1,1]),p,2)
        result.sum().backward()
        torch.testing.assert_close(result, torch.ones(2))
        torch.testing.assert_close(p.grad,torch.tensor([.25,0.,0.,0.]))

    def test_empty_candidates(self):
        p = torch.zeros(0,requires_grad=True)
        x = torch.empty(0,3,requires_grad=True)
        ids = torch.empty(0,dtype=torch.long)
        _,h,y = ops.voxelize(x,ids,p,ids,torch.tensor([7]),ids,"gradient_separated")
        self.assertEqual(h.item(),0.)
        loss = ops.wbce(h,y,3.5,.0001)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))

    def test_end_to_end_objective(self):
        cells = torch.tensor([[0,15,12,2],[0,16,12,2],[1,15,12,2]])
        k = ops.index(cells[:,0],cells[:,1:])
        for arm in "ABCDEF":
            cfg = model.config(arm)
            head = ops.AdaptiveHead(cfg)
            x = torch.randn(3,128,requires_grad=True)
            logits = torch.tensor([-.2,.2,.3],requires_grad=True)
            labels = (torch.ones(3,3)*.03, torch.tensor([1,0,-1]), k[1:2], k[:0])
            total, _, stats, _ = ops.objective(x,logits,cells,head,labels,x.square().mean(),cfg)
            total.backward()
            self.assertTrue(torch.isfinite(stats).all())
            self.assertGreater(head.layers[-1].bias.grad.norm().item(),0)
            self.assertGreater(logits.grad.norm().item(),0)


class Placement(unittest.TestCase):
    def test_merged(self):
        xyz = np.array([[1.,0.,0.],[1.001,0.,0.],[1.03,0.,0.],[1.05,0.,0.]])
        fog = np.array([[1.051,0.,0.,.9]])
        original = fog.copy()
        out,p,n = geometry.merge(xyz,np.array([.5,.8,.4,.7]),fog,.002)
        self.assertEqual(n,1)
        np.testing.assert_allclose(out[:,0],[1.0005,1.03])
        np.testing.assert_allclose(p,[.8,.4])
        np.testing.assert_array_equal(geometry.fuse(fog,out)[:1],fog[:,:3])
        np.testing.assert_array_equal(original,fog)

    def test_chain(self):
        xyz = np.array([[i*.0016,0.,0.] for i in range(5)])
        out,_,_ = geometry.merge(xyz,np.ones(5),xyz[:0],.002)
        self.assertEqual(len(out),3)

    def test_report_and_oob(self):
        cfg = model.config("D")
        clean = np.array([[.3,.1,-.875]],"f4")
        ids = keys(np.array([[.1,.1,-.875],[.1,.3,-.875]]))
        d = np.array([[.2,0.,0.],[-.2,0.,0.]])
        placed = geometry.place(ids,d,np.ones(2),clean[:0],cfg)
        report = geometry.Report()
        report.add(clean,clean[:0],ids,ids,d,placed,cfg)
        summary = report.summary()
        self.assertEqual(summary["merged"]["fault"]["iou"],1.)
        self.assertEqual(summary["merged"]["fault"]["fscore_0p05"],1.)
        self.assertEqual(summary["counts"]["fp_to_tp"],1)
        self.assertEqual(summary["oob_rate"],.5)


class Dummy(torch.nn.Module):
    diffusion_channels = 3
    def __init__(self):
        super().__init__()
        self.latent_compressor = self.latent_expander = torch.nn.Identity()
        self.scene_residuals = SimpleNamespace(prepare_radar=lambda r,m,n:(r,m))
        self.k_reuse = True
        self.calls = []
        self.param = torch.nn.Parameter(torch.tensor(.2))

    def prepare_radar_rollout(self, cells, xt, faulty, radar, present, schedule):
        return schedule, None, None

    def radar_step(self,cells,x,b,t,static,compact,maps):
        self.calls.append((x.detach(),int(t[0])))
        return x*self.param

    def forward(self,cells,x,faulty,radar,present,t,maps):
        return self.radar_step(cells,x,None,t,None,None,maps)


class Sampling(unittest.TestCase):
    def test_batch_update_and_validation(self):
        cfg = model.config("D")
        n = Dummy()
        n.diffusion_channels = 128
        n.point_offset_head = ops.AdaptiveHead(cfg)
        cells = torch.tensor([[0,15,12,2],[0,16,12,2],[1,15,12,2],[1,16,12,2]])
        ids = ops.index(cells[:2,0],cells[:2,1:]).numpy()
        labels = cache.correspondence(ids,centers(ids[:1]),[],cfg.radii)
        labels.update(missing=ids[:1],measured=ids[:0])
        rows = [dict(adaptive=labels, radar_target_xyz=None, fine_zyx=cells[:2,1:].flip(1),
                     frame_id=fid, faulty_xyz=None, filtered_radar=None, fault_p=None)
                for fid in ("10","12")]
        observed = torch.zeros(4,dtype=torch.bool)
        x = torch.randn(4,128)
        def prepare(inputs,decoder,device,losses):
            self.assertEqual("radar_target_xyz" in inputs[0],losses)
            return cells,cells,x if losses else None,None,x,None,None,None,observed
        fast = SimpleNamespace(prepare_fine_batch=prepare,scene_maps=lambda *args:())
        m = SimpleNamespace(net=n,ema=n,fast=fast,cfg=cfg,device="cpu",decoder=None,
            opt=SimpleNamespace(seed=3103,x0_clip=8),alpha=torch.linspace(.999,.00001,1000),
            optimizer=torch.optim.AdamW(n.parameters(),lr=1e-4))
        def decode(d,coords,z):
            return SimpleNamespace(coordinates=coords,logits=z[:,0])
        with patch.object(core,"decode_codes",decode):
            stats = run.Stats()
            run.update(m,rows,1,stats)
            self.assertGreater(stats.finish()["head_grad"],0)
            with torch.no_grad():
                val = model.forward(m,rows,losses=True)
                pred = model.forward(m,rows,losses=False)
            torch.testing.assert_close(val[0],pred[0])
            torch.testing.assert_close(val[1],pred[1])

    def test_resumable_prepared_loader(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepared = root/"prepared"
            folder = root/"offsets"
            prepared.mkdir()
            (root/"radar_5frames/training/velodyne").mkdir(parents=True)
            vel = root/"lidar/training/velodyne"
            vel.mkdir(parents=True)
            sites = np.array([[5,128,x] for x in (100,110,111,180)],"i4")
            k = inputs.gate_keys(sites)
            xyz = centers(k[:2]).astype("f4")
            np.column_stack((xyz,np.ones(2,"f4"))).tofile(vel/"00001.bin")
            mask = np.zeros((20,256,256),bool)
            mask[tuple(sites.T)] = True
            write(root/"assignment.json",dict(train=[["00001",4]],val=[["00001",4]]))
            write(prepared/"ready.json",dict(cutoff=300,unsupported=[],plan={}))
            np.savez(prepared/"00001.npz",target=k[:2],ng=k[:1],observed=k[:1],
                     support=np.packbits(mask),radar=np.ones((3,7),"f4"))
            for name in ("train","val"):
                np.save(prepared/(name+".npy"),np.ones((1,676),"f4"))
            info = dict(radii=model.config("D").radii)
            with patch.object(inputs,"geometry",return_value=np.eye(4)):
                cache.build(root,root,folder,info,0)
            with patch.object(cache,"correspondence",side_effect=AssertionError):
                cache.build(root,root,folder,info,0)
                labels = cache.Labels(root,folder,"val",info,original=prepared)
                row = train.FogRows(prepared,"val",include_ground=True,offset_labels=labels)[0]
                np.testing.assert_array_equal(row["adaptive"]["band"], [0,1,-1])
                np.testing.assert_array_equal(row["radar_gate"],k)

    def test_steps(self):
        cells = torch.zeros((2,4),dtype=torch.int32)
        x = torch.randn(2,3)
        alpha = torch.linspace(.999,.00001,1000)
        for steps in (1,2,4):
            cfg = model.config("D",steps)
            cfg.recompute = False
            for train in (False,True):
                net = Dummy()
                y,prev = model.sample(net,cells,x,None,None,alpha,["10"],[2],(),3103,8,cfg,
                                      x if train else None, True)
                self.assertEqual(len(net.calls),steps)
                if train:
                    self.assertEqual(net.calls[0][1],core._h_start_steps(["10"],3103)[0])
                    self.assertEqual(len(prev),steps-1)
                    y.sum().backward()
                    self.assertTrue(torch.isfinite(net.param.grad))
                else:
                    self.assertEqual(net.calls[0][1],999)
                    torch.testing.assert_close(net.calls[0][0],core._frame_noise(net,cells,x,["10"],3103,[2]))


if __name__=="__main__":
    unittest.main()
