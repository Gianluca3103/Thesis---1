"""CPU exercises of the pinned direct inputs, radar maps and XGB fusion."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from HDD_Model.fast_spconv import radar_inputs
from HDD_Model.train import attach_context
from models.radar_lidar_stage2.benchmark_backbones import CommonFusion, SharedGridSpConvUNet
from aura_fog import radius_model as rm
from vod_a.train import compare_baseline
from . import context


class Tiny(nn.Module):
    """Use the real fusion and rollout path with a CPU readout in place of sparse CUDA."""
    diffusion_channels = 128
    widths = (64, 128, 256)
    prepare_radar_rollout = SharedGridSpConvUNet.prepare_radar_rollout

    def __init__(self, device):
        super().__init__()
        self.fusion = CommonFusion(256,64,latent_channels=256,latent_stride=1,
                                   lidar_adapter=True,diffusion_channels=128).to(device)

    def forward_sites(self, parents, features, count, compact, scene_maps):
        return self.scene_residuals(0,compact,scene_maps,features)


class TestContext(unittest.TestCase):
    def test_rollout(self):
        for name, width in [("R1",148), ("R2",277)]:
            base = Tiny("cpu")
            base.fusion.use_radar_pair()
            attach_context(base,name,"cpu")
            ctx = base.scene_residuals
            ctx.radar_encoder.shape = (8,16,16)
            net = rm.ProbabilityR2(base)
            self.assertEqual(base.fusion.input.in_features,width)
            self.assertEqual(base.fusion.radar_adapter is None, name == "R1")
            self.assertEqual(base.fusion.extra_radar_adapter is None, name == "R1")
            parents = torch.tensor([[0,1,1,2],[0,2,2,3]])
            radar = radar_inputs(parents,torch.randn(2,256),parents,name)
            self.assertEqual(radar.direct.shape,(2,0 if name=="R1" else 256))
            p = torch.tensor([[.4],[.9]],requires_grad=True)
            lidar = [torch.randn(1,8,8,16,16)]
            direct,maps = ctx.prepare_radar(radar,(lidar,p),1)
            self.assertIs(maps[0][0],lidar)
            self.assertEqual([x.shape[1] for x in maps[1]], [8,32,128])
            for branch in [ctx.radar,ctx.lidar]:
                self.assertEqual(set(branch.adapters.keys()),{"0","1","2"})
            noisy,faulty = torch.randn(2,128),torch.randn(2,256)
            present = torch.zeros(2,dtype=torch.bool)
            schedule = torch.tensor([[999],[666],[333],[0]])
            times,static,compact = net.prepare_radar_rollout(
                parents,noisy,faulty,direct,present,schedule)
            self.assertEqual(static.shape,(2,width-145))
            opt = torch.optim.AdamW(net.parameters(),lr=.001)
            with patch.object(rm,"new_denoiser",Tiny):
                ema = rm.ema_copy(net,opt,"cpu",.999)
            self.assertEqual(ema.scene_residuals.variant,name)
            for i,t in enumerate(times):
                cached = net.radar_step(parents,noisy,parents[:,0],t,static,compact,maps)
                pred = net(parents,noisy,faulty,direct,present,schedule[i],maps)
                torch.testing.assert_close(cached,pred)
            pred.sum().backward()
            self.assertGreater(p.grad.abs().sum().item(),0)
            for branch in [ctx.radar,ctx.lidar]:
                self.assertGreater(branch.adapters["0"][1].weight.grad.abs().sum().item(),0)
            opt.step()

    def test_reference(self):
        old = dict(architecture="test", widths=[64,128,256], diffusion_channels=128, lr=.0001,
                   lidar_checkpoint_sha256="l", faulty_lidar_checkpoint_sha256="f",
                   radar_checkpoint_sha256="r", training=dict(ablation="Context_R2",
                   scene_context="R2",presence="radar_nonzero",radar_adapter_widths=[64,64],
                   input_channels=277, radius_m=1.6, cutoff=.2256))
        new = context.reference(old)
        self.assertEqual(old["training"]["input_channels"],277)
        self.assertEqual(new["training"]["input_channels"],148)
        self.assertEqual(new["training"]["presence"],"none")
        compare_baseline(new,context.reference(old))
        new["training"]["radius_m"]=.8
        with self.assertRaisesRegex(ValueError,"radius_m"):
            compare_baseline(new,context.reference(old))
        with self.assertRaisesRegex(ValueError,"original R2"):
            context.reference(new)

    def test_private_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            context.stage(d)
            for rel in ("vod_a/train.py","vod_wide/unified.py"):
                code = (d/rel).read_text(encoding="utf-8")
                compile(code,rel,"exec")
                self.assertIn("from vod_pod.context import",code)
            (d/"cache").mkdir()
            (d/"cache/manifest.json").write_text("{}")
            args = context.settings(d)
            self.assertEqual(args.scene_context,"R1")
            self.assertEqual(args.occupied_weight,3.5)
            self.assertEqual(args.batch_size,4)
