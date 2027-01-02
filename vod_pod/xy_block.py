"""Extra R1 U-Net level. SpConv indexes axes as Z,Y,X."""
import torch
from torch import nn
from torch.nn import functional as F
import spconv.pytorch as spconv


class HorizontalLevel(nn.Module):
    def __init__(self):
        super().__init__()
        stride = (1,2,2)
        self.down = spconv.SparseConv3d(256,512,stride,stride=stride,indice_key="xy_down")
        self.block = spconv.SubMConv3d(512,512,3,padding=1,indice_key="xy_coarse")
        self.norm = nn.LayerNorm(512)
        self.up = spconv.SparseInverseConv3d(512,256,stride,indice_key="xy_down")
        self.merge = nn.LayerNorm(256)
        self.refine = spconv.SubMConv3d(256,256,3,padding=1,indice_key="xy_refine")
        self.final = nn.LayerNorm(256)

    def forward(self, skip):
        low = self.down(skip)
        if tuple(low.spatial_shape)!=(5,32,32):
            raise ValueError(f"Unexpected bottleneck grid {low.spatial_shape}")
        y = self.block(low)
        y = y.replace_feature(F.silu(self.norm(y.features+low.features)))
        raised = self.up(y)
        if not raised.indices.is_set_to(skip.indices) and not torch.equal(raised.indices,skip.indices):
            raise RuntimeError("Inverse sparse convolution changed skip coordinates")
        merged = skip.replace_feature(F.silu(self.merge(raised.features+skip.features)))
        out = self.refine(merged)
        return out.replace_feature(F.silu(self.final(out.features+merged.features)))


def smoke():
    from HDD_Model.train import new_denoiser, attach_context
    from aura_fog.radius_model import ProbabilityR2
    from vod_wide.run import grid_check
    grid_check()
    device = torch.device("cuda")
    base = new_denoiser(device)
    base.fusion.use_radar_pair()
    attach_context(base,"R1",device)
    net = ProbabilityR2(base)
    assert net.net.fusion.input.in_features==148
    block = base.xy_level
    ij = torch.tensor([[b,z,y,x] for b in range(2) for z in range(5)
                       for y,x in [(0,0),(0,1),(32,30),(63,63)]],device=device,dtype=torch.int32)
    feats = torch.randn(len(ij),256,device=device,requires_grad=True)
    sparse = spconv.SparseConvTensor(feats,ij,[5,64,64],batch_size=2)
    def check(module,args,low):
        assert tuple(low.spatial_shape)==(5,32,32)
        assert sorted(low.indices[:,1].unique().tolist())==list(range(5))
        assert len(low.indices)==30
    hook = block.down.register_forward_hook(check)
    out = block(sparse)
    hook.remove()
    assert torch.equal(out.indices,ij) and out.features.shape==feats.shape
    out.features.square().mean().backward()
    for param in (feats,block.down.weight,block.block.weight,block.up.weight,block.refine.weight):
        assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.abs().sum()>0
    print("R1 XY verified | 148 inputs | ZYX 5x64x64 -> 5x32x32 -> 5x64x64 | gradients OK")


if __name__=="__main__":
    smoke()
