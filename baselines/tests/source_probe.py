"""Optional small CPU experiments on pinned upstream modules, without VoD files."""
import random
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch


def radar(path):
    from baselines.radar_diffusion.adapter import Model, objective
    torch.manual_seed(3103)
    m = Model(SimpleNamespace(remove_ground=False), path, {'steps':100},torch.device('cpu'))
    opt = m.optimizer(4e-5)
    x = torch.zeros(1,1,32,32)
    x[0,0,8:15,10:20] = .4
    trace = []
    for _ in range(3):
        torch.manual_seed(123)
        loss = objective(m.sde,m.net,x,x*1.6)
        trace.append(loss.item())
        opt.zero_grad()
        loss.backward()
        opt.step()
    print('IR-SDE reduced crop losses',trace)
    with torch.no_grad():
        m.sde.set_mu(x)
        y = m.sde.reverse_sde(m.sde.noise_state(x))
        assert torch.isfinite(y).all() and trace[-1]<trace[0]


def patchscene():
    # Only the upstream interactive debugger is replaced.
    sys.modules['ipdb'] = SimpleNamespace(set_trace=lambda:None)
    from network.model import OccupancyDiffusion
    torch.manual_seed(123)
    net = OccupancyDiffusion(image_size=128,base_channels=32,attention_resolutions='4, 8',
          with_attention=True,use_sketch_condition=False,use_text_condition=False,
          use_lidar_cond=True,use_position=True,patch_position_dim=64,kernel_size=2.)
    x = -torch.ones(1,1,32,32,16)
    x[0,0,9:20,9:20,8] = 1
    opt = torch.optim.AdamW(net.parameters(),lr=.0004)
    trace = []
    for _ in range(3):
        torch.manual_seed(123)
        random.seed(33)
        y = net.training_loss(x,x,{},None,None,None,None,pos_idx=torch.tensor([.5]),
                              pos_start_indices=torch.tensor([[256,256,0]]))
        trace.append(y.item())
        opt.zero_grad()
        y.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
    print('PatchScene reduced crop losses',trace)
    assert trace[-1]<trace[0]


def flow():
    from a2cflow.data.lidar import LiDAR,ray_angles
    from baselines.a2cflow.adapter import project
    from a2cflow.flow import rafs
    s = project(np.array([[10.,0.,0.,.5],[4.,0.,0.,.25]],'f'))
    assert s['depth'].max()==4 and s['mask'].sum()==1
    lidar = LiDAR(ray_angles(64,1024))
    cond = lidar.encode(s['depth'][None],s['reflectance'][None])
    alpha = rafs.alpha_map(cond,lidar)
    state = rafs.interpolant(torch.tensor([.5]),torch.zeros_like(cond),cond,alpha)
    assert all(torch.isfinite(t).all() for t in state)
    print('A2CFlow nearest return and RAFS passed')


if __name__=='__main__':
    method, folder = sys.argv[1:]
    path = Path(folder).resolve()
    sys.path[:0] = [str(path),str(path/'src')]
    torch.set_num_threads(3)
    {'radar_diffusion':lambda:radar(path),'patchscene':patchscene,'a2cflow':flow}[method]()
