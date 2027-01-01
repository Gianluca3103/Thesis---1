"""Inference-only bindings for the pinned upstream releases, in isolated workers."""
import ast
import inspect
import sys
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn


def na2d(query,key,value,kernel_size,dilation,scale):
    """Undilated shifted windows. Upstream handles the circular azimuth padding."""
    b,h,w,n,d = query.shape
    kh,kw = kernel_size
    if tuple(dilation)!=(1,1) or not (kh%2 and kw%2 and kh<=h and kw<=w):
        raise ValueError('Unsupported neighborhood')
    q,k,v = (t.reshape(b,h*w,n,d) for t in (query,key,value))
    idx = torch.arange(h*w,device=q.device)
    start = (idx//w-kh//2).clamp(0,h-kh)*w + (idx%w-kw//2).clamp(0,w-kw)
    offsets = (torch.arange(kh,device=q.device)[:,None]*w+torch.arange(kw,device=q.device)).flatten()
    result = torch.empty_like(q)
    for i in range(0,h*w,2048):
        s = slice(i,i+2048)
        j = start[s,None]+offsets
        scores = torch.einsum('bind,biknd->bink',q[:,s],k[:,j])*scale
        result[:,s] = torch.einsum('bink,biknd->bind',scores.softmax(-1),v[:,j])
    return result.reshape_as(query)


def attention():
    # Keep the existing CUDA/Torch installation, including on machines without a
    # matching extension wheel. Always use the same backend across restarts.
    sys.modules['natten'] = SimpleNamespace(functional=SimpleNamespace(na2d=na2d))
    print('A2CFlow neighborhood attention backend: PyTorch')


def definitions(path,namespace,keep):
    """Load selected definitions from a commit-checked source without its CLI/trainer."""
    tree = ast.parse(path.read_text(encoding='utf-8'),filename=str(path))
    tree.body = [node for node in tree.body if keep(node)]
    exec(compile(tree,str(path),'exec'),namespace)
    return SimpleNamespace(**namespace)


def patchscene(source,path):
    from baselines.common.engine import load
    sys.modules['ipdb'] = SimpleNamespace(set_trace=lambda *a,**kw: None)
    from network.model import OccupancyDiffusion
    from network.dataloader_ultimate import KITTI_Ultimate_Dataset
    from tools.helpers import points2occu_torch,occu2points_torch,insert_local_occu_to_global
    api = definitions(source/'test_semantickitti.py',
        dict(np=np,torch=torch,KITTI_Ultimate_Dataset=KITTI_Ultimate_Dataset,
             points2occu_torch=points2occu_torch,occu2points_torch=occu2points_torch,
             insert_local_occu_to_global=insert_local_occu_to_global),
        lambda node: (isinstance(node,ast.Assign) and getattr(node.targets[0],'id',None)=='PRE_DEFINE')
        or (isinstance(node,ast.FunctionDef) and node.name in {
            'excel_coord_to_bev_xy','convert_ring_dict','patch_voxel_to_world_bounds_centered',
            'convert_bev_dict_to_world_bounds_centered'}))
    checkpoint = load(path)
    config = checkpoint['hyper_parameters']
    # Match model_trainer.DiffusionModel, without restoring optimizers or data loaders.
    kwargs = {k:config[k] for k in inspect.signature(OccupancyDiffusion).parameters
              if k!='eps' and k in config}
    net = nn.Module()
    net.ema_model = OccupancyDiffusion(**kwargs)
    prefix = 'ema_model.'
    net.ema_model.load_state_dict({k[len(prefix):]:v for k,v in checkpoint['state_dict'].items()
                                   if k.startswith(prefix)},strict=True)
    return api,net


class InferenceModule(nn.Module):
    def save_hyperparameters(self,values):
        self.hparams = dict(values)

    @property
    def device(self):
        return next(self.parameters()).device


def match(self,x_full,x_part):
    # Batch size one, so the first coordinate in each tensor is always zero.
    from scipy.spatial import cKDTree
    full = x_full.C.detach().cpu().numpy()
    part = x_part.C.detach().cpu().numpy()
    if np.any(full[:,0]) or np.any(part[:,0]):
        raise ValueError('LiDiff inference requires batch size one')
    ids = cKDTree(part[:,1:]).query(full[:,1:],workers=4)[1]
    return x_part.F[torch.as_tensor(ids,device=x_part.F.device)]


def lidiff(source):
    import os
    import yaml
    import tqdm
    import MinkowskiEngine as ME
    import open3d as o3d
    from diffusers import DPMSolverMultistepScheduler
    from baselines.common.engine import load
    network = source/'lidiff/models/minkunet.py'
    minknet = definitions(network,{'__name__':'minknet'},
        lambda node: not (isinstance(node,ast.ImportFrom) and node.module=='pykeops.torch'))
    minknet.MinkUNetDiff.match_part_to_full = match
    print('LiDiff nearest-neighbor backend: scipy cKDTree')
    # Only the two verified local release files enter this loader.
    class TorchAPI:
        def __getattr__(self,name):
            return getattr(torch,name)
    api = TorchAPI()
    api.load = load
    pipeline = definitions(source/'lidiff/tools/diff_completion_pipeline.py',
        dict(__name__='pipeline',torch=api,np=np,ME=ME,minknet=minknet,o3d=o3d,
             LightningModule=InferenceModule,DPMSolverMultistepScheduler=DPMSolverMultistepScheduler,
             os=os,tqdm=tqdm,yaml=yaml),
        lambda node: isinstance(node,ast.ClassDef) and node.name=='DiffCompletion')
    return pipeline.DiffCompletion
