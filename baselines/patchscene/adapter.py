"""Upstream patch sampler and single-frame Ring_Spread_V2 in the VoD frame."""
import random
import runpy
import numpy as np
import torch


def chunked(forward, size):
    """Chunk only independent denoiser evaluations, then fuse all patches together."""
    def call(x,*args,**kwargs):
        if len(x)<=size:
            return forward(x,*args,**kwargs)
        outputs = []
        for i in range(0,len(x),size):
            def part(t):
                if torch.is_tensor(t) and t.ndim and len(t)==len(x):
                    return t[i:i+size]
                return t
            outputs.append(forward(part(x),*map(part,args),**{k:part(v) for k,v in kwargs.items()}))
        return torch.cat(outputs)
    return call


class Model:
    def __init__(self,args,source,cfg,device):
        if getattr(args,'overnight',False):
            from baselines.released import patchscene
            api,self.net = patchscene(source,args.weights/'epoch=99.ckpt')
        else:
            import ipdb
            ipdb.set_trace = lambda *a, **k: None  # upstream interactive breakpoints
            import test_semantickitti as api
        self.api = api
        self.device = device
        self.steps = cfg['steps']
        self.manual = args.patch_batch
        conf = runpy.run_path(str(source/'configs/train_semantickitti_config.py'))['config']
        for key in ('continue_training','save_last'):
            conf.pop(key,None)
        conf.update(dataset_folder='',num_workers=0,attention_resolutions='4, 8')
        if args.released and not getattr(args,'overnight',False):
            self.net = api.DiffusionModel.load_from_checkpoint(str(args.weights/'epoch=99.ckpt'),
                                                               map_location='cpu')
        elif not args.released:
            self.net = api.DiffusionModel(**conf)
        self.net.to(device)
        # The release accepts manual_batching_size but does not use it.
        denoise = self.net.ema_model.denoise_fn
        denoise.forward = chunked(denoise.forward,self.manual)
        d = api.KITTI_Ultimate_Dataset.__new__(api.KITTI_Ultimate_Dataset)
        self.d = d
        d.vol_bnds_scene = np.array(conf['vol_bnds_scene'])
        d.vol_origin = d.vol_bnds_scene[:,0]
        d.voxel_size = conf['voxel_size']
        d.split = 'train'
        d.vol_bnds = np.array(conf['vol_bnds'])
        d.vol_crop_size = d.vol_bnds[:,1]-d.vol_bnds[:,0]
        d.bnds_list = d.generate_crop_bnds(d.vol_bnds_scene,d.vol_crop_size,[5.,5.])

    def optimizer(self,lr):
        return torch.optim.AdamW(self.net.model.parameters(),lr=lr)

    def scan(self,x):
        return self.d.filter_range_round(torch.from_numpy(x[:,:3]),radius=50.)

    def loss(self,batch):
        rows = [self.d.get_occu(dict(pc_part=self.scan(x),pc_full=self.scan(y))) for x,y in batch]
        def stack(i):
            return torch.stack([r[i] for r in rows]).to(self.device)
        partial = stack(0)
        if random.random() < self.net.rand_mask:
            partial = torch.full_like(partial,-1)
        pos = torch.tensor([r[3]/(len(self.d.bnds_list)-1) for r in rows],device=self.device)
        return self.net.model.training_loss(stack(1),partial,{},None,None,None,None,
                                            pos_idx=pos,pos_start_indices=stack(4)).mean()

    def predict(self,x,fid):
        api, bounds, size = self.api,self.d.vol_bnds_scene,self.d.voxel_size
        coords = api.convert_ring_dict(api.PRE_DEFINE)
        rings = api.convert_bev_dict_to_world_bounds_centered(coords,(128,128,48),size)
        cond = api.points2occu_torch(self.scan(x),bounds,size).unsqueeze(0)
        history, result = {}, None
        for ring,patches in rings.items():
            mask = torch.zeros_like(cond)
            for box in patches:
                mask += api.insert_local_occu_to_global(bounds,local_bnds=box,
                        local_occ=torch.ones(1,128,128,48),voxel_size=size)
            mask = mask[...,:1]
            xs, _ = self.net.ema_model.genralized_Ring_Spread_CFG(
                x_cond=cond,vol_bnds_list=patches,vol_bnds_scene=bounds,voxel_size=size,
                vol_bnds_start_indices_list=[torch.tensor(p) for p in coords[ring]],
                pos_idx_list=None,CFG_Data={'which_ring':mask},last_ring_xs=history,
                manual_batching_size=self.manual,steps=self.steps)
            result = xs[-1] if result is None else torch.where(result==0,xs[-1],result)
            history = dict(xs=xs,vol_bnds_list=patches,ring_mask=mask)
        return {'raw':api.occu2points_torch(result[0],bounds,size).cpu().numpy()}
