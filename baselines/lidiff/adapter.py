"""LiDiff and 6x refinement, with clean single-frame VoD supervision."""
import numpy as np
import torch


def partial(x):
    d = np.linalg.norm(x[:,:3],axis=1)
    return x[(d>3.5)&(d<50),:3].copy()


def repeat_to(x,n):
    if not len(x):
        raise ValueError('LiDiff requires at least one valid seed in 3.5–50 m')
    return np.tile(x,(max(1,(n+len(x)-1)//len(x)),1))


class Model:
    def __init__(self,args,source,cfg,device):
        self.refine = args.refine
        self.device = device
        self.steps = cfg['steps']
        self.source = source
        if args.action=='infer':
            if getattr(args,'overnight',False):
                from baselines.released import lidiff
                DiffCompletion = lidiff(source)
            else:
                from lidiff.tools.diff_completion_pipeline import DiffCompletion
            diff, ref = args.lidiff_paths
            self.net = DiffCompletion(str(diff),str(ref),self.steps,6.)
            # The upstream loader uses strict=False for the two disjoint state dicts.
            # Verify coverage of every trainable tensor after both loads.
            for path, prefixes in ((diff,('model.','partial_enc.')),(ref,('model_refine.',))):
                from baselines.common.engine import load
                state = load(path)['state_dict']
                for k,v in self.net.named_parameters():
                    if k.startswith(prefixes) and (k not in state or state[k].shape != v.shape):
                        raise ValueError('Missing LiDiff parameter '+k)
            return
        # Training reads YAML configs. Preflight runs before the isolated
        # inference worker with its own PyYAML dependency is launched.
        import yaml
        from lidiff.utils.collations import SparseSegmentCollation
        self.collate = SparseSegmentCollation('refine' if self.refine else 'diffusion')
        if self.refine:
            from lidiff.models.models_refine import RefineDiffusion as Net
        else:
            from lidiff.models.models import DiffusionPoints as Net
        name = 'config_refine.yaml' if self.refine else 'config.yaml'
        self.conf = yaml.safe_load((source/'lidiff/config'/name).read_text())
        self.net = Net(self.conf).to(device)
        self.net.log = lambda *a, **k: None  # outer runner records the returned loss

    def optimizer(self,lr):
        return torch.optim.Adam(self.net.parameters(),lr=lr,betas=(.9,.999))

    def sample(self,x,y):
        from lidiff.utils.collations import point_set_to_sparse, point_set_to_sparse_refine
        from lidiff.datasets.dataloader.SemanticKITTITemporal import TemporalKITTISet
        from lidiff.utils.pcd_transforms import jitter_point_cloud
        n = self.conf['data']['num_points']
        target = y[(np.linalg.norm(y[:,:3],axis=1)<50)&(y[:,2]>-4),:3].copy()
        if self.refine:
            _,ind = np.unique(np.floor(target/.1),axis=0,return_index=True)
            target = target[ind]
            noise = jitter_point_cloud(target[None],sigma=.2,clip=.3)[0]
            return point_set_to_sparse_refine(target,noise,2*n,n,.05,'vod')
        src = partial(x)
        if self.net.training:
            pair = TemporalKITTISet.transforms(None,np.concatenate((target,src)))
            target,src = pair[:len(target)],pair[len(target):]
        return point_set_to_sparse(target,repeat_to(src,n//10),n,n//10,.05,'vod')

    def loss(self,batch):
        values = self.collate([self.sample(*pair) for pair in batch])
        return self.net.training_step({k:v.to(self.device) for k,v in values.items()
                                       if torch.is_tensor(v)},0)

    def predict(self,x,fid):
        p = partial(x)
        if not len(p):
            return {'raw':p,'refined':p}
        # Open3D FPS can reject a request larger than the input on dense fog.
        p = repeat_to(p,int(self.net.hparams['data']['num_points']/10))
        # The previous scan leaves the scheduler on CUDA. Diffusers 0.18 uses
        # NumPy when constructing the time grid. Rebuild on CPU, also clearing
        # all multistep history. Upstream completion_loop moves it to CUDA.
        old = self.net.dpm_scheduler
        fresh = type(old).from_config(old.config)
        fresh.set_timesteps(self.steps)
        self.net.dpm_scheduler = fresh
        refined, standard = self.net.complete_scan(p)
        return {'raw':standard,'refined':refined}
