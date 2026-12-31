"""Use the published Velodyne projection, RAFS, velocity objective and integrators."""
from pathlib import Path
import tempfile
import numpy as np
import torch


def project(scan):
    from a2cflow.data.projection import project_scan
    # The upstream function accepts paths only. TMPDIR is /dev/shm.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'frame.bin'
        np.asarray(scan,dtype='<f4').tofile(path)
        return project_scan(path)


class Model:
    def __init__(self,args,source,cfg,device):
        from a2cflow.checkpoints import build_model,load_model
        from a2cflow.data import LiDAR
        self.mode = args.flow_stage
        self.kind = 'student' if args.student or self.mode=='distill' else self.mode
        self.parent = None
        self.accelerator = None
        self.device = device
        if args.released:
            kind,self.net = load_model(args.weights/('a2cflow-'+self.kind+'.pt'),device)
            if kind != self.kind:
                raise ValueError('Wrong A2CFlow checkpoint')
        else:
            if args.student:
                raise ValueError('Use --released for the official distilled student')
            self.net = build_model().to(device)
            if self.mode!='teacher' and args.action!='infer':
                from accelerate import Accelerator
                from vod_a.release import sha
                path = args.folder.parent/args.parent/'selected.ckpt'
                self.parent_sha = sha(path)
                self.cache = args.folder.parent.parent/'pairs'/self.parent_sha
                self.cache.mkdir(parents=True,exist_ok=True)
                payload = torch.load(path,map_location='cpu',weights_only=True)
                ident = payload['identity']
                self.initial = 'teacher' if self.mode=='reflow' else 'reflow'
                if (ident['model']!='a2cflow' or ident['flow_stage']!=self.initial or
                        ident['input']!=sha(args.folder.parents[2]/'inputs.json')):
                    raise ValueError('Incorrect parent model, stage or VoD split')
                self.net.load_state_dict(payload['state_dict'])
                self.parent = build_model().to(device)
                self.parent.load_state_dict(payload['state_dict'])
                self.parent.eval().requires_grad_(False)
                self.accelerator = Accelerator()
        self.lidar = LiDAR(self.net.coords)
        self.ema = None

    def optimizer(self,lr):
        from ema_pytorch import EMA
        self.ema = EMA(self.net,beta=.995,update_every=10,update_after_step=10000)
        return torch.optim.AdamW(self.net.parameters(),lr=lr,betas=(.9,.99),weight_decay=0)

    def endpoint(self,fid,level,source):
        from a2cflow.flow.sampling import restore
        path = self.cache/(fid+'_'+level+'.pt')
        if not path.exists():
            depth,reflectance,_ = restore(self.initial,self.parent,
                source['depth'][None].to(self.device),source['reflectance'][None].to(self.device),[int(fid)])
            tmp = path.with_suffix('.part')
            torch.save((depth[0].cpu(),reflectance[0].cpu()),tmp)
            tmp.replace(path)
        return torch.load(path,map_location='cpu',weights_only=True)

    def loss(self,batch):
        from a2cflow.training.couplings import make_flow_batch,velocity_loss
        data = {}
        for i,k in enumerate(('source','target') if self.parent is None else ('source',)):
            rows = [project(pair[i]) for pair in batch]
            for field in ('depth','reflectance'):
                data[k+'_'+field] = torch.stack([x[field] for x in rows]).to(self.device)
        if self.parent is not None:
            targets = [self.endpoint(fid,level,src) for (_,_,fid,level),src in zip(batch,rows)]
            data['depth'],data['reflectance'] = [torch.stack(t).to(self.device) for t in zip(*targets)]
            data['x_0_seed'] = torch.tensor([int(item[2]) for item in batch])
        flow = make_flow_batch(self.mode,data,self.lidar,self.accelerator)
        y = self.net(t=flow.time,x=torch.cat((flow.state,flow.condition),dim=1))
        return velocity_loss(self.mode,y,flow.velocity)

    def predict(self,x,fid):
        from a2cflow.flow.sampling import restore
        scan = project(x)
        depth,_,points = restore(self.kind,self.net,scan['depth'][None].to(self.device),
                                 scan['reflectance'][None].to(self.device),[int(fid)])
        return {'raw':points[0].permute(1,2,0)[depth[0,0]>0].cpu().numpy()}
