"""Unofficial Luan et al. Eq. 2 and 13 implementation with the authors' cited IR-SDE solver."""
import sys
import numpy as np
import torch
from baselines.common.data import transform


def bev(points):
    # Native radar axes X forward, Y left. Columns increase to the right.
    x,y,z = points[:, :3].T
    i = np.floor(x * (256/30)).astype(int)
    j = np.floor((15-y) * (256/30)).astype(int)
    ok = (i>=0)&(i<256)&(j>=0)&(j<256)&(z>=-.8)&(z<=1.7)
    a = np.zeros((256,256),'f4')
    ok &= abs(y) <= np.sqrt(3.)*x
    np.maximum.at(a,(i[ok],j[ok]),(z[ok]+.8)/2.5)
    return torch.from_numpy(a[None])


def decode(grid):
    i,j = np.where(grid > .5/255)
    p = np.column_stack(((i+.5)*30/256, 15-(j+.5)*30/256,
                         grid[i,j].clip(0,1)*2.5-.8)).astype('f4')
    return p[abs(p[:,1]) <= np.sqrt(3.)*p[:,0]]


def objective(sde, model, observed, target):
    t, state = sde.generate_random_states(target, observed)
    t = t.to(target.device)
    eps = model(state,observed,t.flatten())
    predicted = sde.reverse_sde_step_mean(state,sde.get_score_from_noise(eps,t),t)
    ideal = sde.reverse_optimum_step(state,target,t)
    residual = (predicted-ideal).abs()
    return (residual * torch.where(target>0,1.,2.)).mean()


class Model:
    def __init__(self,args,source,cfg,device):
        sys.path.insert(0,str(source/'codes/config/deraining/models'))
        sys.path.insert(0,str(source/'codes/utils'))
        from modules.DenoisingUNet_arch import ConditionalUNet
        from sde_utils import IRSDE
        self.net = ConditionalUNet(1,1,64,depth=4).to(device)
        self.sde = IRSDE(50,T=cfg['steps'],schedule='cosine',device=device)
        self.sde.set_model(self.net)
        self.device = device
        self.ground = None
        if args.remove_ground:
            import pypatchworkpp as pw
            self.ground = pw.patchworkpp(pw.Parameters())

    def optimizer(self,lr):
        from lion_pytorch import Lion
        return Lion(self.net.parameters(),lr=lr)

    def loss(self,batch):
        source, target = [], []
        for (radar,mat), clean in batch:
            if self.ground is not None:
                self.ground.estimateGround(clean.copy())
                clean = self.ground.getNonground()
            source.append(bev(radar))
            target.append(bev(transform(clean,np.linalg.inv(mat))))
        return objective(self.sde,self.net,torch.stack(source).to(self.device),
                         torch.stack(target).to(self.device))

    def predict(self,x,fid):
        radar, mat = x
        mu = bev(radar)[None].to(self.device)
        self.sde.set_mu(mu)
        image = self.sde.reverse_sde(self.sde.noise_state(mu))
        return {'raw':transform(decode(image[0,0].cpu().numpy()),mat)}
