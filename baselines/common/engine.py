"""Seeded training, fixed development probes and paired inference."""
import importlib
import math
import os
import random
import sys
import time
import numpy as np
import torch
from tqdm import tqdm
from vod_a.release import fixed, read, sha, write
from .assets import check,manifest,source
from .data import BASE,CFG,save,xyz


def seed(n):
    random.seed(n)
    np.random.seed(n % 2**32)
    torch.manual_seed(n)


def atomic(path, state):
    tmp = path.with_suffix('.partial')
    torch.save(state,tmp)
    tmp.replace(path)


def load(path):
    # Local trusted training state only. Upstream formats use their own loaders.
    import inspect
    options = dict(weights_only=False) if 'weights_only' in inspect.signature(torch.load).parameters else {}
    return torch.load(str(path),map_location='cpu',**options)


def build(a,data):
    if not torch.cuda.is_available():
        raise RuntimeError('Select the model CUDA environment')
    rank = int(os.getenv('LOCAL_RANK','0'))
    torch.cuda.set_device(rank)
    torch.cuda.set_per_process_memory_fraction(a.memory,rank)
    device = torch.device('cuda',rank)
    path = source(data.out,a.model)
    sys.path[:0] = [str(path),str(path/'src')]
    cfg = manifest(a.model)
    a.weights = data.out/'weights'/a.model
    a.folder = data.home/'training'/a.run
    if a.released:
        for name in cfg['weights']:
            if a.model!='a2cflow' or ('student' in name)==a.student:
                check(a.weights/name)
                if getattr(a,'overnight',False):
                    from baselines.overnight import HASHES
                    if read(a.weights/(name+'.json'))['sha256'] != HASHES[name]:
                        raise ValueError('Unexpected release '+name)
    if a.model=='lidiff' and a.action=='infer':
        if a.released:
            a.lidiff_paths = [a.weights/k for k in ('diff_net.ckpt','refine_net.ckpt')]
        else:
            if not a.refiner:
                raise ValueError('Specify --refiner RUN for the corresponding 6x model')
            base = data.home/('smokes' if a.probe_pair else 'training')
            filename = 'probe.ckpt' if a.probe_pair else 'selected.ckpt'
            a.lidiff_paths = [base/run/filename for run in (a.run,a.refiner)]
            radii = set()
            for i,p in enumerate(a.lidiff_paths):
                info = read(p.parent/'identity.json')
                if info['input'] != sha(data.out/'inputs.json') or info['refine'] != bool(i):
                    raise ValueError('Different LiDiff supervision or split')
                radii.add(info['map_radius'])
            if len(radii)!=1:
                raise ValueError('LiDiff and refiner need matching supervision')
    seed(CFG['seed'])
    adapter = importlib.import_module('baselines.'+a.model+'.adapter')
    model = adapter.Model(a,path,cfg,device)
    seed(CFG['seed'])
    return model,cfg


def batches(ids,epoch,batch,rank,world):
    rng = np.random.default_rng(CFG['seed']+epoch)
    order = rng.permutation(len(ids))
    # Every rank sees the same number of batches.
    if world>1:
        order = order[:len(order)//world*world]
    for i in range(0,len(order),batch*world):
        yield [(ids[j],CFG['train_levels'][(int(j)+epoch)%4])
               for j in order[i+rank:i+world*batch:world]]


def get_batch(data,pairs,model):
    if model=='a2cflow':
        return [(x,y,fid,level) for fid,level in pairs for x,y in [data.pair(fid,level)]]
    return [data.pair(fid,level,radar=model=='radar_diffusion') for fid,level in pairs]


def train(a,data):
    world = int(os.getenv('WORLD_SIZE','1'))
    if world>1:
        torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
        torch.distributed.init_process_group('nccl')
        torch.distributed.barrier()
    rank = torch.distributed.get_rank() if world>1 else 0
    m,cfg = build(a,data)
    prefix = 'refine_' if a.refine else ''
    batch = a.batch or cfg[prefix+'batch']
    lr = a.lr or cfg['lr']
    opt = m.optimizer(lr)
    ema = getattr(m,'ema',None)
    flow = a.model=='a2cflow'
    steps = len(list(batches(data.ids['train'],0,batch,rank,world)))
    updates = a.updates or cfg.get('updates')
    epochs = math.ceil(updates/steps) if flow else (a.epochs or cfg[prefix+'epochs'])
    smoke = a.action=='smoke'
    total = a.probe if smoke else (updates if flow else steps*epochs)
    if world>1:
        class Loss(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.net = m.net

            def forward(self,x):
                return m.loss(x)
        forward = torch.nn.parallel.DistributedDataParallel(
            Loss(),device_ids=[torch.cuda.current_device()],find_unused_parameters=True)
    else:
        forward = m.loss
    identity = dict(model=a.model,config=cfg,batch=batch,world=world,lr=lr,epochs=epochs,
                    flow_stage=a.flow_stage,parent_sha=getattr(m,'parent_sha',None),
                    map_radius=a.map_radius,
                    total=total,bf16=a.bf16,refine=a.refine,remove_ground=a.remove_ground,
                    seed=CFG['seed'],input=sha(data.out/'inputs.json'),dev_limit=a.dev_limit,
                    sweeps=data.sweeps,torch=str(torch.__version__),
                    code={str(p.relative_to(BASE)):sha(p) for p in BASE.rglob('*.py')})
    out = a.folder if not smoke else data.home/'smokes'/a.run
    out.mkdir(parents=True,exist_ok=True)
    if not rank:
        fixed(out/'identity.json',identity)
        print('Model',a.model,'parameters',sum(p.numel() for p in m.net.parameters()),
              'batch/GPU',batch,'updates',total,'development only for selection')
    if world>1:
        torch.distributed.barrier()
    latest = out/'latest.pth'
    start,step,best,history = 0,0,float('inf'),[]
    if latest.exists() and not smoke:
        last = load(latest)
        if last['identity'] != identity:
            raise ValueError('Resume settings changed')
        m.net.load_state_dict(last['net'])
        opt.load_state_dict(last['optimizer'])
        if ema is not None:
            ema.load_state_dict(last['ema'])
        start,step,best,history = (last[k] for k in ('epoch','step','best','history'))
        del last
    for epoch in range(start,1 if smoke else epochs):
        m.net.train()
        order = list(batches(data.ids['train'],epoch,batch,rank,world))
        if smoke:
            order = order[:1]*a.probe
        losses = []
        torch.cuda.reset_peak_memory_stats()
        start_time = time.monotonic()
        for i,pairs in enumerate(tqdm(order[:total-step],desc=f'{a.run} epoch {epoch+1}',disable=rank!=0)):
            seed(CFG['seed']+rank+world*(0 if smoke else step))
            x = get_batch(data,pairs,a.model)
            rate = lr
            if flow and not smoke:
                warm = min(10000,updates)
                rate *= step/warm if step<warm else .5*(1+math.cos(math.pi*(step-warm)/max(1,updates-warm)))
            if a.model=='lidiff' and not a.refine:
                rate *= .5**(epoch//5)
            for g in opt.param_groups:
                g['lr'] = rate
            opt.zero_grad(set_to_none=True)
            from contextlib import nullcontext
            with (torch.cuda.amp.autocast(dtype=torch.bfloat16) if a.bf16 else nullcontext()):
                loss = forward(x)
            if not torch.isfinite(loss):
                raise FloatingPointError(str(pairs))
            loss.backward()
            cap = 1. if a.model in ('patchscene','a2cflow') else float('inf')
            norm = torch.nn.utils.clip_grad_norm_(m.net.parameters(),cap,error_if_nonfinite=True)
            if smoke and not norm.item()>0:
                raise RuntimeError('Zero gradient')
            opt.step()
            if ema is not None:
                ema.update()
            if a.model=='patchscene':
                m.net.update_EMA()
            if world>1:
                torch.distributed.all_reduce(loss.detach())
            losses.append(loss.item()/world)
            step += 1
        elapsed = time.monotonic()-start_time
        if not rank:
            row = dict(epoch=epoch+1,step=step,train=float(np.mean(losses)),seconds=elapsed,
                       estimate_train_hours=elapsed/len(losses)*(updates if flow else steps*epochs)/3600,
                       peak_mib=torch.cuda.max_memory_allocated()/2**20)
            m.net.eval()
            if smoke:
                row.update(losses=losses,decreased=losses[-1]<losses[0])
                if a.model!='lidiff':
                    with torch.no_grad():
                        p = m.predict(x[0][0],pairs[0][0])['raw']
                    from baselines.evaluation.metrics import metrics
                    row['points'] = len(xyz(p))
                    row['training_probe_uncropped'] = metrics(xyz(p),x[0][1][:,:3])
                    row['peak_with_inference_mib'] = torch.cuda.max_memory_allocated()/2**20
                    write(out/'example.json',dict(fid=pairs[0][0],level=pairs[0][1]))
                    save(out/'example.npy',p)
                else:
                    # LiDiff pairs two trained networks in the separate inference command.
                    atomic(out/'probe.ckpt',dict(state_dict=m.net.state_dict(),hyper_parameters=m.conf))
                write(out/'smoke.json',row)
                print(row)
                if not row['decreased']:
                    raise RuntimeError('Probe loss did not decrease. Inspect smoke.json before training.')
            else:
                dev = []
                frames = data.ids['dev'][:a.dev_limit or None]
                with torch.no_grad():
                    for i in range(0,len(frames),batch):
                        seed(CFG['seed']+i)
                        pairs = [(fid,CFG['train_levels'][(i+j)%4]) for j,fid in enumerate(frames[i:i+batch])]
                        dev.append((m.loss(get_batch(data,pairs,a.model)).item(),len(pairs)))
                score = sum(v*n for v,n in dev)/len(frames)
                if not math.isfinite(score):
                    raise FloatingPointError('Nonfinite development loss')
                row['dev_loss'] = score
                history.append(row)
                if score<best:
                    best = score
                    state = (ema.ema_model if ema is not None else m.net).state_dict()
                    atomic(out/'selected.ckpt',dict(state_dict=state,hyper_parameters=getattr(m,'conf',{}),
                                                    epoch=epoch+1,identity=identity))
                atomic(latest,dict(identity=identity,net=m.net.state_dict(),optimizer=opt.state_dict(),
                                   ema=ema.state_dict() if ema is not None else None,epoch=epoch+1,
                                   step=step,best=best,history=history))
                write(out/'metrics.json',history)
                print(row, 'best development loss',best)
        if world>1:
            torch.distributed.barrier()
    if world>1:
        torch.distributed.destroy_process_group()


def infer(a,data,*,order=None,stop=None):
    model,cfg = build(a,data)
    if a.model=='lidiff':
        paths = a.lidiff_paths
    elif a.released:
        paths = [a.weights/k for k in cfg['weights']
                 if a.model!='a2cflow' or ('student' in k)==a.student]
    else:
        paths = [a.folder/'selected.ckpt']
        ckpt = load(paths[0])
        if ckpt['identity']['input'] != sha(data.out/'inputs.json') or ckpt['identity']['model']!=a.model:
            raise ValueError('Checkpoint data or method mismatch')
        if ckpt['identity']['flow_stage'] != a.flow_stage:
            raise ValueError('Select the training --flow-stage of this checkpoint')
        model.net.load_state_dict(ckpt['state_dict'],strict=True)
        del ckpt
    model.net.eval()
    radar = a.model=='radar_diffusion'
    ids = data.ids[a.split][:a.limit or None]
    if order is not None:
        if sorted(order) != sorted(ids):
            raise ValueError('Expected a permutation of the entire split')
        ids = order
    name = a.name or a.run
    dest = data.home/'predictions'
    signature = dict(model=a.model,weights=[sha(p) for p in paths],released=a.released,
                     input=sha(data.out/'inputs.json'),sweeps=data.sweeps,commit=cfg['commit'],
                     seed=CFG['seed'],patch_batch=a.patch_batch,adapter=sha(BASE/a.model/'adapter.py'))
    tags = ['raw','refined'] if a.model=='lidiff' else ['raw']
    if getattr(a,'overnight',False):
        signature.update(runtime=sha(BASE/'released.py'),torch=str(torch.__version__))
    def folder(tag):
        return dest/(name if tag=='raw' else name+'_refined')
    for tag in tags:
        fixed(folder(tag)/'identity.json',dict(signature,variant=tag))
    with torch.no_grad():
        for fid in tqdm(ids,desc=name):
            for level in (['radar'] if radar else a.levels):
                files = [folder(tag)/a.split/lev/(fid+'.json') for tag in tags
                         for lev in (a.levels if radar else [level])]
                if all(f.is_file() and f.with_suffix('.npy').is_file() for f in files):
                    continue
                seed(CFG['seed']+int(fid))
                x = data.radar(fid) if radar else data.observed(fid,level)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                result = model.predict(x,fid)
                torch.cuda.synchronize()
                latency = (time.perf_counter()-start)*1000
                for tag in tags:
                    points = xyz(result[tag])
                    for lev in (a.levels if radar else [level]):
                        p = folder(tag)/a.split/lev/(fid+'.npy')
                        save(p,points)
                        write(p.with_suffix('.json'),dict(latency_ms=latency,points=len(points),
                              peak_mib=torch.cuda.max_memory_allocated()/2**20))
                if stop and stop():
                    return
