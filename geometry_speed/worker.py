"""One private benchmark or inference process. No held-out scans in calibration."""
from pathlib import Path
import tempfile
import sys
import time
import numpy as np
import torch
from tqdm import tqdm
from vod_a.release import fixed,read,sha,write
from baselines import overnight as run
from baselines.common.data import BASE,CFG,Data,save,xyz
from baselines.common.engine import build,seed
from baselines.run import parse
from .kernels import configuration


def dev_pairs(data):
    ids = data.ids['dev']
    return [(ids[0],'L4'),(ids[len(ids)//2],'L2'),(ids[-1],'L0')]


def timed(model,scan,fid,matcher):
    if matcher is not None:
        matcher.reset()
    seed(CFG['seed']+int(fid))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with torch.no_grad():
        result = model.predict(scan,fid)
    torch.cuda.synchronize()
    ms = 1000*(time.perf_counter()-start)
    return {tag:xyz(p) for tag,p in result.items()},dict(latency_ms=ms,
        peak_mib=torch.cuda.max_memory_allocated()/2**20)


def probe(data,model,job,option,folder):
    from baselines.evaluation.regions import crop
    from baselines.evaluation.metrics import metrics
    pairs = dev_pairs(data)
    # First pass warms the allocator, CUDA kernels and optional KeOps JIT.
    # Also compare every lookup to the original SciPy rule on this trajectory.
    fid,level = pairs[0]
    with configuration(model,job,option,audit=True) as matcher:
        timed(model,data.observed(fid,level),fid,matcher)
        audit = {}
        if matcher is not None:
            audit = dict(calls=matcher.calls,hits=matcher.hits,gpu=matcher.gpu_calls,
                         verified=matcher.verified)
            if matcher.verified!=800 or (option=='keops' and not matcher.gpu_calls):
                raise ValueError(f'Incomplete LiDiff audit {audit}')
    rows = []
    with configuration(model,job,option) as matcher:
        for fid,level in pairs:
            cloud,info = timed(model,data.observed(fid,level),fid,matcher)
            l,r = data.calib(fid)
            inv = np.linalg.solve(r,l)
            clean = crop(data.observed(fid,'L0'),inv)
            quality = {}
            for tag,raw in cloud.items():
                m = metrics(crop(raw,inv),clean)
                if m['chamfer_m'] is None or m['f_0.2'] is None:
                    raise ValueError('Empty development output')
                quality[tag] = dict(cd=m['chamfer_m'],f=m['f_0.2'],points=len(raw))
            rows.append(dict(fid=fid,level=level,quality=quality,**info))
            print(job,option,rows[-1])
    write(folder/(job+'_'+option+'.json'),dict(rows=rows,audit=audit,option=option,
          gpu=torch.cuda.get_device_name(),torch=str(torch.__version__)))


def identity(data,job,args,cfg,option,folder):
    weights = args.lidiff_paths if job=='lidiff' else [args.weights/'epoch=99.ckpt']
    common = dict(model=args.model,weights=[sha(p) for p in weights],released=True,
        input=sha(data.out/'inputs.json'),sweeps=data.sweeps,commit=cfg['commit'],
        seed=CFG['seed'],patch_batch=1 if job=='lidiff' else int(option),
        adapter=sha(BASE/args.model/'adapter.py'),runtime=sha(BASE/'released.py'),
        torch=str(torch.__version__))
    if job!='lidiff':
        common.update(steps=10,profile='optimized_v1')
    dirs = {}
    for tag in run.tags(job):
        variant = 'raw' if tag==job else 'refined'
        path = data.home/'predictions'/run.prediction_name(tag)
        fixed(path/'identity.json',dict(common,variant=variant))
        dirs[variant] = path/'final'
    fixed(folder/(job+'.'+option+'.runtime.json'),dict(common,option=option,steps=50 if job=='lidiff' else 10))
    return dirs


def preserve_partial(paths,folder):
    # Called only under the exclusive lock when the full pair is not committed.
    # Keep any unmatched pieces together and regenerate both outputs from one draw.
    pieces = [(tag,p) for tag,path in paths.items() for p in (path,path.with_suffix('.json'))
              if p.is_file()]
    if pieces:
        folder.mkdir(parents=True,exist_ok=True)
        dest = Path(tempfile.mkdtemp(dir=folder,prefix='interrupted_'))
        for tag,p in pieces:
            p.rename(dest/(tag+'_'+p.parent.name+'_'+p.name))


def predict(data,model,job,option,dirs):
    with configuration(model,job,option) as matcher:
        for fid in tqdm(run.order(data),desc=job):
            for level in run.LEVELS:
                if run.ready(data,job,(fid,level)):
                    continue
                run.space(data.out)
                paths = {k:d/level/(fid+'.npy') for k,d in dirs.items()}
                preserve_partial(paths,data.home/'reports/optimized_v1/interrupted')
                result,stats = timed(model,data.observed(fid,level),fid,matcher)
                if result.keys()!=paths.keys():
                    raise RuntimeError('Missing output variant')
                for tag,p in paths.items():
                    save(p,result[tag])
                for tag,p in paths.items():
                    write(p.with_suffix('.json'),dict(stats,points=len(result[tag]),
                          implementation=option,steps=model.steps))


def main(action,job,option):
    data = Data()
    folder = data.home/'reports/optimized_v1'
    kind = {'lidiff':'lidiff','patchscene10':'patchscene'}[job]
    args = parse(['infer','--run',job,'--model',kind,'--released','--patch-batch','1',
                  '--split','final' if action=='infer' else 'dev'])
    args.overnight = True
    model,cfg = build(args,data)
    model.net.eval()
    if action=='probe':
        probe(data,model,job,option,folder/'bench')
    elif action=='infer':
        selected = read(folder/(job+'.selection.json'))['selected']
        if job=='lidiff' and (folder/'lidiff.fallback.json').exists():
            selected = 'original'
        if selected!=option:
            raise ValueError('Benchmark selection changed')
        dirs = identity(data,job,args,cfg,option,folder)
        predict(data,model,job,option,dirs)
    else:
        raise ValueError(action)


if __name__=='__main__':
    main(*sys.argv[1:])
