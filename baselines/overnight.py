"""One GPU, separate release workers, resumable frame-level geometry on the official split."""
import csv
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from threading import Event
import traceback
from types import SimpleNamespace
import numpy as np
from vod_a.release import read,write,fixed,sha
from .common.assets import source,weights
from .common.data import Data,BASE,CFG
from .evaluation.report import fit,frame_rows

HASHES = {
    'epoch=99.ckpt':'f50bf65f419c32bb40afa14e30440e1c4ea839dd92c678f8b4487e0d2b36140a',
    'a2cflow-teacher.pt':'cd653e5da3976b7188b37cbc1b3bd74194958e12d16531f91db4131bfcf9928a',
    'a2cflow-student.pt':'f7da245000367c5e6ce5d4e6433b89d0abc20bd3e5b717eb023d002ec2a219e0',
    'diff_net.ckpt':'2a6abaaeea8468f1e1c587a601a2074ad6f534a1d531c04ccba89ac6e9ffae8c',
    'refine_net.ckpt':'b35084540363c9db2b81edf4e6bfc13405e2ea4b530e0063301c7ae1e725376e',
}
JOBS = dict(a2c_student='a2cflow',a2c_teacher='a2cflow',lidiff='lidiff',patchscene='patchscene')
LEVELS = ['L4','L3','L2','L1','L0']
CONTROL = 'controls'
RUN = 'released_v1'
DEPS = {
    'a2cflow':['--no-deps','einops==0.8.1','torchdiffeq==0.2.4'],
    'patchscene':['--no-deps','einops==0.8.1'],
    'lidiff':['numpy==1.26.4','scipy==1.13.1','open3d-cpu==0.19.0','diffusers==0.18.0',
              'huggingface-hub==0.25.2','PyYAML==6.0.2','tqdm==4.67.1','safetensors==0.5.3',
              'setuptools==75.1.0'],
}


def space(out):
    if shutil.disk_usage(out).free < 20*2**30:
        raise OSError('SSD1 below 20 GiB reserve. Free space before resuming.')


def setup(out,model):
    source(out,model,True)
    weights(out,model)
    dest = out/'runtime'/RUN/model
    if not (dest/'ready.json').is_file():
        dest.mkdir(parents=True,exist_ok=True)
        cmd = [sys.executable,'-m','pip','install','--only-binary=:all:','--disable-pip-version-check',
               '--target',str(dest),'--upgrade','--timeout','60','--retries','3',*DEPS[model]]
        subprocess.run(cmd,check=True,timeout=1200)
        write(dest/'ready.json',DEPS[model])
    fixed(dest/'ready.json',DEPS[model])
    return dest


def order(data):
    ids = list(data.ids['final'])
    np.random.default_rng(CFG['seed']).shuffle(ids)
    return ids


def tags(job):
    return [job,job+'_refined'] if job=='lidiff' else [job]


def prediction_name(tag):
    # The original LiDiff probe created identities before failing at step zero.
    return RUN+('_v2_' if tag in ('lidiff','lidiff_refined') else '_')+tag


def predict(job):
    from .run import parse
    from .common.engine import infer
    data = Data()
    model = JOBS[job]
    if model=='a2cflow':
        from .released import attention
        attention()
    args = parse(['infer','--run',job,'--model',model,'--released','--patch-batch','1',
                  '--split','final','--levels',*LEVELS]+(['--student'] if job=='a2c_student' else []))
    args.overnight = True
    args.name = prediction_name(job)
    dev = data.home/'predictions'/args.name/'dev'/'L4'/(data.ids['dev'][0]+'.json')
    if not dev.exists():
        print('Checking one development scan before held-out inference',job)
        probe = SimpleNamespace(**vars(args))
        probe.split,probe.limit,probe.levels = 'dev',1,['L4']
        infer(probe,data)
    def stop():
        space(data.out)
        return False
    infer(args,data,order=order(data),stop=stop)


def ready(data,job,pair):
    fid,level = pair
    for tag in tags(job):
        path = data.home/'predictions'/prediction_name(tag)/'final'/level/(fid+'.json')
        if not path.is_file() or not path.with_suffix('.npy').is_file():
            return False
    return True


def gpu(data,pairs,folder,scored=None,cancel=None):
    """One process per release. Its entire split and scoring finish before advancing."""
    errors,paths = {},{}
    for job,model in JOBS.items():
        if cancel is not None and cancel.is_set():
            break
        pos = next((i for i,pair in enumerate(pairs) if not ready(data,job,pair)),len(pairs))
        log = folder/(job+'.log')
        try:
            if pos<len(pairs):
                space(data.out)
                if model not in paths:
                    print('Preparing isolated dependencies',model)
                    paths[model] = setup(data.out,model)
                env = dict(os.environ,PYTHONUTF8='1',PYTHONPATH=str(paths[model])+os.pathsep+os.environ['PYTHONPATH'])
                print(time.ctime(),job,pos,'/',len(pairs),'next',pairs[pos],'log',log)
                write(folder/'queue.json',dict(active=job,order=list(JOBS),starting_at=pos))
                with log.open('a',encoding='utf-8') as f:
                    print(time.ctime(),'serial worker, starting at',pos,file=f,flush=True)
                    subprocess.run([sys.executable,'-X','utf8','-u','-m','baselines.overnight',job],
                                   env=env,stdout=f,stderr=subprocess.STDOUT,check=True,pass_fds=(8,9))
                missing = next((p for p in pairs if not ready(data,job,p)),None)
                if missing:
                    raise RuntimeError(f'Missing prediction {missing}')
            print(job,'inference complete. Checking scores.')
            if scored is not None:
                scored[job].wait()
        except Exception as exc:
            errors[job] = repr(exc)
            traceback.print_exc()
            if log.exists():
                with log.open('rb') as f:
                    f.seek(max(0,log.stat().st_size-1800))
                    print(f.read().decode(errors='replace'))
            print('FAILED',job,'continuing with other releases')
            write(folder/'gpu_errors.json',errors)
    write(folder/'queue.json',dict(active=None,order=list(JOBS)))
    return errors


def r2(data):
    src = Path(os.environ['SOURCE5'])
    path = src/'repairs/policy.json'
    policy = read(path)
    if (policy['frames']!=sha(src/'ids.json') or policy['r2']!=sha(src/'r2/best_fault_area.ckpt')
            or policy['ready']!=sha(src/'prepared/ready.json')
            or policy['xgb']!=sha(src/'prepared/xgboost.json')
            or policy['threshold']!=read(src/'r2/results.json')['threshold']):
        raise ValueError('R2 policy mismatch')
    files = [src/'repairs'/f'{i:05d}.npz' for i in range(0,len(data.ids['final']),48)]
    return dict(policy=sha(path),chunks={p.name:sha(p) for p in files})


def init_worker(data,folder,expected,use_r2):
    global context
    context = data,folder,expected,use_r2


def shard(folder,job,pair):
    fid,level = pair
    return folder/'frames'/job/level/(fid+'.json')


def score(task):
    job,pair,show = task
    data,folder,expected,use_r2 = context
    fid,level = pair
    path = shard(folder,job,pair)
    if path.exists():
        return read(path)
    controls = job==CONTROL
    methods = [] if controls else [prediction_name(tag) for tag in tags(job)]
    args = SimpleNamespace(split='final',levels=[level],methods=methods,skip_controls=not controls)
    if controls and use_r2:
        i = data.ids['final'].index(fid)
        args.r2_chunk = Path(os.environ['SOURCE5'])/'repairs'/f'{i//48*48:05d}.npz'
    rows = frame_rows(args,data,fid,expected,folder,show=show,export=False)
    for row in rows:
        row['method'] = row['method'].removeprefix(RUN+'_').removeprefix('v2_')
    write(path,rows)
    return rows


class Means:
    """Online version of report.aggregate. One contribution per eligible frame."""
    def __init__(self):
        self.groups = {}
        self.coverage = defaultdict(int)

    def add(self,cohort,rows):
        for row in rows:
            key = cohort,row['method'],row['level'],row['region']
            if row['region']=='full':
                self.coverage[key[:3]] += 1
            sums,counts = self.groups.setdefault(key,(defaultdict(float),defaultdict(int)))
            counts['frames'] += 1
            for k,v in row.items():
                if k not in ('fid','method','level','region'):
                    counts[k] += int(v is not None)
                    if v is not None:
                        sums[k] += v

    def summary(self,target):
        rows = []
        for (c,m,l,r),(s,n) in sorted(self.groups.items()):
            scored = self.coverage[c,m,l]
            row = dict(cohort=c,method=m,level=l,region=r,frames=n['frames'],
                       scored=scored,target=target,complete=scored==target)
            for k in list(n):
                if k=='frames':
                    continue
                row[k] = s[k]/n[k] if n[k] else None
                if n[k]!=n['frames']:
                    row['valid_'+k] = n[k]
            row['pooled_gate_ceiling'] = s['supported_missing']/s['missing_cells'] if s['missing_cells'] else None
            rows.append(row)
        return rows


def publish(folder,name,rows):
    if not rows:
        return
    path = folder/(name+'.csv')
    tmp = path.with_suffix('.partial')
    with tmp.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)
    write(folder/(name+'.json'),rows)


def fault_table(rows):
    """Positive gains favor reconstruction. Only compare fully paired valid metrics."""
    fault = [r for r in rows if r['region']=='fault' and r['level']!='L0']
    baseline = {(r['cohort'],r['level']):r for r in fault if r['method']=='observed'}
    result = []
    for r in fault:
        ref = baseline[r['cohort'],r['level']]
        if r['method']=='observed':
            continue
        out = {k:r[k] for k in ('cohort','level','method','frames','target','complete')}
        for key,sign in [('chamfer_m',-1),('f_0.2',1),('iou_0.2',1)]:
            out['observed_'+key] = ref[key]
            out[key] = r[key]
            valid = all(x.get('valid_'+key,x['frames'])==r['frames'] for x in (ref,r))
            out['gain_'+key] = sign*(r[key]-ref[key]) if valid else None
        result.append(out)
    return result


def monitor(data,pairs,folder,pool,future,has_r2=True,scored=None):
    progress = dict.fromkeys([CONTROL,*JOBS],0)
    errors = {} if has_r2 else {'r2':'Unavailable or incompatible repair cache'}
    totals = Means()
    joint = Means()
    common = 0
    last = 0
    while True:
        finished = future.done()
        changed = False
        for job,pos in list(progress.items()):
            if job in errors or pos==len(pairs):
                continue
            batch = []
            for i in range(pos,min(pos+16,len(pairs))):
                if job!=CONTROL and (i>=progress[CONTROL] or not ready(data,job,pairs[i])):
                    break
                batch.append((job,pairs[i],i<len(LEVELS)))
            if not batch:
                continue
            try:
                space(data.out)
                for rows in pool.imap(score,batch):
                    pair = pairs[progress[job]]
                    if job!=CONTROL:
                        totals.add(job,read(shard(folder,CONTROL,pair)))
                    totals.add(job,rows)
                    progress[job] += 1
                    changed = True
            except Exception as exc:
                traceback.print_exc()
                errors[job] = repr(exc)
                print('Scoring failed',job,errors[job])
        while common<min(progress.values()):
            for job in progress:
                joint.add('all_models',read(shard(folder,job,pairs[common])))
            common += 1
        done = finished and not changed
        notify = [job for job,signal in (scored or {}).items() if not signal.is_set()
                  and (progress[job]==len(pairs) or job in errors or CONTROL in errors)]
        if time.monotonic()-last>30 or done or notify:
            last = time.monotonic()
            n = len(data.ids['final'])
            paired = totals.summary(n)
            publish(folder,'paired',paired)
            publish(folder,'fault',fault_table(paired))
            publish(folder,'comparison',joint.summary(n))
            if done:
                errors.update(future.result())
            state = 'running'
            if done:
                state = 'complete' if not errors and common==len(pairs) else 'incomplete'
            status = dict(state=state,scored=progress,target_per_job=len(pairs),matched=common,
                          errors=errors,gpu_errors=read(folder/'gpu_errors.json'),updated=time.ctime())
            write(folder/'status.json',status)
            print(status)
            for job in notify:
                write(folder/(job+'.progress.json'),dict(scored=progress[job],target=len(pairs),
                      error=errors.get(job) or errors.get(CONTROL),updated=status['updated']))
                scored[job].set()
        if done:
            return state=='complete'
        if not changed:
            time.sleep(3)


def make_plan(data,meta):
    return dict(ids=order(data),levels=LEVELS,weights=HASHES,r2=meta,
        inputs=sha(data.out/'inputs.json'),locator=sha(data.out/'locator.json'),
        code={p.relative_to(BASE).as_posix():sha(p) for p in BASE.rglob('*.py')})


def main():
    data = Data(verify=True)
    space(data.out)
    folder = data.home/'reports'/RUN
    folder.mkdir(parents=True,exist_ok=True)
    print('Reports',folder)
    if not (data.out/'locator.json').exists():
        fit(data)
    loc = read(data.out/'locator.json')
    if loc['train']!=data.ids['train']:
        raise ValueError('Locator training split changed')
    try:
        meta = r2(data)
    except Exception:
        traceback.print_exc()
        print('R2 unavailable, proceeding with observed and radar controls')
        meta = None
    plan = make_plan(data,meta)
    pairs = [(fid,level) for fid in plan['ids'] for level in LEVELS]
    from .handoff import check_plan,snapshot
    check_plan(folder,plan)
    snapshot(data.out,folder,plan,'serial')
    fixed(folder/'serial_plan.json',plan)
    print('Sequential evaluation order:',list(JOBS))
    write(folder/'gpu_errors.json',{})
    # Fork CPU scorers before any CUDA initialization. Only subprocesses use the GPU.
    with mp.get_context('fork').Pool(6,initializer=init_worker,
            initargs=(data,folder,np.asarray(loc['expected']),bool(meta))) as pool:
        with ThreadPoolExecutor(1) as launch:
            scored = {job:Event() for job in JOBS}
            cancel = Event()
            future = launch.submit(gpu,data,pairs,folder,scored,cancel)
            try:
                ok = monitor(data,pairs,folder,pool,future,bool(meta),scored)
            finally:
                cancel.set()
                for signal in scored.values():
                    signal.set()
    if not ok or not meta:
        raise SystemExit('Partial run. See status.json and model logs. Relaunch the same command to resume.')
    print('All releases and controls complete',folder/'comparison.csv')


if __name__=='__main__':
    if len(sys.argv)==2 and sys.argv[1] in JOBS:
        predict(sys.argv[1])
    elif len(sys.argv)!=1:
        raise SystemExit('Expected a single release name or no arguments')
    else:
        main()
