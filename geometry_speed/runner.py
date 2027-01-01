"""Serial VoD optimization with independent development probes and frozen selections."""
from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
from threading import Event
import traceback
import numpy as np
from vod_a.release import read,write,fixed,sha
from baselines import overnight as run
from baselines.common.data import Data
from baselines.handoff import snapshot

PROFILE = 'optimized_v1'
MODELS = {'lidiff':'lidiff','patchscene10':'patchscene'}
OPTIONS = {'lidiff':['original','cached','keops'],'patchscene10':['1','2','4','8']}


def choose(job,results):
    ref = results[0]
    if ref['option']!=OPTIONS[job][0] or len(ref['rows'])!=3:
        raise ValueError('Missing reference')
    summary = {}
    for result in results:
        rows = result['rows']
        if len(rows)!=3:
            raise ValueError('Incomplete measurements')
        diff = []
        for a,b in zip(ref['rows'],rows):
            if (a['fid'],a['level'],a['quality'].keys())!=(b['fid'],b['level'],b['quality'].keys()):
                raise ValueError('Mismatched development samples')
            for tag,v in a['quality'].items():
                w = b['quality'][tag]
                diff.append((abs(v['cd']-w['cd']),abs(v['f']-w['f']),
                             abs(v['points']-w['points'])/max(1,v['points'])))
        cd = max(x[0] for x in diff)
        f = max(x[1] for x in diff)
        size = max(x[2] for x in diff)
        ms = statistics.median(x['latency_ms'] for x in rows)
        audit = result.get('audit',{})
        verified = job!='lidiff' or result['option']=='original' or audit.get('verified')==800
        summary[result['option']] = dict(median_ms=ms,peak_mib=max(r['peak_mib'] for r in rows),
                max_cd_change_m=cd,max_f_change=f,max_relative_size_change=size,
                accepted=verified and cd<=.001 and f<=.001 and size<=.005)
    base = ref['option']
    best = min((k for k in summary if summary[k]['accepted']),key=lambda k:summary[k]['median_ms'])
    if summary[best]['median_ms']>.95*summary[base]['median_ms']:
        best = base
    return dict(selected=best,measurements=summary,reference=base,
                speedup=summary[base]['median_ms']/summary[best]['median_ms'])


def optional_keops(data,env):
    dest = data.out/'runtime'/PROFILE/'keops'
    cache = dest/'cache'
    cache.mkdir(parents=True,exist_ok=True)
    env = dict(env,KEOPS_CACHE_FOLDER=str(cache),PYKEOPS_BUILD_FOLDER=str(cache),
               PYTHONPATH=str(dest)+os.pathsep+env['PYTHONPATH'])
    if not (dest/'ready.json').exists():
        cmd = [sys.executable,'-m','pip','install','--disable-pip-version-check','--no-deps',
               '--timeout','25','--retries','1','--target',str(dest),'--upgrade',
               'pykeops==2.3','keopscore==2.3','pybind11==2.13.6']
        subprocess.run(cmd,check=True,env=env,timeout=300)
        write(dest/'ready.json',dict(version='2.3'))
    return env


def invoke(data,folder,job,env,action,option):
    if option=='keops':
        env = optional_keops(data,env)
    cmd = [sys.executable,'-X','utf8','-u','-m','geometry_speed.worker',action,job,option]
    with (folder/(job+'.log')).open('a') as log:
        print(time.ctime(),action,job,option,file=log,flush=True)
        subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,
                       pass_fds=(8,9),timeout=1200 if action=='probe' else None)


def phase(folder,job,step):
    write(folder/'queue.json',dict(active=job,phase=step,order=list(run.JOBS)))
    print(time.ctime(),job,step)


def benchmark(data,folder,job,env):
    result_path = folder/(job+'.selection.json')
    if not result_path.exists():
        results = []
        failed = {}
        for option in OPTIONS[job]:
            trial = folder/'bench'/(job+'_'+option+'.json')
            if not trial.exists():
                phase(folder,job,'development benchmark '+option)
                try:
                    invoke(data,folder,job,env,'probe',option)
                except (subprocess.SubprocessError,OSError) as exc:
                    if not results:
                        raise
                    failed[option] = str(exc)
                    print('Skipping unavailable candidate',option,exc)
                    continue
            results.append(read(trial))
        fixed(result_path,dict(choose(job,results),failed_trials=failed))
    result = read(result_path)
    print(job,'development selection',result)
    return result['selected']


def queue(data,pairs,folder,scored,cancel):
    errors = {}
    for job,model in MODELS.items():
        if cancel.is_set():
            break
        try:
            if not all(run.ready(data,job,p) for p in pairs):
                run.space(data.out)
                phase(folder,job,'checking dependencies')
                path = run.setup(data.out,model)
                env = dict(os.environ,PYTHONPATH=str(path)+os.pathsep+os.environ['PYTHONPATH'])
                option = benchmark(data,folder,job,env)
                if job=='lidiff' and (folder/'lidiff.fallback.json').exists():
                    option = 'original'
                phase(folder,job,'inference '+option)
                try:
                    invoke(data,folder,job,env,'infer',option)
                except subprocess.CalledProcessError:
                    # All LiDiff paths use the same exact search. A GPU extension
                    # may still fail on a larger scan. Retry with baseline kernels.
                    if job!='lidiff' or option=='original':
                        raise
                    run.space(data.out)
                    phase(folder,job,'resuming with original LiDiff kernels')
                    write(folder/'lidiff.fallback.json',dict(previous=option,selected='original'))
                    invoke(data,folder,job,env,'infer','original')
                if not all(run.ready(data,job,p) for p in pairs):
                    raise RuntimeError('Missing predictions')
            phase(folder,job,'finishing scoring')
            scored[job].wait()
            timing(data,folder,job,pairs)
        except Exception as exc:
            traceback.print_exc()
            print('See',folder/(job+'.log'))
            errors[job] = repr(exc)
            write(folder/'gpu_errors.json',errors)
    phase(folder,None,'finished')
    return errors


def verify(data):
    run.space(data.out)
    old = data.home/'reports'/run.RUN
    plan = run.make_plan(data,run.r2(data))
    if read(old/'serial_plan.json')!=plan:
        raise ValueError('Old serial evaluation code, inputs or R2 policy differ')
    for model in set(run.JOBS.values()):
        from baselines.common.assets import manifest,source
        source(data.out,model)
        for name in manifest(model)['weights']:
            if sha(data.out/'weights'/model/name)!=run.HASHES[name]:
                raise ValueError('Checkpoint mismatch '+name)
    n = len(plan['ids'])*len(plan['levels'])
    status = read(old/'status.json')
    for job in ['controls','a2c_student','a2c_teacher']:
        if status['scored'].get(job)!=n:
            raise ValueError('Expected finished '+job)
    return old,plan


def timing(data,folder,job,pairs):
    # Split actual validation times by backend before comparing performance.
    by_backend = {}
    for fid,level in pairs:
        p = data.home/'predictions'/run.prediction_name(job)/'final'/level/(fid+'.json')
        if p.is_file():
            stats = read(p)
            by_backend.setdefault(stats.get('implementation','original'),[]).append(stats['latency_ms'])
    write(folder/(job+'.timing.json'),{
        k:dict(scans=len(v),median_ms=statistics.median(v),mean_ms=statistics.mean(v))
        for k,v in by_backend.items()})


def reuse(data,folder,old,pairs):
    # Copy small, immutable metric records. Keep all source reports and clouds.
    for job in (run.CONTROL,'a2c_student','a2c_teacher','lidiff'):
        count = 0
        for pair in pairs:
            if job!=run.CONTROL and not run.ready(data,job,pair):
                if job=='lidiff':
                    continue
                raise ValueError(f'Missing {job} {pair}')
            src,dest = (run.shard(d,job,pair) for d in (old,folder))
            if src.is_file() and not dest.exists():
                dest.parent.mkdir(parents=True,exist_ok=True)
                tmp = dest.with_suffix('.copy')
                shutil.copyfile(src,tmp)
                tmp.replace(dest)
            count += int(dest.is_file())
        print('Reusing',job,count,'score files')


def main():
    data = Data(verify=True)
    old,plan = verify(data)
    snapshot(data.out,old,plan,'before_optimized')
    folder = old.parent/PROFILE
    (folder/'bench').mkdir(parents=True,exist_ok=True)
    code = {p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}
    fixed(folder/'serial_plan.json',dict(plan,optimization=code,patchscene_steps=10,
                                       lidiff_steps=50,source_plan=sha(old/'serial_plan.json')))
    pairs = [(fid,level) for fid in plan['ids'] for level in run.LEVELS]
    loc = read(data.out/'locator.json')
    if loc['train']!=data.ids['train']:
        raise ValueError('Locator training split changed')
    print('Reports',folder)
    # This process and its forked scorers only. The released_v1 job remains unchanged.
    run.JOBS.pop('patchscene')
    run.JOBS['patchscene10'] = 'patchscene'
    write(folder/'gpu_errors.json',{})
    phase(folder,None,'loading saved scores')
    reuse(data,folder,old,pairs)
    with mp.get_context('fork').Pool(6,initializer=run.init_worker,
            initargs=(data,folder,np.asarray(loc['expected']),True)) as pool:
        with ThreadPoolExecutor(1) as launch:
            scored = {job:Event() for job in run.JOBS}
            cancel = Event()
            future = launch.submit(queue,data,pairs,folder,scored,cancel)
            try:
                ok = run.monitor(data,pairs,folder,pool,future,True,scored)
            finally:
                cancel.set()
                for signal in scored.values():
                    signal.set()
    if not ok:
        raise SystemExit('Incomplete run. See status.json and model logs.')
    print('Finished',folder/'comparison.csv')


if __name__=='__main__':
    main()
