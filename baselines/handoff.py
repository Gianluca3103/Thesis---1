"""Checkpoint and retire only the verified f92afa0 round-robin controller."""
from contextlib import ExitStack
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import sys
from vod_a.release import read,write,sha


LEGACY = '850b5b0c224fe9e795b1984d651c59eb719a0cb8b862be9922cab44c1821a4b9'
CHANGED = {'overnight.py','lidiff/adapter.py','tests/test_overnight.py','handoff.py'}


def check_plan(folder,plan):
    """Preserve both immutable plans. No blanket bypass of the code fingerprint."""
    current = folder/'serial_plan.json'
    if current.exists() and read(current)!=plan:
        raise ValueError('Different serial run settings. Previous files left intact.')
    prior = folder/'plan.json'
    if prior.exists():
        old = read(prior)
        code = old['code']
        if hashlib.sha256(json.dumps(code,sort_keys=True).encode()).hexdigest()!=LEGACY:
            raise ValueError('Unrecognized previous evaluation revision')
        if old!=dict(plan,code=code) or any(
                code.get(k)!=plan['code'].get(k) for k in (code.keys()|plan['code'].keys())-CHANGED):
            raise ValueError('Incompatible inputs, scoring code, reference, or weights')
        if not current.exists() and any((folder/'frames/lidiff').glob('*/*.json')):
            raise ValueError('Found scores from an earlier LiDiff version. Refusing to mix runs.')


def snapshot(out,folder,plan,label):
    """Copy the small reports and index the immutable per-scan data in place."""
    dest = folder/'checkpoints'/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+label)
    dest.mkdir(parents=True)
    for pattern in ('*.json','*.csv'):
        for src in folder.glob(pattern):
            shutil.copyfile(src,dest/src.name)
    inventory = {}
    for directory in sorted((folder.parents[1]/'predictions').glob('released_v1_*')):
        identity = directory/'identity.json'
        if identity.is_file():
            shutil.copyfile(identity,dest/(directory.name+'.identity.json'))
        pairs = sorted(str(p.relative_to(directory)) for p in (directory/'final').glob('*/*.json')
                       if p.with_suffix('.npy').is_file())
        inventory[directory.name] = pairs
    counts = {k:len(v) for k,v in inventory.items()}
    write(dest/'resume.json',dict(out=str(out),weights=plan['weights'],predictions=inventory,
          counts=counts,score_root=str(folder/'frames')))
    for p in dest.iterdir():
        with p.open('r+b') as f:
            os.fsync(f.fileno())
    print('Saved evaluation checkpoint',dest,counts,flush=True)
    return dest


def controller(proc,out):
    """Reject stale PIDs, new serial jobs, GPU workers and unrelated sessions."""
    cmd = (proc/'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
    if cmd[1:]!=[b'-u',b'-m',b'baselines.overnight'] or proc.stat().st_uid!=os.getuid():
        raise ValueError('Unexpected controller command or owner')
    env = dict(item.split(b'=',1) for item in (proc/'environ').read_bytes().split(b'\0') if b'=' in item)
    paths = [Path(os.fsdecode(p)) for p in env.get(b'PYTHONPATH',b'').split(b':')]
    log = (proc/'fd/1').resolve(strict=True)
    if (env.get(b'OUT')!=os.fsencode(out) or not (proc/'cwd').samefile(out)
            or not (proc/'fd/8').samefile(out/'job.lock')
            or not (proc/'fd/9').samefile(out.parent/'experiment-A.lock')
            or log.parent!=(out/'logs').resolve() or not log.match('overnight_*.log')
            or not any(p.parent==out.parent/'tools' and p.name.startswith('geometry-f92afa0.') for p in paths)):
        raise ValueError('PID does not belong to the previous geometry launch')
    return cmd,log


def retire(pid,out):
    # pidfds bind signals to these specific processes, even if a PID is reused.
    with ExitStack() as stack:
        def handle(n):
            fd = os.pidfd_open(n)
            stack.callback(os.close,fd)
            return fd
        parent = handle(pid)
        proc = Path('/proc')/str(pid)
        cmd,log = controller(proc,out)
        workers = []
        # The six forked pool children have identical command lines. GPU workers
        # have extra arguments and hold their own references to both file locks.
        for n in (proc/'task'/str(pid)/'children').read_text().split():
            child = Path('/proc')/n
            try:
                fd = handle(int(n))
                if (child/'cmdline').read_bytes().rstrip(b'\0').split(b'\0')!=cmd:
                    continue
                if controller(child,out)[1]!=log or (child/'stat').read_text().rsplit(')',1)[1].split()[1]!=str(pid):
                    raise ValueError('Unverified pool child')
                workers.append(fd)
            except (FileNotFoundError,ProcessLookupError):
                continue
        if len(workers)!=6:
            raise ValueError('Expected the old scheduler with its six CPU scorers. No signal sent.')
        print('Retiring previous controller and CPU pool only',pid,log,flush=True)
        signal.pidfd_send_signal(parent,signal.SIGTERM)
        for fd in workers:
            try:
                signal.pidfd_send_signal(fd,signal.SIGTERM)
            except ProcessLookupError:
                pass


def main(pid):
    from .common.data import Data
    from .overnight import make_plan,r2,space,RUN,HASHES,JOBS
    # No writes to shared dataset metadata during the preflight.
    os.environ['RANK'] = '1'
    data = Data()
    space(data.out)
    folder = data.home/'reports'/RUN
    if not (folder/'plan.json').is_file() or (folder/'serial_plan.json').exists():
        raise ValueError('No matching legacy run to switch')
    plan = make_plan(data,r2(data))
    check_plan(folder,plan)
    for name,digest in HASHES.items():
        found = [data.out/'weights'/model/name for model in set(JOBS.values())
                 if (data.out/'weights'/model/name).is_file()]
        if len(found)!=1 or sha(found[0])!=digest:
            raise ValueError('Missing or changed checkpoint '+name)
    controller(Path('/proc')/str(pid),data.out)
    snapshot(data.out,folder,plan,'before_switch')
    retire(pid,data.out)


if __name__=='__main__':
    main(int(sys.argv[1]))
