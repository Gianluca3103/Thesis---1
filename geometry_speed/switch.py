"""Switch a verified cc29f26 serial job at a completed scan boundary."""
from contextlib import ExitStack
import os
from pathlib import Path
import signal
import time

from vod_a.release import read
from baselines import overnight as run
from baselines.handoff import snapshot
from .runner import verify


CONTROL = [b'-u',b'-m',b'baselines.overnight']


def args(proc):
    return (proc/'cmdline').read_bytes().rstrip(b'\0').split(b'\0')[1:]


def parent(proc):
    return (proc/'stat').read_text().rsplit(')',1)[1].split()[1]


def validate(proc,out,log,command):
    if (args(proc)!=command or proc.stat().st_uid!=os.getuid() or
            not (proc/'cwd').samefile(out) or not (proc/'fd/1').samefile(log)
            or not (proc/'fd/8').samefile(out/'job.lock')
            or not (proc/'fd/9').samefile(out.parent/'experiment-A.lock')):
        raise RuntimeError('Unexpected process identity or lock. Refusing switch.')
    env = dict(s.split(b'=',1) for s in (proc/'environ').read_bytes().split(b'\0') if b'=' in s)
    paths = [Path(os.fsdecode(s)) for s in env.get(b'PYTHONPATH',b'').split(b':')]
    if (env.get(b'OUT')!=os.fsencode(out) or not any(
            p.parent==out.parent/'tools' and p.name.startswith('geometry-cc29f26.') for p in paths)):
        raise RuntimeError('Unexpected release path. Refusing switch.')


def find(out):
    candidates = {}
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            if proc.stat().st_uid!=os.getuid() or args(proc)!=CONTROL:
                continue
            log = (proc/'fd/1').resolve(strict=True)
            if log.parent==(out/'logs').resolve() and log.match('serial_*.log'):
                candidates[proc.name] = (proc,log,parent(proc))
        except (OSError,IndexError):
            continue
    roots = [(p,log) for p,log,ppid in candidates.values() if ppid not in candidates]
    if len(roots)!=1 or len(candidates)!=7:
        raise RuntimeError('Expected exactly one previous serial controller with six scorers. No changes made.')
    return roots[0]


def boundary(data,job,plan,timeout=240):
    pairs = [(fid,level) for fid in plan['ids'] for level in plan['levels']]
    pair = next((p for p in pairs if not run.ready(data,job,p)),None)
    if pair:
        print('Waiting for current scan',job,pair,flush=True)
        deadline = time.monotonic()+timeout
        while not run.ready(data,job,pair):
            if time.monotonic()>deadline:
                raise TimeoutError('No new complete scan. Leaving serial evaluation in place.')
            time.sleep(.15)


def switch(data,old,plan):
    proc,log = find(data.out)
    job = read(old/'queue.json')['active']
    if job not in ('lidiff','patchscene'):
        raise RuntimeError('Expected the active serial LiDiff or PatchScene worker.')
    worker = [b'-X',b'utf8',*CONTROL,job.encode()]
    with ExitStack() as stack:
        def identity(p,cmd):
            fd = os.pidfd_open(int(p.name))
            stack.callback(os.close,fd)
            validate(p,data.out,log,cmd)
            return fd
        def send(fd,sig):
            try:
                signal.pidfd_send_signal(fd,sig)
            except ProcessLookupError:
                pass
        controller = identity(proc,CONTROL)
        snapshot(data.out,old,plan,'before_switch')
        # Freeze scheduling only. If any check fails, continue the original
        # controller. Never send a process-group signal or rely on PID reuse.
        signal.pidfd_send_signal(controller,signal.SIGSTOP)
        try:
            for _ in range(100):
                if (proc/'stat').read_text().rsplit(')',1)[1].split()[0]=='T':
                    break
                time.sleep(.02)
            else:
                raise RuntimeError('Unable to pause the serial controller')
            ids = {n for thread in (proc/'task').iterdir()
                   for n in (thread/'children').read_text().split()}
            scorers,workers = [],[]
            for n in ids:
                child = Path('/proc')/n
                cmd = args(child)
                if parent(child)!=proc.name or cmd not in (CONTROL,worker):
                    raise RuntimeError('Unexpected child. Keeping the original serial controller.')
                (scorers if cmd==CONTROL else workers).append(identity(child,cmd))
            if len(scorers)!=6 or len(workers)!=1:
                raise RuntimeError('Unverified worker set. Original evaluation retained.')
            boundary(data,job,plan)
            print('Switching after saved scan. Prior controller',proc.name,flush=True)
            for fd in [*workers,*scorers,controller]:
                send(fd,signal.SIGTERM)
        finally:
            send(controller,signal.SIGCONT)


def main():
    os.environ['RANK'] = '1'
    data = run.Data()
    old,plan = verify(data)
    switch(data,old,plan)


if __name__=='__main__':
    main()
