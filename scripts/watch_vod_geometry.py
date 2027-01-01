"""Read-only live display for both the original and sequential VoD evaluation."""
import argparse
import json
import os
from pathlib import Path
import shutil
import statistics
import sys
import time

from tqdm import tqdm


DEFAULT = Path('/mnt/3D10B36523559581/Gianluca/VoD_Fog_Official_L4DR/geometric_benchmarks_v1')
NAMES = {'a2c_student':'A2CFlow Student', 'a2c_teacher':'A2CFlow Teacher',
         'lidiff':'LiDiff + refine', 'patchscene':'PatchScene'}


def read(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def modified(path):
    try:
        return path.stat().st_mtime
    except FileNotFoundError:
        return 0


def bar(n, total, width):
    return tqdm.format_meter(n, total, elapsed=0, ncols=max(21, width),
                             bar_format='{percentage:5.1f}%|{bar}| {n_fmt}/{total_fmt}')


class Display:
    def __init__(self, out, optimized=False):
        self.home = out/'radar5'
        self.folder = self.home/'reports'/('optimized_v1' if optimized else 'released_v1')
        self.names = dict(NAMES)
        if optimized:
            self.names.pop('patchscene')
            self.names['patchscene10'] = 'PatchScene 10'
        self.version = None
        self.pairs = []
        self.counts = {}

    def files(self, job, index):
        fid, level = self.pairs[index]
        prefix = 'released_v1_' + ('v2_' if job=='lidiff' and self.version=='serial' else '')
        tags = (job,job+'_refined') if job=='lidiff' else (job,)
        return [self.home/'predictions'/(prefix+t)/'final'/level/(fid+'.json') for t in tags]

    def count(self, job, scored):
        # Both writers traverse the immutable plan in order. Only inspect the
        # new suffix, never load point clouds or rescan completed directories.
        n = max(self.counts.get(job,0),scored)
        while n<len(self.pairs):
            if not all(p.is_file() and p.with_suffix('.npy').is_file() for p in self.files(job,n)):
                break
            n += 1
        self.counts[job] = n
        return n

    def speed(self, job, n):
        stamps = [modified(self.files(job,i)[-1]) for i in range(max(0,n-21),n)]
        intervals = [b-a for a,b in zip(stamps,stamps[1:]) if b>a>0]
        if len(intervals)<3:
            return 'Estimating speed...'
        seconds = statistics.median(intervals)
        left = tqdm.format_interval(seconds*(len(self.pairs)-n))
        return f'{seconds:.2f} s/scan   Est. GPU time left for this model {left}'

    def lines(self, columns):
        names = self.names
        serial = (self.folder/'serial_plan.json').exists()
        version = 'serial' if serial else 'rotation'
        if self.version!=version:
            plan = read(self.folder/('serial_plan.json' if serial else 'plan.json'))
            if not plan:
                return ['Waiting for the evaluation plan...',str(self.folder)]
            self.pairs = [(fid,level) for fid in plan['ids'] for level in plan['levels']]
            self.version = version
            self.counts = {}
        total = len(self.pairs)
        status_file = self.folder/'status.json'
        status = read(status_file)
        scores = status.get('scored',{})
        queue = read(self.folder/'queue.json') if serial else {}
        failed = {**status.get('errors',{}), **read(self.folder/'gpu_errors.json')}
        age = max(0,int(time.time()-modified(status_file)))
        stale = age>120 and status.get('state')=='running'
        state = 'status stale' if stale else status.get('state','waiting')
        live = state=='running'
        active = queue.get('active')
        if not serial and live:
            jobs = [j for j in names if j not in failed and scores.get(j,0)<total]
            active = max(jobs,key=lambda j:modified(self.folder/(j+'.log')),default=None)
        if not live or active in failed or active not in names:
            active = None

        def row(label, n, goal, flag=''):
            return f'{label:<16} {bar(n,goal,columns-31)}  {flag}'

        result = [f'VoD geometry   {version}   {state}   {status.get("updated","")}',
                  row('Models scored',sum(scores.get(j,0) for j in names),total*len(names)),
                  row('Controls scored',scores.get('controls',0),total),'',
                  'Model predictions (one scan = one frame at one weather level)']
        for job,name in names.items():
            n = self.count(job,scores.get(job,0))
            if job in failed:
                flag = 'FAILED'
            elif scores.get(job)==total:
                flag = 'done'
            elif n==total:
                flag = 'scoring' if live else 'unscored'
            elif job==active:
                flag = 'active' if serial else 'latest'
            else:
                flag = 'queued' if live else 'pending'
            result.append(row(name,n,total,flag))
        if queue.get('phase'):
            result.append('Stage  '+queue['phase'])
        if active:
            n = self.counts[active]
            title = 'Active' if serial else 'Latest model log'
            result.extend(['',f'{title}  {names[active]}   Scored {scores.get(active,0)}/{total}'])
            if n<total:
                fid,level = self.pairs[n]
                result.append(f'Next unsaved scan  {fid}  {level}')
                if 'phase' not in queue or queue['phase'].startswith(('inference','resuming')):
                    result.append(self.speed(active,n))
        for job in ('lidiff','patchscene10'):
            selection = read(self.folder/(job+'.selection.json'))
            if selection:
                choice = selection['selected']
                if job=='lidiff' and (self.folder/'lidiff.fallback.json').exists():
                    result.append('LiDiff fell back to the original implementation')
                else:
                    result.append(f"{names[job]}  {choice}  Dev speedup {selection['speedup']:.2f}x")
        if failed:
            result.append('Errors  '+', '.join(names.get(j,j) for j in failed)+'  (see model logs)')
        if stale:
            result.append(f'Last status {tqdm.format_interval(age)} ago. Check the launcher log.')
        if live and serial and not active and not queue.get('phase'):
            result.append('Waiting for queue update or final scoring.')
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=DEFAULT)
    parser.add_argument('--once',action='store_true')
    parser.add_argument('--optimized',action='store_true')
    parser.add_argument('--pid',type=int)
    parser.add_argument('--log',type=Path)
    args = parser.parse_args()
    display = Display(args.out,args.optimized)
    if args.once or not sys.stdout.isatty():
        print('\n'.join(display.lines(90)))
        return
    try:
        print('\033[?1049h\033[?25l',end='')
        while True:
            if args.pid:
                try:
                    if os.waitpid(args.pid,os.WNOHANG)[0]:
                        break
                except ChildProcessError:
                    try:
                        os.kill(args.pid,0)
                    except ProcessLookupError:
                        break
            width = max(30,shutil.get_terminal_size().columns-1)
            lines = display.lines(width)+['','Refresh 2s    Ctrl+C closes this display only']
            print('\033[H'+'\n'.join('\033[2K'+line[:width] for line in lines)+'\033[J',
                  end='',flush=True)
            time.sleep(2)
    except KeyboardInterrupt:
        return
    finally:
        print('\033[?25h\033[?1049l',end='',flush=True)
    print('\n'.join(display.lines(90)))
    if args.log:
        print('Launcher exited. Last log messages from',args.log)
        with args.log.open('rb') as f:
            f.seek(max(0,args.log.stat().st_size-2000))
            print(f.read().decode(errors='replace'))


if __name__=='__main__':
    main()
