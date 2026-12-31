"""Entry point for the VoD geometric benchmark. See docs/protocol.md."""
import argparse
import os
from pathlib import Path
import re
import numpy as np
from tqdm import tqdm
from vod_a.release import fixed, sha
from .common.assets import MODELS, source, weights
from .common.data import Data, FOG, EXTRA, save, xyz


def label(value):
    if not re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9_.-]*', value):
        raise argparse.ArgumentTypeError('Expected simple experiment name')
    return value


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['assets','prepare','pilot','train','smoke','infer','import','evaluate'])
    p.add_argument('--model',choices=MODELS)
    p.add_argument('--run',type=label)
    p.add_argument('--name',type=label)
    p.add_argument('--methods',nargs='*',type=label,default=[])
    p.add_argument('--split',choices=['dev','final'],default='dev')
    p.add_argument('--levels',nargs='+',choices=list(FOG)+list(EXTRA),default=list(FOG)[:5])
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--dev-limit',type=int,default=0)
    p.add_argument('--probe',type=int,default=5)
    p.add_argument('--map-radius',type=int,default=0)
    p.add_argument('--batch',type=int)
    p.add_argument('--patch-batch',type=int,default=16)
    p.add_argument('--memory',type=float,default=1.)
    p.add_argument('--epochs',type=int)
    p.add_argument('--updates',type=int)
    p.add_argument('--lr',type=float)
    p.add_argument('--refiner',type=label)
    p.add_argument('--probe-pair',action='store_true')
    p.add_argument('--flow-stage',choices=['teacher','reflow','distill'],default='teacher')
    p.add_argument('--parent',type=label)
    p.add_argument('--external',type=Path)
    for k in ('released','student','refine','remove-ground','bf16','r2','verify','sources-only'):
        p.add_argument('--'+k,action='store_true')
    a = p.parse_args(argv)
    if a.action not in ('prepare','assets','pilot') and not a.run:
        p.error('Choose an explicit --run')
    if a.action in ('smoke','train','infer') and not a.model:
        p.error('--model required')
    if a.probe_pair and (a.action!='infer' or a.split!='dev' or a.model!='lidiff' or
                         a.released or not a.limit or not a.name):
        p.error('LiDiff probe pairs require dev inference with --limit and --name')
    if a.flow_stage!='teacher':
        if a.model!='a2cflow' or a.released or a.student:
            p.error('Choose an A2CFlow training stage or released inference')
        if a.action!='infer' and not a.parent:
            p.error('Supply --parent RUN for clean-split teacher or ReFlow EMA')
        if int(os.getenv('WORLD_SIZE','1'))!=1:
            p.error('Generated-pair stages use one GPU')
    if a.model=='a2cflow' and a.epochs or a.updates and a.model!='a2cflow':
        p.error('A2CFlow uses --updates, other models use --epochs')
    if (a.student and a.model!='a2cflow' or a.refine and a.model!='lidiff'
            or a.remove_ground and a.model!='radar_diffusion'
            or a.released and (a.action!='infer' or a.model=='radar_diffusion')):
        p.error('Unsupported model or checkpoint variant')
    if a.split=='final' and (a.action not in ('infer','import','evaluate') or a.limit):
        p.error('Final split is reserved for complete inference and scoring')
    if not 0<a.memory<=1 or min(a.limit,a.dev_limit)<0 or any(
            x is not None and x<=0 for x in (a.probe,a.patch_batch,a.batch,a.lr,a.epochs,a.updates)):
        p.error('Invalid size or memory budget')
    if a.map_radius and (a.map_radius<0 or a.model not in ('patchscene','lidiff') or
                         a.action not in ('train','smoke')):
        p.error('Positive map radius only for PatchScene or LiDiff training')
    if a.action=='pilot':
        a.limit = a.limit or 3
        a.run = a.run or 'pilot'
    if a.action=='import' and (not a.external or (a.r2 and (a.split!='final' or not a.run.endswith('_repaired')))):
        p.error('Specify --external PATH. R2 requires --split final and a *_repaired run name')
    if len(set(a.levels))!=len(a.levels) or len(set(a.methods))!=len(a.methods):
        p.error('Duplicate input')
    return a


def external(a,data):
    dest = data.home/'predictions'/a.run
    ids = data.ids[a.split][:a.limit or None]
    fixed(dest/'identity.json',dict(external=str(a.external.resolve()),r2=a.r2,
          inputs=sha(data.out/'inputs.json'),policy=sha(a.external/'policy.json') if a.r2 else None))
    for i,fid in enumerate(tqdm(ids,desc='Import LiDAR XYZ')):
        for level in a.levels:
            if a.r2:
                if level not in list(FOG)[:5]:
                    raise ValueError('R2 supports released L0–L4 levels only')
                with np.load(a.external/('%05d.npz'%(i//48*48)),allow_pickle=False) as f:
                    added = xyz(f[f'{fid}_{int(level[1])}'])
                points = np.concatenate((data.observed(fid,level)[:,:3],added))
            else:
                points = np.load(a.external/a.split/level/(fid+'.npy'),allow_pickle=False)
            save(dest/a.split/level/(fid+'.npy'),points)


def main():
    a = parse()
    if a.action=='assets':
        out = Path(os.environ['OUT'])
        errors = []
        for model in ([a.model] if a.model else MODELS):
            try:
                print(source(out,model,True))
                if not a.sources_only:
                    weights(out,model)
            except Exception as e:
                print('Unavailable',model,repr(e))
                errors.append(model)
        if errors:
            raise RuntimeError('Asset failures '+str(errors))
        return
    data = Data(a.verify)
    data.map_radius = a.map_radius
    if a.action=='import':
        external(a,data)
    elif a.action in ('prepare','pilot','evaluate'):
        from .evaluation.report import fit,evaluate
        if a.action=='prepare':
            fit(data)
        else:
            evaluate(a,data)
    else:
        from .common.engine import train,infer
        (infer if a.action=='infer' else train)(a,data)


if __name__=='__main__':
    main()
