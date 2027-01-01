"""Run one common evaluator over full clouds, independent of inference."""
import csv
from collections import defaultdict
from pathlib import Path
import time
import numpy as np
from tqdm import tqdm
from vod_a.release import read, write, fixed
from baselines.common.data import CFG, xyz, transform, save
from .regions import GRID, keys, crop, repair, boxes, Masks
from .metrics import metrics, preservation


def fit(data, limit=0):
    ids = data.ids['train'][:limit or None]
    counts = []
    for fid in tqdm(ids, desc='Fit train-only healthy density'):
        l,r = data.calib(fid)
        clean = crop(data.observed(fid,'L0'), np.linalg.solve(r,l))
        counts.append(GRID.count(np.unique(keys(clean))))
    avg = np.mean(counts, axis=0)
    fixed(data.out/('pilot_locator.json' if limit else 'locator.json'),
          dict(train=ids, expected=avg.tolist()))
    return avg


def table(folder, name, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (folder/(name+'.csv')).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    write(folder/(name+'.json'), rows)


def aggregate(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['method'],r['level'],r['region']].append(r)
    result = []
    for (name,level,region), entries in sorted(groups.items()):
        row = dict(method=name, level=level, region=region, frames=len(entries))
        for key in entries[0]:
            if key in ('method','level','region','fid'):
                continue
            values = [e[key] for e in entries if e[key] is not None]
            row[key] = float(np.mean(values)) if values else None
            if len(values) != len(entries):
                row['valid_'+key] = len(values)
        missing = sum(e['missing_cells'] for e in entries)
        supported = sum(e['supported_missing'] for e in entries)
        row['pooled_gate_ceiling'] = supported/missing if missing else None
        result.append(row)
    return result


def preview(path, ref, observed, pred):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,3,figsize=(12,4), constrained_layout=True)
    for ax, title, p in zip(axes,('Clean reference','Observed',path.stem),(ref,observed,pred)):
        ax.scatter(-p[:,1],p[:,0],s=.14,c=p[:,2],vmin=-3,vmax=2,cmap='viridis')
        ax.set(title=title,xlim=(-25.6,25.6),ylim=(0,51.2),aspect='equal',xlabel='Right (m)')
    axes[0].set_ylabel('Forward (m)')
    fig.savefig(path,dpi=160)
    plt.close(fig)


def variants(args, data, fid, level, observed, radar, inv, expected):
    yield 'observed', observed, len(observed), {}
    start = time.perf_counter()
    joined = np.concatenate((observed,radar))
    yield 'radar_insert', joined, len(radar), dict(latency_ms=1000*(time.perf_counter()-start))
    if getattr(args,'r2_chunk',None):
        with np.load(args.r2_chunk,allow_pickle=False) as archive:
            added = crop(xyz(archive[f'{fid}_{int(level[1])}']),inv)
        yield 'r2_repaired', np.concatenate((observed,added)), len(added), {}
    for name in args.methods:
        directory = data.home/'predictions'/name/args.split/level
        raw = xyz(np.load(directory/(fid+'.npy'),allow_pickle=False))
        info = directory/(fid+'.json')
        stats = read(info) if info.exists() else {}
        points = crop(raw,inv)
        yield name, points, len(raw), stats
        if not name.endswith('_repaired'):
            start = time.perf_counter()
            repaired = repair(observed, points, expected)
            cost = 1000*(time.perf_counter()-start)
            yield name+'_repair', repaired, len(repaired)-len(observed), dict(stats, repair_ms=cost)


def frame_rows(args,data,fid,expected,folder,show=False,export=True):
    rows = []
    camera, _ = data.calib(fid)
    cloud, mat = data.radar(fid)
    inv = np.linalg.inv(mat)
    full_radar = transform(cloud,mat)
    radar = crop(full_radar,inv)
    gate_radar = full_radar if data.sweeps == 5 else transform(data.scans.radar5(fid),mat)
    clean = crop(data.observed(fid,'L0'),inv)
    labels = boxes(data.scans.lidar/'label_2'/(fid+'.txt'))
    for level in args.levels:
        observed = crop(data.observed(fid,level),inv)
        masks = Masks(clean,observed,gate_radar,camera,labels,fid)
        total = len(masks.missing)
        passed = int(masks.supported.sum())
        for name,p,n,stats in variants(args,data,fid,level,observed,radar,inv,expected):
            if getattr(args,'skip_controls',False) and name in ('observed','radar_insert'):
                continue
            dest = folder/'clouds'/level/name
            if export and (name.endswith('_repair') or name in ('observed','radar_insert')):
                save(dest/(fid+'.npy'),p)
            if show:
                viz = folder/'preview'/level
                viz.mkdir(parents=True,exist_ok=True)
                preview(viz/(name+'.png'),clean,observed,p)
            kept = preservation(p,observed,clean)
            for region, selected in masks.groups(p).items():
                row = dict(fid=fid, level=level, method=name, region=region,
                           generated_points=n, healthy_preservation=kept,
                           ground_supported=int(masks.plane is not None),
                           missing_cells=total, supported_missing=passed,
                           gate_ceiling=passed/total if total else None,
                           latency_ms=stats.get('latency_ms'), peak_mib=stats.get('peak_mib'),
                           repair_ms=stats.get('repair_ms'))
                rows.append(dict(row, **metrics(selected,masks.clean[region])))
    return rows


def evaluate(args,data):
    if args.split == 'final' and args.limit:
        raise ValueError('Final reports require the complete held-out split')
    ids = data.ids[args.split][:args.limit or None]
    folder = data.home/'reports'/args.run
    folder.mkdir(parents=True,exist_ok=True)
    pilot = args.action == 'pilot'
    if pilot:
        expected = fit(data,32)
    else:
        loc = read(data.out/'locator.json')
        if loc['train'] != data.ids['train']:
            raise ValueError('Incompatible healthy reference')
        expected = np.array(loc['expected'])
    fixed(folder/'plan.json',dict(ids=ids,levels=args.levels,methods=args.methods,
                                  split=args.split,pilot=pilot,sweeps=data.sweeps))
    rows = []
    for fid in tqdm(ids,desc='Paired geometry'):
        rows.extend(frame_rows(args,data,fid,expected,folder,show=fid==ids[0]))
    table(folder,'frames',rows)
    summary = aggregate(rows)
    table(folder,'comparison',summary)
    for row in summary:
        if row['region']=='fault':
            print(row['method'],row['level'],'fault CD m',row['chamfer_m'],'F@.2',row['f_0.2'])
    print('Reports',folder)
