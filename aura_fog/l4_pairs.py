"""Paired AEVA L4 study. Keep the 20-sweep cohort and change only radar history."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import shutil

import numpy as np
from scipy.spatial import cKDTree
import torch
from tqdm import tqdm

from vod_fog import ALPHAS
from vod_fog.cache import _archive, _atomic, _json, _sha
from . import load_input
from .experiment_b_data import (SPLITS, assignment_csv, blocks, localize,
                                radar_source, save_once)
from .five_cache import latest_five
from .localization import Radar, keys, observe
from .localization_data import schedule
from .r2_compare import raw, read, sha256
from .r2_metrics import GRID, TOTAL, require
from .radius_data import FOLDS, SEED, SHAPE

HISTORIES = (5, 20)
RADIUS = .8
WIDE = 1.6
MINIMUM = 6


def plan(args):
    views, cfg_hash = schedule(args.fog, False)
    cfg = read(args.fog/"config.json")
    original = args.work/"cache/manifest.json"
    manifest = read(original)
    require(cfg["manifest_sha256"] == sha256(original)
            and cfg["config"]["source_index"] == sha256(args.data/"dataset.json")
            and cfg["config"]["source_availability"] == sha256(args.data/"available_data.json")
            and cfg["alpha"] == list(ALPHAS) and ALPHAS[4] == .2,
            "Expected the original AEVA cohort, matched radar source and L4 cache")
    splits = {}
    for split in SPLITS:
        rows = sorted([(*v, 4) for v in views[split]], key=lambda r:int(r[1]))
        require(len(rows) == sum(s["count"] for s in manifest["splits"][split])
                and len({int(r[1]) for r in rows}) == len(rows), f"Incomplete {split} cohort")
        splits[split] = rows
        print(f"L4 {split} | {len(rows):,} views | {len(set(r[2] for r in rows))} scenes")
    csv = assignment_csv(splits)
    identity = dict(assignments=_sha(csv), dataset=cfg_hash, parent=sha256(original),
                    seed=SEED, folds=FOLDS, level=4, alpha=ALPHAS[4], min_voxels=MINIMUM,
                    radius_m=RADIUS, conditioning_radius_m=WIDE, histories=list(HISTORIES),
                    code={k:sha256(Path(__file__).with_name(k+".py")) for k in
                          ("l4_pairs","experiment_b_data","localization","localization_data",
                           "evaluate_localization","r2_compare","radius_data","five_cache")})
    args.out.mkdir(exist_ok=True, parents=True)
    save_once(args.out/"plan.json", _json(identity))
    save_once(args.out/"assignments.csv", csv)
    for n in HISTORIES:
        out = args.out/f"radar{n}"/"prepared"
        for split in SPLITS:
            (out/split).mkdir(exist_ok=True, parents=True)
        save_once(out/"views.json", _json(splits))
    return splits, identity


def supports(points, coverage):
    """Threshold the sixth distinct radar voxel distance, before conditioner filtering."""
    sites = raw.fault_only_coordinates(coverage, {"kind":"full_scan"}).numpy()
    recent = latest_five(points)
    masks = {}
    for n, cloud in ((20,points), (5,recent)):
        # Five-sweep support is necessarily inside twenty-sweep support.
        centers = raw.unique_radar_voxel_centers(cloud[:, :3])
        xyz = raw.LOW + (sites[:, ::-1] + .5)*raw.VOXEL
        dist = cKDTree(centers).query(xyz, k=[MINIMUM], distance_upper_bound=WIDE+1e-9)[0][:,0]
        for tag, radius in (("wide", WIDE), ("narrow", RADIUS)):
            m = np.zeros(SHAPE, bool)
            m[tuple(sites[dist <= radius+1e-9].T)] = True
            masks[tag+str(n)] = np.packbits(m)
        sites = sites[dist <= WIDE+1e-9]
    require(not np.any(masks["narrow5"] & ~masks["narrow20"]), "Inconsistent radar support")
    return masks


def scene(task):
    data, fog, root, index, rows = task
    split, _, name, _ = rows[0]
    folder = root/"frames"/split
    marker = folder/f"scene-{index}.json"
    features = {n:root/f"radar{n}"/"prepared"/split/f"{index}.npz" for n in HISTORIES}
    if marker.is_file():
        saved = read(marker)
        paths = [folder/(r[1]+".npz") for r in rows] + list(features.values())
        if all(p.is_file() and p.stat().st_size == size for p,size in zip(paths,saved["sizes"],strict=True)):
            return len(rows)
        raise ValueError(f"Incomplete files in committed scene {marker}")
    torch.set_num_threads(1)
    source = radar_source(data, fog, split)
    require(source.dataset.scene_ids[index] == name, f"Scene index mismatch {name}")
    source.load(index, name)
    arrays = {n:defaultdict(list) for n in HISTORIES}
    sizes = []
    for _, fid, scene_name, level in rows:
        require(scene_name == name and level == 4, "Unexpected L4 assignment")
        require(shutil.disk_usage(folder).free > 2*2**30, "Low SSD2 space. Free space and resume.")
        time, side = divmod(int(fid)%10000, 2)
        points = source.history.at(time, raw.RADARS[side], source.shift, raw.ORIENTATIONS[side])
        require(points is not None, f"Incomplete history at {split}/{fid}")
        sample = load_input(fog, split, fid, 4)
        measured = sample["lidar"]
        present = np.zeros(TOTAL, bool)
        present[keys(measured)] = True
        if split == "train":
            clear = load_input(fog, split, fid, 0)["lidar"]
        if split != "test":
            with np.load(fog/"ground_truth"/split/(fid+".npz"), allow_pickle=False) as gt:
                clean = gt["clean"]
                missed = clean[~present[clean]]
                require(np.array_equal(missed, gt["L4_missing"]), f"L4 label mismatch at {fid}")
                lost = GRID.count(missed) > 0
                intact = ~lost & (GRID.count(clean) > 0)
        masks = supports(points, source.coverage[side])
        for n in HISTORIES:
            cloud = latest_five(points) if n == 5 else points
            radar = raw.filter_and_crop(torch.from_numpy(cloud), min_radar_voxels=MINIMUM).numpy() \
                if len(cloud) else cloud
            if n == 20:
                require(np.array_equal(sample["radar"], radar), f"20-sweep mismatch {split}/{fid}")
            else:
                masks["radar5"] = radar
            desc = Radar(GRID, radar)
            desc.persistence *= 20./n
            a = arrays[n]
            a["measured"].append(observe(GRID, measured, desc))
            a["nonempty"].append((bool(len(measured)), bool(len(radar))))
            if split == "train":
                a["reference"].append(observe(GRID, clear, desc))
            if split != "test":
                a["labels"].append(lost)
                a["intact"].append(intact)
        path = folder/(fid+".npz")
        _archive(path, observed=np.packbits(present), **masks)
        sizes.append(path.stat().st_size)
    for n, path in features.items():
        _archive(path, **{k:np.asarray(v) for k,v in arrays[n].items()})
        sizes.append(path.stat().st_size)
    _atomic(marker, _json(dict(sizes=sizes)))
    return 0


def prepare(args):
    torch.set_num_threads(1)
    splits, identity = plan(args)
    tasks = []
    for split, rows in splits.items():
        (args.out/"frames"/split).mkdir(exist_ok=True, parents=True)
        for index, _, indices in blocks(rows):
            tasks.append((args.data,args.fog,args.out,index,[rows[i] for i in indices]))
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        reused = sum(tqdm(pool.map(scene,tasks), total=len(tasks), unit="scene", desc="L4 paired 5/20"))
    print(f"Reused {reused:,} views. Twenty-sweep source matched, L4 paired cache ready.")
    for n in HISTORIES:
        out = args.out/f"radar{n}"/"prepared"
        ready = out/"ready.json"
        spec = dict(identity, radar_sweeps=n)
        if ready.is_file():
            saved = read(ready)
            require(saved["plan"] == spec and all(sha256(out/f)==h for f,h in saved["files"].items()),
                    f"Invalid {n}-sweep preparation")
            print(f"Reusing {n}-sweep L4 XGBoost")
            continue
        print(f"Fitting {n}-sweep XGBoost | L4 observations | clear train-only fold profiles")
        reference = np.empty((len(splits["train"]), GRID.size, 8), "f4")
        nonempty = {}
        for split in ("train", "val"):
            rows = splits[split]
            valid = np.empty((len(rows), 2), bool)
            for index, _, idx in blocks(rows):
                with np.load(out/split/f"{index}.npz", allow_pickle=False) as a:
                    if split == "train":
                        reference[idx] = a["reference"]
                    valid[idx] = a["nonempty"]
            nonempty[split] = {view:[rows[i][1] for i in np.flatnonzero(valid[:,j])]
                               for j,view in enumerate(("faulty","radar"))}
        save_once(out/"nonempty.json", _json(nonempty))
        cutoff = localize(out, splits, args.workers, reference)
        del reference
        files = ("views.json","nonempty.json","train.npy","val.npy","test.npy","models.npz","xgboost.json")
        _atomic(ready, _json(dict(plan=spec, cutoff=cutoff, files={f:sha256(out/f) for f in files})))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("work","fog","data","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--workers",type=int,default=5)
    prepare(p.parse_args())
