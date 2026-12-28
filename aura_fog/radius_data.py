"""Cross-fit the FOV selector and cache two nested support bitmaps per view."""
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from functools import lru_cache
import argparse
import io
import multiprocessing
from pathlib import Path
import shutil

import numpy as np
from scipy.spatial import cKDTree
import torch
from tqdm import tqdm

from HDD_Model.ssd_cache import IndexedRows
from .r2_compare import OriginalGate, raw, read, sha256
from .r2_fov import check_scenes
from .r2_metrics import GRID, TOTAL, require
from .fov_localizer import FEATURES, Fusion, features, truth
from vod_fog.cache import _atomic, _json, _sha

RADII = (1.6, 3.2)
CUTOFF = .3573
FOLDS = 5
SEED = 3103
BYTES = TOTAL // 8
SHAPE = tuple(raw.SHAPE)


def source(work, split):
    cache = work/"cache"
    return IndexedRows(cache, work/"ssd_index"/sha256(cache/"manifest.json"), split, "stage2", SEED)


def scene_folds(scenes):
    # Keep every view of each scene in one held-out fold, including both sides.
    names = sorted(set(scenes))
    require(len(names) >= FOLDS, "Expected at least five training scenes")
    return {str(name):i % FOLDS for i,name in enumerate(np.random.default_rng(SEED).permutation(names))}


def predict_oof(rows, scenes, threads, out):
    assignment = scene_folds(scenes.values())
    _atomic(out/"folds.json", _json(assignment))
    data = np.empty((len(rows), GRID.size, len(FEATURES)), np.float32)
    y = np.empty(data.shape[:2], np.bool_)
    fold = np.empty(len(rows), int)
    for i in tqdm(range(len(rows)), desc="FOV cross-fit features", unit="view"):
        row = rows[i]
        fid = int(row["frame_id"])
        fold[i] = assignment[scenes[fid//10000]]
        data[i] = features(row["faulty_xyz"].numpy(), row["filtered_radar"].numpy(), fid % 2)
        y[i] = GRID.count(truth(row)[2]) > 0
    probs = np.full(y.shape, np.nan, np.float32)
    for j in range(FOLDS):
        hold = fold == j
        path = out/f"heldout-{j}.npy"
        if not path.exists():
            print(f"FOV fold {j+1}/{FOLDS}: training on {(~hold).sum():,} views, predicting {hold.sum():,}")
            model = Fusion()
            model.fit_xgboost_only(data[~hold].reshape(-1,len(FEATURES)), y[~hold].ravel(), SEED, threads)
            values = model.booster.inplace_predict(data[hold].reshape(-1,len(FEATURES)))
            save_array(path, values.reshape(-1, GRID.size))
        probs[hold] = np.load(path,allow_pickle=False)
    return probs


def save_array(path, array):
    stream = io.BytesIO()
    np.save(stream, array, allow_pickle=False)
    _atomic(path, stream.getvalue())


def probabilities(split, rows, scenes, threads, out, deploy):
    import xgboost as xgb
    path = out/(split+".npy")
    if not path.is_file():
        if split == "train":
            p = predict_oof(rows, scenes, threads, out)
        else:
            model = xgb.Booster()
            model.load_model(deploy)
            model.set_param(dict(nthread=1, device="cpu"))
            p = np.empty((len(rows), GRID.size), np.float32)
            for i in tqdm(range(len(rows)), desc="FOV probabilities "+split, unit="view"):
                row = rows[i]
                p[i] = model.inplace_predict(features(row["faulty_xyz"].numpy(),
                    row["filtered_radar"].numpy(), int(row["frame_id"])%2))
        save_array(path,p)
    p = np.load(path, mmap_mode="r",allow_pickle=False)
    require(p.shape == (len(rows), GRID.size) and np.isfinite(p).all()
            and p.min() >= 0 and p.max() <= 1, "Invalid fault probabilities")
    return p


def active(p):
    # The original validation cutoff compares floor(p * 10000) with 3573.
    return p.astype(float) >= CUTOFF


# In the cache, bit order is ZYX (the original sparse row order).
XY_TILE = ((np.arange(160)[None,:]//10)*16 + np.arange(160)[:,None]//10).astype(np.int32)


def dual_gate(radar, coverage, probability):
    flags = active(probability)
    z,y,x = np.nonzero(coverage & flags[XY_TILE][None])
    result = np.zeros((2, *SHAPE), bool)
    centres = raw.unique_radar_voxel_centers(radar[:, :3])
    if len(x) and len(centres) >= 6:
        xyz = raw.LOW + (np.column_stack((x,y,z)) + .5)*raw.VOXEL
        d = cKDTree(centres).query(xyz, k=[6], distance_upper_bound=3.2+1e-9)[0][:,0]
        for j,radius in enumerate(RADII):
            result[j,z,y,x] = d <= radius + 1e-9
    return np.packbits(result.reshape(2,-1),axis=1)


@lru_cache(maxsize=1)
def resources(work, data, out, split):
    ds = raw.FZIAURADataset(data, split=split, cache_scenes=False)
    gate = OriginalGate(ds, read(work/"cache/manifest.json")["config"])
    return gate, source(work,split), np.load(out/(split+".npy"), mmap_mode="r",allow_pickle=False)


def cache_scene(task):
    work, data, out, split, ix, scene, indices = task
    path = out/split/f"{ix}.bin"
    meta = path.with_suffix(".json")
    if path.exists() and meta.exists() and path.stat().st_size == len(indices)*2*BYTES:
        info = read(meta)
        if info["scene"] == scene and info["indices"] == indices:
            return info["counts"]
    torch.set_num_threads(1)
    gate, rows, probs = resources(work,data,out,split)
    gate.load(ix,scene)
    counts = np.zeros((2,2),np.int64)
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as stream:
        for i in indices:
            row = rows[i]
            fid = int(row["frame_id"])
            require(fid//10000 == ix, "Scene index mismatch")
            time,side = divmod(fid%10000,2)
            radar = gate.history.at(time, raw.RADARS[side], gate.shift, raw.ORIENTATIONS[side])
            require(radar is not None, f"Missing radar stack {split} {fid}")
            check = raw.filter_and_crop(torch.from_numpy(radar), min_radar_voxels=6)
            require(torch.equal(check, row["filtered_radar"]), f"Rebuilt radar changed at {split} {fid}")
            packed = dual_gate(radar,gate.coverage[side],probs[i])
            stream.write(packed.tobytes())
            sites = np.unpackbits(packed,axis=1).sum(axis=1,dtype=np.int64)
            counts[:,0] += sites
            counts[:,1] += sites == 0
    tmp.replace(path)
    _atomic(meta,_json(dict(scene=scene,indices=indices,counts=counts.tolist())))
    return counts.tolist()


def grouping(rows):
    by_scene = defaultdict(list)
    for i,(_,fid,_,_) in enumerate(rows.records):
        by_scene[int(fid)//10000].append(i)
    return by_scene


def prepare(work, data, out, workers):
    torch.set_num_threads(1)
    cache = work/"cache"
    manifest = read(cache/"manifest.json")
    cfg = manifest["config"]
    require(cfg["lidar_family"]=="aeva" and cfg["source_index"]==sha256(data/"dataset.json")
            and cfg["source_availability"]==sha256(data/"available_data.json"), "AURA dataset mismatch")
    scenes = check_scenes(cache,manifest)
    original = work/"diagnostics/r2-fov-b8b872cbadae"
    deploy = original/"fov_xgb.ubj"
    info = read(original/"validation.json")
    reference = read(original/"test-602d52728bed/settings.json")
    require(info["sha256"] == sha256(deploy) and info["validation"]["iou"]["threshold"] == CUTOFF
            and info["features"] == list(FEATURES) and reference["localizer"] == info
            and reference["config"]["manifest"] == sha256(cache/"manifest.json"),
            "Expected the original FOV XGBoost run with validation cutoff 0.3573")
    splits = {s: source(work,s) for s in raw.SPLITS}
    order = {s:_sha(_json([r[1] for r in rows.records])) for s,rows in splits.items()}
    plan = dict(dataset=sha256(cache/"manifest.json"), xgb=info["sha256"], cutoff=CUTOFF,
                folds=FOLDS, seed=SEED, radii=list(RADII), source=sha256(Path(__file__)), order=order)
    out.mkdir(parents=True,exist_ok=True)
    if (out/"plan.json").exists():
        require(read(out/"plan.json")==plan, "Existing probability cache has a different identity")
    _atomic(out/"plan.json",_json(plan))
    tasks = []
    remaining = 0
    for s, rows in splits.items():
        (out/s).mkdir(exist_ok=True)
        for ix, indices in grouping(rows).items():
            tasks.append((work,data,out,s,ix,scenes[s][ix],indices))
            if not (out/s/f"{ix}.bin").exists():
                remaining += len(indices)*2*BYTES
    print(f"Paired FOV masks | additional {remaining/2**30:.2f} GiB plus checkpoints")
    require(shutil.disk_usage(out).free > remaining + 3*2**30, "Free more SSD2 space before resuming")
    for s,rows in splits.items():
        probabilities(s,rows,scenes[s],workers,out,deploy)
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn")) as pool:
        stats = list(tqdm(pool.map(cache_scene,tasks),total=len(tasks),desc="Both radar radii",unit="scene"))
    for s,rows in splits.items():
        counts = np.sum([a for t,a in zip(tasks,stats) if t[3]==s],axis=0)
        for r,(n,empty) in zip(RADII,counts):
            print(f"{s} {r} m | {n/len(rows):,.0f} sites/view | {empty} empty gates")
    _atomic(out/"ready.json",_json(plan))


@lru_cache(maxsize=48)
def mapped(path):
    return np.memmap(path,dtype=np.uint8,mode="r").reshape(-1,2,BYTES)


class RadiusRows(torch.utils.data.Dataset):
    def __init__(self, work, out, split, radius):
        self.rows = source(work, split)
        self.split, self.arm = split, RADII.index(radius)
        self.p = np.load(out/(split+".npy"),mmap_mode="r",allow_pickle=False)
        self.address = [None]*len(self.rows)
        for ix, indices in grouping(self.rows).items():
            path = out/split/f"{ix}.bin"
            require(read(path.with_suffix(".json"))["indices"]==indices, "Gate index mismatch")
            for j,i in enumerate(indices):
                self.address[i] = path,j

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,i):
        row = self.rows[i]
        path,j = self.address[i]
        pair = mapped(path)[j]
        wide = np.flatnonzero(np.unpackbits(pair[1]))
        row["wide_size"] = len(wide)
        if self.arm == 0:
            order = np.flatnonzero(np.unpackbits(pair[0])[wide])
            row["noise_index"] = torch.from_numpy(order.astype(np.int32))
            flat = wide[order]
        else:
            flat = wide
        z,rem = np.divmod(flat,160*160)
        y,x = np.divmod(rem,160)
        if self.split != "train":
            row["reference_gate"] = row["fine_zyx"]
        row["fine_zyx"] = torch.from_numpy(np.column_stack((z,y,x)).astype(np.int32))
        row["fault_p"] = torch.from_numpy(self.p[i,XY_TILE[y,x]].copy())
        return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("work","data","out"):
        p.add_argument("--"+k,required=True,type=Path)
    p.add_argument("--workers",type=int,default=6)
    args = p.parse_args()
    prepare(args.work,args.data,args.out,args.workers)
