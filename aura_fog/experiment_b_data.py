"""AEVA Experiment B. One permanent fog condition per scene timestamp, including both sides."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import io
import multiprocessing
from pathlib import Path
import shutil

import numpy as np
import torch
from tqdm import tqdm

from vod_fog import ALPHAS
from vod_fog.cache import _atomic, _json, _sha
from . import load_input
from .evaluate_localization import SCALE, select
from .localization import FEATURES, Fusion, Healthy, Radar, keys, observe
from .localization_data import schedule
from .r2_compare import OriginalGate, gate_keys, raw, read, sha256
from .r2_metrics import GRID, TOTAL, require
from .radius_data import BYTES, FOLDS, SEED, SHAPE, save_array, scene_folds

SPLITS = ("train", "val", "test")


def assign(views, seed):
    """Shuffle timestamps within scenes. Distribute pairs first, then balance singletons."""
    rng = np.random.default_rng(seed)
    timestamps = defaultdict(list)
    seen = set()
    scene_ids = {}
    for split, fid, scene in views:
        require(scene_ids.setdefault(int(fid)//10000, scene) == scene, "Conflicting scene IDs")
        require((split, int(fid)) not in seen, f"Duplicate view {split}/{fid}")
        seen.add((split, int(fid)))
        timestamps[scene, int(fid)//2].append((split, fid, scene))
    require(len({v[0] for v in views}) == 1, "Assign each split separately")
    counts = [0]*5
    output = []
    for size in (2, 1):
        by_scene = defaultdict(list)
        for key in sorted(timestamps):
            if len(timestamps[key]) == size:
                by_scene[key[0]].append(key)
        for group in by_scene.values():
            rng.shuffle(group)
            for key in group:
                level = int(min(rng.permutation(5), key=counts.__getitem__))
                counts[level] += size
                output.extend((*v, level) for v in timestamps[key])
    require(len(output) == len(views) and max(counts)-min(counts) <= 2, "Unbalanced assignment")
    return sorted(output, key=lambda x: int(x[1]))


def assignment_csv(splits):
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(("split", "scene", "timestamp_index", "frame", "side", "level", "alpha"))
    for name in SPLITS:
        for split, fid, scene, level in splits[name]:
            writer.writerow((split, scene, int(fid)%10000//2, fid, ("front","rear")[int(fid)%2],
                             level, ALPHAS[level]))
    return buf.getvalue().encode()


def save_once(path, data):
    if path.exists():
        require(path.read_bytes() == data, f"Cannot change the saved experiment at {path}")
    else:
        _atomic(path, data)


def plan(args):
    views, cfg_hash = schedule(args.fog, False)
    cfg = read(args.fog / "config.json")
    require(cfg["manifest_sha256"] == sha256(args.work/"cache/manifest.json")
            and cfg["config"]["source_index"] == sha256(args.data/"dataset.json")
            and cfg["config"]["source_availability"] == sha256(args.data/"available_data.json")
            and cfg["alpha"] == list(ALPHAS), "Fog cache, radar or encoder dataset mismatch")
    manifest = read(args.work/"cache/manifest.json")
    splits = {s: assign(views[s], SEED+i) for i,s in enumerate(SPLITS)}
    for s, rows in splits.items():
        require(len(rows) == sum(t["count"] for t in manifest["splits"][s]),
                f"Fog cache does not contain every {s} view")
        counts = np.bincount([v[3] for v in rows], minlength=5)
        require(counts.min() > 0, f"Too few timestamp groups for all levels in {s}")
        print(f"{s} | {len(rows):,} unique views | L0..L4 {counts.tolist()}")
    csv_bytes = assignment_csv(splits)
    identity = dict(seed=SEED, dataset=cfg_hash, assignments=_sha(csv_bytes), folds=FOLDS,
                    radar_sweeps=20, radius_m=1.6, min_voxels=6, alpha=list(ALPHAS),
                    code={k:sha256(Path(__file__).with_name(k+".py")) for k in
                          ("experiment_b_data","localization","localization_data","evaluate_localization",
                           "r2_compare","radius_data")})
    args.out.mkdir(exist_ok=True, parents=True)
    save_once(args.out/"plan.json", _json(identity))
    save_once(args.out/"assignments.csv", csv_bytes)
    save_once(args.out/"views.json", _json(splits))
    print("Fixed assignment", args.out/"assignments.csv")
    return splits, identity


def blocks(rows):
    by_scene = defaultdict(list)
    for i, (_,fid,scene,_) in enumerate(rows):
        by_scene[(int(fid)//10000, scene)].append(i)
    for (idx, scene), indices in by_scene.items():
        yield idx, scene, indices


@lru_cache(maxsize=1)
def radar_source(data, fog, split):
    dataset = raw.FZIAURADataset(data, split=split, cache_scenes=False)
    return OriginalGate(dataset, read(fog/"config.json")["config"])


def prepare_scene(task):
    """Persist only measured occupancy and full 1.6 m radar support, before localization."""
    data, fog, dest, rows = task
    split = rows[0][0]
    masks = dest.with_suffix(".bin")
    feature = dest.with_suffix(".npz")
    if (masks.exists() and masks.stat().st_size == 2*BYTES*len(rows) and feature.exists()):
        return len(rows)
    torch.set_num_threads(1)
    gate = radar_source(data, fog, split)
    measurements, labels, intact = [], [], []
    part = masks.with_suffix(".part")
    with part.open("wb") as stream:
        for _,fid,scene,level in rows:
            sample = load_input(fog, split, fid, level)
            lidar, radar = sample["lidar"], sample["radar"]
            sites = gate(scene, fid, radar)
            present = np.zeros(TOTAL, bool)
            present[keys(lidar)] = True
            support = np.zeros(SHAPE, bool)
            support[tuple(sites.T)] = True
            stream.write(np.packbits(present).tobytes())
            stream.write(np.packbits(support).tobytes())
            measurements.append(observe(GRID, lidar, Radar(GRID, radar)))
            # The held-out test labels are first read by final scoring.
            if split != "test":
                with np.load(fog/"ground_truth"/split/(fid+".npz"), allow_pickle=False) as gt:
                    clean = gt["clean"]
                    missed = clean[~present[clean]]
                    require(np.array_equal(missed, gt[f"L{level}_missing"]), f"Bad target {fid}")
                    lost = GRID.count(missed) > 0
                    labels.append(lost)
                    intact.append(~lost & (GRID.count(clean) > 0))
    stream_data = io.BytesIO()
    np.savez(stream_data, measured=measurements, labels=labels, intact=intact)
    _atomic(feature, stream_data.getvalue())
    part.replace(masks)
    return 0


def measurements(out, split, rows):
    x = np.empty((len(rows), GRID.size, 8), "f4")
    y = np.zeros(x.shape[:2], bool)
    intact = np.zeros_like(y)
    for idx, _, indices in blocks(rows):
        with np.load(out/split/f"{idx}.npz", allow_pickle=False) as d:
            x[indices] = d["measured"]
            if split != "test":
                y[indices], intact[indices] = d["labels"], d["intact"]
    return x, y, intact


def features(healthy, rows, x, indices):
    return np.stack([healthy.features(int(rows[i][1])%2, x[i]) for i in indices]).reshape(-1,len(FEATURES))


def fit(rows, x, y, indices, workers, reference=None):
    healthy = Healthy(GRID)
    for i in indices:
        if reference is not None:
            # L4-only training uses the paired clear scans for the fit fold's
            # reference profile only. The classifier still receives L4 inputs.
            healthy.update(int(rows[i][1])%2, reference[i])
        elif rows[i][3] == 0:
            healthy.update(int(rows[i][1])%2, x[i])
    healthy.finish()
    model = Fusion()
    model.fit_xgboost_only(features(healthy, rows, x, indices), y[indices].ravel(), SEED, workers)
    return healthy, model


def predict(healthy, model, rows, x, indices):
    p = model.booster.inplace_predict(features(healthy, rows, x, indices))
    return p.reshape(len(indices), GRID.size)


def tile_cutoff(p, y, intact):
    bins = np.floor(p.astype(float)*SCALE).astype(int).ravel()
    hist = np.zeros((1,5,SCALE+2), np.int64)
    for j, mask in enumerate((y, ~y, intact)):
        hist[0,j] = np.bincount(bins[mask.ravel()], minlength=SCALE+2)
    if intact.any():
        return select(hist)["iou"]
    # In severe fog there need not be any intact occupied tiles. Tile IoU
    # remains defined even though the intact-surface budget metrics do not.
    require(y.any(), "No affected validation tiles")
    tp, fp = hist[0,:2,::-1].cumsum(axis=1)[:,::-1]
    score = tp / (tp[0]+fp)
    return int(np.flatnonzero(score[1:] == score[1:].max())[-1]+1)


def localize(out, splits, workers, reference=None):
    """Fit on assigned levels only, including the clear reference for each fold."""
    train = splits["train"]
    folds = scene_folds(r[2] for r in train)
    save_once(out/"folds.json", _json(folds))
    fold = np.array([folds[r[2]] for r in train])
    x, y, _ = measurements(out, "train", train)
    p = np.full(y.shape,np.nan,"f4")
    for j in range(FOLDS):
        hold, fit_idx = np.flatnonzero(fold==j), np.flatnonzero(fold!=j)
        path = out/f"heldout-{j}.npy"
        if not path.exists():
            print(f"Fog XGBoost fold {j+1}/{FOLDS} | {len(fit_idx)} train, {len(hold)} held out")
            healthy, model = fit(train, x, y, fit_idx, workers, reference)
            save_array(path, predict(healthy, model, train, x, hold))
        p[hold] = np.load(path,allow_pickle=False)
    require(np.isfinite(p).all(), "Incomplete cross-fitted predictions")
    save_array(out/"train.npy",p)
    print("Fitting fog XGBoost on all assigned training views")
    healthy, model = fit(train, x, y, np.arange(len(train)), workers, reference)
    model.save(out, healthy)
    for split in ("val","test"):
        rows = splits[split]
        z, labels, intact = measurements(out, split, rows)
        p = predict(healthy, model, rows, z, np.arange(len(rows)))
        require(np.isfinite(p).all(), "Invalid fog probabilities")
        save_array(out/(split+".npy"),p)
        if split == "val":
            cutoff = tile_cutoff(p, labels, intact)
            print(f"Validation tile IoU cutoff {cutoff/SCALE:.4f}")
    return cutoff


def prepare(args):
    torch.set_num_threads(1)
    splits, identity = plan(args)
    out = args.out
    tasks = []
    remaining = 0
    for s,rows in splits.items():
        (out/s).mkdir(exist_ok=True)
        for idx,scene,indices in blocks(rows):
            dest = out/s/str(idx)
            tasks.append((args.data,args.fog,dest,[rows[i] for i in indices]))
            path = dest.with_suffix(".bin")
            if not path.exists() or path.stat().st_size != len(indices)*2*BYTES:
                remaining += len(indices)*2*BYTES
    ready = out/"ready.json"
    if ready.is_file():
        saved = read(ready)
        require(saved["plan"] == identity and remaining == 0, "Inconsistent prepared fog cache")
        for name,digest in saved["files"].items():
            require(sha256(out/name)==digest, f"Experiment B file changed: {name}")
        print("Reusing the fixed fog cache, probabilities and 1.6 m support")
        return
    print(f"New masks {remaining/2**30:.2f} GiB + features and checkpoints on SSD2")
    require(shutil.disk_usage(out).free > remaining+3*2**30, "Free more SSD2 space and resume")
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context("spawn")) as pool:
        reused = sum(tqdm(pool.map(prepare_scene,tasks),total=len(tasks),desc="Fixed fog and radar",unit="scene"))
    print(f"{reused:,} views reused")
    cutoff = localize(out, splits, args.workers)
    files = ("views.json","assignments.csv","train.npy","val.npy","test.npy","models.npz","xgboost.json")
    files += tuple(str(dest.with_suffix(".bin").relative_to(out)) for _,_,dest,_ in tasks)
    _atomic(ready,_json(dict(plan=identity, cutoff=cutoff, files={f:sha256(out/f) for f in files})))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("work","fog","data","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--workers",type=int,default=6)
    prepare(p.parse_args())
