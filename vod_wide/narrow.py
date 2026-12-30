"""VoD beta 0.200 R2 radius ablation. The original L4 experiment is read-only."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
import hashlib
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree
import torch
from tqdm import tqdm

from aura_fog.r2_metrics import require
from aura_fog.run_radius import parameters
from vod_a import inputs, train
from vod_a.release import SEED, Scans, fixed, read, sha, splits
from .review import raw_radar
from .run import grid_check, paired
from .l4 import assign
from .stage import DIMS, EXTENT, REV

RADIUS = 0.8
MINIMUM = 6


def narrow_mask(radar, sites):
    """Subset the 1.6 m sites, counting distinct raw radar cells as in the pinned model."""
    raw = inputs.raw
    centers = raw.unique_radar_voxel_centers(radar[:, :3])
    if len(centers) < MINIMUM or not len(sites):
        return np.zeros(len(sites), bool)
    xyz = raw.LOW + (sites[:, ::-1] + .5) * raw.VOXEL
    d, _ = cKDTree(centers).query(xyz, k=[MINIMUM], distance_upper_bound=RADIUS + 1e-9)
    return d[:, 0] <= RADIUS + 1e-9


def restrict(row, keep):
    """Keep site probabilities and per-frame diffusion noise aligned with the wide arm."""
    n = len(row["fine_zyx"])
    require(keep.dtype == bool and keep.shape == (n,), "Unexpected gate length")
    order = torch.from_numpy(np.flatnonzero(keep))
    row.update(wide_size=n, noise_index=order, fine_zyx=row["fine_zyx"][order],
               fault_p=row["fault_p"][order])


def signature(sites):
    return hashlib.sha256(np.ascontiguousarray(sites, dtype="<i4")).hexdigest()


@dataclass
class Restriction:
    directory: Path
    digest: str
    radius = RADIUS

    def apply(self, row, fid):
        with np.load(self.directory/(fid+".npz"), allow_pickle=False) as rec:
            sites = row["fine_zyx"].numpy()
            require(str(rec["signature"]) == signature(sites), "Different active sites at "+fid)
            keep = np.unpackbits(rec["bits"])[:len(sites)].astype(bool)
        restrict(row, keep)


def geometry_stats(sites, keep, obs, ng):
    lost = np.setdiff1d(ng, obs, assume_unique=True)
    keys = inputs.gate_keys(sites)
    free = ~np.isin(keys, obs, assume_unique=True)
    positive = free & np.isin(keys, lost, assume_unique=True)
    return dict(views=1, missing=len(lost), wide=int(free.sum()), wide_ng=int(positive.sum()),
                narrow=int((free & keep).sum()), narrow_ng=int((positive & keep).sum()),
                empty=int(not (free & keep).any()))


def build_one(task, *, vod, source, folder, n, cutoff):
    fid, prob = task
    dest = folder/(fid+".npz")
    if dest.exists():
        with np.load(dest, allow_pickle=False) as item:
            return {k:int(item[k]) for k in ("views","missing","wide","wide_ng","narrow","narrow_ng","empty")}
    scans = inputs.source(vod, source)
    t = inputs.geometry(scans, fid)
    radar = raw_radar(scans, fid, n, t)
    require(np.isin(radar[:, 6], np.arange(1-n, 1)).all(), "Unexpected radar history "+fid)
    parent = read(source/"run.json")["reuse_from"]
    with inputs.sample(source/"prepared", fid, parent) as data:
        filtered = (inputs.raw.filter_and_crop(torch.from_numpy(radar), min_radar_voxels=MINIMUM).numpy()
                    if len(radar) >= MINIMUM else radar[:0])
        require(np.array_equal(filtered, data["radar"]), "Different radar conditioning at "+fid)
        support = np.argwhere(np.unpackbits(data["support"]).reshape(DIMS[::-1])).astype(np.int32)
        row = inputs.select_sites(data["observed"], support, prob, cutoff)
        sites = row["fine_zyx"].numpy()
        keep = narrow_mask(radar, sites)
        counts = geometry_stats(sites, keep, data["observed"], data["ng"])
    inputs.save_npz(dest, signature=signature(sites), bits=np.packbits(keep), **counts)
    return counts


def verified_source(vod, source, out, n):
    grid_check()
    require(n in (5,20) and inputs.raw.MIN_VOXELS == 6 and inputs.raw.RADIUS == 1.6,
            "Expected 5 or 20 sweeps and the original 6/1.6 support")
    cfg = read(source/"run.json")
    cache = source/"prepared"
    ready = read(cache/"ready.json")
    plan = ready["plan"]
    ids = splits(vod)
    assignment = read(source/"assignment.json")
    require(cfg["model"] == REV and cfg["sweeps"] == plan["radar_frames"] == n
            and cfg["geometry"] == list(EXTENT) and cfg["voxels"] == list(DIMS)
            and cfg["beta"] == plan["train_beta"] == ["0.200"] and cfg["seed"] == SEED
            and plan["support"] == [6,1.6] and plan["source"] == str(vod)
            and plan["reuse_from"] == cfg["reuse_from"] and plan["inputs"] == sha(inputs.__file__)
            and plan["run"] == sha(source/"run.json") and cfg["release"] == sha(source/"release.json")
            and read(source/"ids.json") == ids and assignment == assign(paired(ids["train"]))
            and plan["assignments"] == cfg["assignments"] == sha(source/"assignment.json"),
            "Original L4 plan, source or split changed")
    for name, digest in ready["files"].items():
        require(sha(cache/name)==digest, "Changed XGBoost file "+name)
    for name in ("ids.json","release.json"):
        fixed(out/name, read(source/name))
    return ready, assignment


def verify(vod, source, out, n):
    ready, assignment = verified_source(vod, source, out, n)
    cache = source/"prepared"
    fixed(out/"experiment.json", dict(original=str(source), ready=sha(cache/"ready.json"),
          support=[MINIMUM, RADIUS], conditioning_support=[6,1.6], radar_frames=n,
          source=sha(__file__), trainer=sha(train.__file__)))
    return ready, assignment


def prepare(vod, source, out, n, workers):
    ready, assignment = verify(vod, source, out, n)
    folder = out/"gates"
    folder.mkdir(exist_ok=True)
    report = {}
    for split in ("train", "val"):
        p = np.load(source/"prepared"/(split+".npy"), allow_pickle=False)
        require(len(p)==len(assignment[split]) and np.isfinite(p).all(), "Bad localization cache")
        todo = [(fid,prob) for (fid,_),prob in zip(assignment[split],p)
                if fid not in ready["unsupported"]]
        fn = partial(build_one, vod=vod, source=source, folder=folder, n=n, cutoff=ready["cutoff"])
        total = Counter()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for c in tqdm(pool.map(fn, todo, chunksize=4), total=len(todo), desc=f"Radar {n} | {split}"):
                total.update(c)
        require(total["narrow_ng"] > 0 and total["views"]==len(todo), "No supervision or incomplete gate")
        report[split] = dict(total)
        for label, key in (("1.6", "wide"),("0.8", "narrow")):
            pos = total[key+"_ng"]
            print(f"{split} {label} m | eligible {total[key]:,} | NG density {pos/total[key]:.3%} "
                  f"| NG coverage {pos/total['missing']:.2%}")
        print(f"0.8 m empty eligible gates {total['empty']}/{len(todo)}")
    fixed(folder/"summary.json", report)


def settings(source):
    args = parameters(source)
    args.encoders = source/"models/autoencoders"
    return args


def main():
    phase, n = sys.argv[1], int(sys.argv[2])
    vod, original, new = (Path(os.environ[k]) for k in ("VOD","L4_SOURCE","WIDE"))
    source, out = original/f"radar{n}", new/f"radar{n}"
    require(source.resolve()!=out.resolve(), "Use a separate radius folder")
    torch.set_num_threads(1)
    if phase=="prepare":
        prepare(vod, source, out, n, int(os.getenv("GATE_WORKERS","4")))
        return
    verify(vod, source, out, n)
    restriction = Restriction(out/"gates", sha(out/"experiment.json"))
    require((out/"gates/summary.json").is_file(), "Prepare both gate splits first")
    if phase=="train":
        train.main(SimpleNamespace(work=source, cache=source/"prepared", out=out/"r2",
            settings=settings(source), workers=int(os.getenv("TRAIN_WORKERS","2")),
            sites=int(os.getenv("SITE_BUDGET","90000")), val_batch=1, restriction=restriction))
    elif phase=="evaluate":
        from .narrow_eval import evaluate
        evaluate(vod, source, out, n, settings(source), restriction.digest)
    else:
        raise ValueError(phase)


if __name__ == "__main__":
    main()
