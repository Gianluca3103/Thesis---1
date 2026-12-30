"""VoD L4 R2. Rebuild the active gate on raw radar, reusing frozen conditioning and XGB."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache, partial
import gc
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree
import torch
from tqdm import tqdm

from aura_fog import experiment_b_eval
from aura_fog.r2_metrics import require
from vod_a import inputs, train
from vod_a.release import fixed, read, sha
from vod_fog.cache import _archive
from .narrow import MINIMUM, settings, verified_source
from .review import raw_radar
from .stage import DIMS

RADIUS = 3.2
SHAPE = DIMS[::-1]
FIELDS = ("views","missing","missing_ng","eligible","covered","covered_ng",
          "original","original_hits","original_ng","empty","sites")


@lru_cache(maxsize=2)
def candidates(matrix):
    """The sensor frustum is fixed by calibration and independent of either radar rule."""
    zyx = np.argwhere(inputs.coverage(matrix)).astype(np.int32)
    return zyx, inputs.GRID.tile(inputs.gate_keys(zyx))


def expand(radar, inv, observed, probabilities, cutoff, *, filtered_count, with_reference=False):
    """Query the full XGB-positive frustum, including cells outside old support."""
    raw = inputs.raw
    centers = raw.unique_radar_voxel_centers(radar[:, :3])
    if not len(observed) or not filtered_count or len(centers)<MINIMUM:
        empty = np.empty((0,3),np.int32)
        return (empty,np.empty(0,bool)) if with_reference else empty
    zyx, tiles = candidates(tuple(inv.ravel()))
    active = np.floor(probabilities.astype(float)*inputs.SCALE) >= cutoff
    sites = zyx[active[tiles]]
    tree = cKDTree(centers)
    keep = np.empty(len(sites), bool)
    reference = np.empty(len(sites), bool) if with_reference else None
    for start in range(0, len(sites), 65536):
        batch = sites[start:start+65536]
        xyz = raw.LOW + (batch[:, ::-1]+.5)*raw.VOXEL
        d = tree.query(xyz, k=[MINIMUM], distance_upper_bound=RADIUS+1e-9)[0]
        keep[start:start+len(batch)] = d[:,0] <= RADIUS+1e-9
        if with_reference:
            reference[start:start+len(batch)] = d[:,0] <= raw.RADIUS+1e-9
    return (sites[keep],reference[keep]) if with_reference else sites[keep]


def stats(obs, target, ng, old, new):
    # All labels are consulted only after fixing both candidate sets.
    present = np.zeros(inputs.TOTAL, bool)
    present[obs] = True
    missed = np.zeros_like(present)
    missed[target] = True
    missed[present] = False
    positive = np.zeros_like(present)
    positive[ng] = True
    positive[present] = False
    before, after = map(inputs.gate_keys, (old, new))
    mask = np.zeros_like(present)
    mask[after] = True
    require(mask[before].all(), "Lost original candidates while expanding support")
    eligible = int((~present[after]).sum())
    return dict(views=1, missing=int(missed.sum()), missing_ng=int(positive.sum()),
                eligible=eligible, covered=int(missed[after].sum()), covered_ng=int(positive[after].sum()),
                original=int((~present[before]).sum()), original_hits=int(missed[before].sum()),
                original_ng=int(positive[before].sum()), empty=int(eligible==0), sites=len(new))


def build_one(task, *, vod, source, folder, n, cutoff, parent):
    fid, prob = task
    dest = folder/(fid+".npz")
    if dest.exists():
        with np.load(dest, allow_pickle=False) as rec:
            counts = dict(zip(FIELDS,map(int,rec["summary"]),strict=True))
            require(int(np.unpackbits(rec["bits"]).sum())==counts["sites"], "Gate count differs "+fid)
            return counts
    require(shutil.disk_usage(folder).free > 2**30, "Low SSD1 space. Free space and resume.")
    scans = inputs.source(vod, source)
    t = inputs.geometry(scans, fid)
    radar = raw_radar(scans, fid, n, t)
    require(np.isin(radar[:,6], np.arange(1-n,1)).all(), "Bad radar history "+fid)
    with inputs.sample(source/"prepared", fid, parent) as data:
        filtered = (inputs.raw.filter_and_crop(torch.from_numpy(radar), min_radar_voxels=MINIMUM).numpy()
                    if len(radar)>=MINIMUM else radar[:0])
        require(np.array_equal(filtered,data["radar"]), "Changed radar conditioning at "+fid)
        obs = data["observed"]
        new = expand(radar, np.linalg.inv(t), obs, prob, cutoff, filtered_count=len(filtered))
        support = np.argwhere(np.unpackbits(data["support"]).reshape(SHAPE)).astype(np.int32)
        old = inputs.select_sites(obs,support,prob,cutoff)["fine_zyx"].numpy()
        counts = stats(obs, data["target"], data["ng"], old, new)
    mask = np.zeros(SHAPE,bool)
    mask[tuple(new.T)] = True
    _archive(dest,bits=np.packbits(mask),summary=np.array([counts[k] for k in FIELDS],np.int64))
    return counts


@dataclass
class Expanded:
    directory: Path
    digest: str
    radius = RADIUS

    def expanded_sites(self, fid):
        with np.load(self.directory/(fid+".npz"),allow_pickle=False) as data:
            return np.argwhere(np.unpackbits(data["bits"]).reshape(SHAPE)).astype(np.int32)


def verify(vod, source, out, n):
    ready, assignment = verified_source(vod, source, out, n)
    fixed(out/"experiment.json",dict(original=str(source), ready=sha(source/"prepared/ready.json"),
          support=[MINIMUM,RADIUS], conditioning_support=[6,1.6], radar_frames=n,
          source=sha(__file__), trainer=sha(train.__file__), evaluation=sha(experiment_b_eval.__file__)))
    return ready, assignment


def prepare(vod, source, out, n, workers):
    ready, assignment = verify(vod,source,out,n)
    folder = out/"gates"
    folder.mkdir(exist_ok=True)
    summary = {}
    for split in ("train","val"):
        p = np.load(source/"prepared"/(split+".npy"),allow_pickle=False)
        require(p.shape==(len(assignment[split]),inputs.GRID.size) and np.isfinite(p).all(),
                "Bad localization cache")
        todo = [(fid,prob) for (fid,_),prob in zip(assignment[split],p) if fid not in ready["unsupported"]]
        fn = partial(build_one, vod=vod, source=source, folder=folder, n=n, cutoff=ready["cutoff"],
                     parent=ready["plan"]["reuse_from"])
        total, peak = Counter(), 0
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for c in tqdm(pool.map(fn,todo,chunksize=4),total=len(todo),desc=f"3.2 m radar{n} {split}"):
                peak = max(peak,c["sites"])
                total.update(c)
        require(total["views"]==len(todo) and total["covered_ng"]>0, "Empty or incomplete split")
        summary[split] = dict(total,peak_sites=peak)
        for tag, num, hits, ng in (("saved 1.6","original","original_hits","original_ng"),
                                   ("new 3.2","eligible","covered","covered_ng")):
            print(f"{split} {tag} m | eligible {total[num]:,} | coverage {total[hits]/total['missing']:.2%}"
                  f" | NG coverage {total[ng]/total['missing_ng']:.2%} | NG density {total[ng]/max(total[num],1):.3%}")
        print(f"Peak {peak:,} sites | {total['empty']}/{len(todo)} empty eligible gates")
    fixed(folder/"summary.json",summary)


def memory_fallback(backward):
    """After the pinned size and checkpoint retries, offload saved tensors for a single-view OOM."""
    def wrapped(rows, model_ae, model, *args, **kwargs):
        if kwargs["microbatch_size"]!=1 or model.k_reuse:
            return backward(rows, model_ae, model, *args, **kwargs)
        try:
            return backward(rows, model_ae, model, *args, **kwargs)
        except torch.cuda.OutOfMemoryError:
            pass
        # The optimizer has not stepped yet. Retry the whole optimizer batch.
        model.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        print("Retrying with saved tensors in CPU RAM, retaining all active sites",rows[0]["frame_id"])
        with torch.autograd.graph.save_on_cpu():
            return backward(rows, model_ae, model, *args, **kwargs)
    return wrapped


def main():
    phase,n = sys.argv[1],int(sys.argv[2])
    vod, original, new = (Path(os.environ[k]) for k in ("VOD","L4_SOURCE","WIDE"))
    source,out = original/f"radar{n}",new/f"radar{n}"
    require(source.resolve()!=out.resolve(),"Use a separate 3.2 m output")
    torch.set_num_threads(1)
    if phase=="prepare":
        prepare(vod,source,out,n,int(os.getenv("GATE_WORKERS","5")))
        return
    verify(vod,source,out,n)
    gate = Expanded(out/"gates",sha(out/"experiment.json"))
    require((out/"gates/summary.json").is_file(),"Prepare both gate splits first")
    if phase=="train":
        with patch.object(train.core, "_backward_batch", memory_fallback(train.core._backward_batch)):
            train.main(SimpleNamespace(work=source, cache=source/"prepared", out=out/"r2",
                settings=settings(source), workers=int(os.getenv("TRAIN_WORKERS","2")),
                sites=int(os.getenv("SITE_BUDGET","90000")), val_batch=1, restriction=gate))
    elif phase=="evaluate":
        from .expanded_eval import evaluate
        evaluate(vod,source,out,n,settings(source),gate.digest)
    else:
        raise ValueError(phase)


if __name__=="__main__":
    main()
