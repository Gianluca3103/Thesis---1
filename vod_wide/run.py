"""Run one full-range reconstruction, using only existing VoD archives."""
from collections import Counter, defaultdict
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import torch
from tqdm import tqdm

from aura_fog.r2_metrics import require, TOTAL
from aura_fog.run_radius import parameters
from models.radar_lidar_stage2.fine_grid_latent import FINE_GRID
from models.radar_lidar_crossmodal_v1.radar_voxel_gate import GRID as RADAR_GRID
from vod_a import inputs, train, repair
from vod_a.release import (EVAL, FILES, TRAIN, Scans, assignment, fixed, read,
                           sha, splits, write)
from vod_fog.cache import MINIMUM, MAXIMUM, SHAPE
from .stage import EXTENT, DIMS, REV

BUFFER = 19


def paired(ids):
    # Keep the original frame-level draws. Both arms exclude train windows that
    # could share a radar scan with the 20-sweep inner tuning set.
    a = assignment(ids)
    protected = {int(f)+d for f,_ in a["val"] for d in range(-BUFFER, BUFFER+1)}
    a["train"] = [row for row in a["train"] if int(row[0]) not in protected]
    a["buffer"] = sorted(set(ids)-{f for f,_ in a["train"]+a["val"]})
    return a


def grid_check():
    require(RADAR_GRID == FINE_GRID and tuple(inputs.raw.SHAPE) == FINE_GRID.shape_zyx == DIMS[::-1]
            and tuple(SHAPE) == DIMS and TOTAL == np.prod(DIMS)
            and FINE_GRID.minimum_xyz+FINE_GRID.maximum_xyz == EXTENT
            and np.allclose(np.r_[MINIMUM,MAXIMUM], EXTENT)
            and inputs.GRID.size == 676,
            "Inconsistent geometry. Start with scripts/run_vod_l4dr_range.sh")


def setup(vod, old, out, sweeps):
    grid_check()
    files = read(old/"release.json")
    for name,(size,_) in FILES.items():
        path = Path(files[name])
        if path.name != name or path.stat().st_size != size:
            raise ValueError(f"Original release missing or truncated at {path}")
    ids = splits(vod)
    require(read(old/"ids.json")==ids and read(old/"assignment.json")==assignment(ids["train"]),
            "Original split or severity policy differs")
    plan = paired(ids["train"])
    radar = inputs.radar_dir(Scans(vod, files), sweeps)
    missing = [fid for fid in ids["train"]+ids["val"] if not (radar/(fid+".bin")).is_file()]
    if missing:
        raise FileNotFoundError(f"{radar} missing {len(missing)} stacks, starting with {missing[:3]}")
    if not (out/"prepared/ready.json").is_file() and shutil.disk_usage(out).free < 4*2**30:
        raise OSError("Free at least 4 GiB on SSD1 for this arm, then resume")
    fixed(out/"ids.json", ids)
    fixed(out/"release.json", files)
    fixed(out/"assignment.json", plan)
    fixed(out/"run.json", dict(model=REV, geometry=list(EXTENT), voxels=list(DIMS), sweeps=sweeps,
          radar=str(radar), assignments=sha(out/"assignment.json"), release=sha(out/"release.json"),
          seed=inputs.SEED, beta=list(TRAIN), eval_beta=list(EVAL), buffer=BUFFER))
    print("VoD from scratch | R2 + XGBoost | box", EXTENT, "| XYZ cells", DIMS)
    print("Reconstruction radar", radar, "| detector radar unchanged")
    for key in ("train","val"):
        print("Inner", key, len(plan[key]), dict(Counter(TRAIN[l] for _,l in plan[key])))
    print("Buffer",len(plan["buffer"]),"| held out for scoring",len(ids["val"]))


def audit(out):
    base = out/"prepared"
    ready = read(base/"ready.json")
    path = out/"cache/manifest.json"
    if not path.exists():
        parent = ready.get("plan", {}).get("reuse_from")
        levels = EVAL if parent else TRAIN
        nonempty, counts = {}, {}
        assignment_plan = read(out/"assignment.json")
        for split in ("train","val"):
            valid = nonempty[split] = {k:[] for k in ("observed","target","radar")}
            count = counts[split] = defaultdict(Counter)
            p = np.load(base/(split+".npy"), allow_pickle=False)
            for i,(fid,level) in enumerate(tqdm(assignment_plan[split],desc="Audit "+split)):
                with inputs.sample(base, fid, parent) as data:
                    obs, ng, support = data["observed"],data["ng"],data["support"]
                    for key,a in zip(valid, (obs, data["target"], data["radar"])):
                        if len(a):
                            valid[key].append(fid)
                if fid in ready["unsupported"]:
                    continue
                missing = np.setdiff1d(ng, obs, assume_unique=True)
                b = np.unpackbits(support).reshape(DIMS[::-1]).T
                after_radar = missing[b[np.unravel_index(missing,DIMS)] != 0]
                flagged = np.floor(p[i].astype(float)*inputs.SCALE) >= ready["cutoff"]
                if not len(obs):
                    flagged[:] = False
                gated = after_radar[flagged[inputs.GRID.tile(after_radar)]]
                after_gate = len(gated)
                # Compare the field of view with the previous Cartesian crop.
                xyz = inputs.centers(gated)
                old_box = ((xyz >= (0,-16,-2)) & (xyz < (32,16,2))).all(1)
                for key in ("all", levels[level]):
                    count[key].update(views=1, missing_ng=len(missing), radar_ng=len(after_radar),
                                      gated_ng=after_gate, outside_old_box=int((~old_box).sum()),
                                      positive_views=int(after_gate>0))
            require(all(valid.values()), "Missing encoder data for "+split)
        fixed(path,dict(nonempty=nonempty, counts=counts, ready=sha(base/"ready.json"),
                        plan=sha(out/"run.json")))
    m = read(path)
    require(m["ready"]==sha(base/"ready.json") and m["plan"]==sha(out/"run.json"),
            "Prepared views changed under encoder run")
    for split,groups in m["counts"].items():
        for level,c in groups.items():
            print(f"{split} {level} | missing non-ground {c['missing_ng']:,} -> radar "
                  f"{c['radar_ng']:,} -> XGBoost + radar {c['gated_ng']:,} | "
                  f"outside original box {c['outside_old_box']:,} | "
                  f"positive frames {c['positive_views']:,}/{c['views']:,}")
        require(groups["all"]["gated_ng"]>0,
                f"No positive targets in {split}. See {path} before training.")


def run(phase, sweeps, parent=None):
    vod, old, out = (Path(os.environ[k]) for k in ("VOD","OLD","OUT"))
    if parent is None:
        setup(vod, old, out, sweeps)
    else:
        from . import l4
        l4.setup(vod, parent, out, sweeps)
    workers = int(os.getenv("TRAIN_WORKERS","2"))
    torch.set_num_threads(1)
    if phase=="prepare":
        gate_workers = int(os.getenv("GATE_WORKERS","4"))
        if parent is None:
            inputs.prepare(vod, out, gate_workers, sweeps, BUFFER)
        else:
            l4.prepare(vod,parent,out,gate_workers,sweeps)
        audit(out)
    elif phase=="train":
        audit(out)
        from .pretrain import fit
        fit(out, workers, faulty_only=parent is not None)
        settings = parameters(out)
        settings.encoders = out/"models/autoencoders"
        train.main(SimpleNamespace(work=out, cache=out/"prepared", out=out/"r2",
                   settings=settings, workers=workers, sites=int(os.getenv("SITE_BUDGET","90000")),
                   val_batch=1))
    elif phase=="repair":
        settings = parameters(out)
        settings.encoders = out/"models/autoencoders"
        result = repair.main(out, vod, out, settings=settings)
        if not any(result[level]["added"] for level in EVAL[1:]):
            raise RuntimeError(f"No fog additions for {sweeps} sweeps. Skipping redundant detector scores. "
                               f"Inspect {out}/cache/manifest.json and {out}/r2/results.json")
    else:
        raise ValueError(phase)


if __name__=="__main__":
    run(sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]) if len(sys.argv)>3 else None)
