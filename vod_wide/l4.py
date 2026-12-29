"""L4 is benchmark beta 0.200. The earlier train list's index 4 is only 0.030."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm

from aura_fog.r2_metrics import require
from models.radar_lidar_stage2.sparse_geometry import GRID
from vod_a import inputs
from vod_a.release import EVAL, FILES, SEED, TRAIN, fixed, read, sha, splits
from .stage import EXTENT, DIMS, REV

LEVEL, BETA = 4, "0.200"


def assign(original):
    require(EVAL[LEVEL] == BETA, "L4 must read the published 0.200 scans")
    return {**original, **{s:[[fid,LEVEL] for fid,_ in original[s]] for s in ("train","val")}}


def source_digest(out):
    spec = read(out/"run.json")
    digest = sha(Path(spec["reuse_from"])/"cache/manifest.json")
    require(digest == spec["parent_manifest"], "Original cache manifest changed")
    return digest


def frozen(out, name):
    spec = read(out/"run.json")
    path = Path(spec["reuse_from"])/"models/autoencoders"/name/"best.ckpt"
    require(sha(path)==spec["frozen"][name], f"Original checkpoint changed: {path}")
    return path


def verify_encoders(parent):
    result = {}
    manifest = sha(parent/"cache/manifest.json")
    for name in ("clean_lidar","radar_voxel"):
        path = parent/"models/autoencoders"/name/"best.ckpt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. No replacement encoder will be trained.")
        state = torch.load(path, map_location="meta", weights_only=True)
        meta = state["identity"]
        require(meta["manifest_sha256"]==manifest and meta["seed"]==SEED,
                f"Wrong data or seed for {path}")
        if name=="clean_lidar":
            require(state["grid"]==asdict(GRID) and state["model"]==dict(width=64,levels=0),
                    "Incompatible clean LiDAR decoder")
        else:
            require(meta["fine_grid"] and meta["encoder_width"]==256 and meta["stage2_cropped_radar"],
                    "Expected the wide-grid radar encoder")
        result[name] = sha(path)
        print(f"Reuse {name} | epoch {state['epoch']} | {path}")
    return result


def setup(vod, parent, out, sweeps):
    from .run import BUFFER, paired, grid_check
    grid_check()
    require(parent.resolve()!=out.resolve(), "Use a separate L4 folder")
    ids = splits(vod)
    source = read(parent/"run.json")
    previous = read(parent/"assignment.json")
    require(read(parent/"ids.json")==ids and previous==paired(ids["train"]) and
            source["assignments"]==sha(parent/"assignment.json") and source["sweeps"]==sweeps and
            source["geometry"]==list(EXTENT) and source["voxels"]==list(DIMS)
            and source["model"]==REV and source["beta"]==list(TRAIN) and source["seed"]==SEED,
            "The original wide run has a different split, radar history, model or grid")
    cache = read(parent/"cache/manifest.json")
    plan = read(parent/"prepared/ready.json")["plan"]
    require(cache["plan"]==sha(parent/"run.json") and
            cache["ready"]==sha(parent/"prepared/ready.json") and plan["source"]==str(vod)
            and plan["radar_frames"]==sweeps and plan["support"]==[6,1.6] and plan["buffer"]==BUFFER
            and plan["shape"]==list(DIMS[::-1]) and plan["assignments"]==source["assignments"],
            "Mismatch in prior cache, sweep count, split, or support policy")
    release = read(parent/"release.json")
    require(source["release"]==sha(parent/"release.json"), "Previous release index changed")
    name = "_CVL_beta_"+BETA+".zip"
    archive = Path(release[name])
    require(archive.name==name and archive.stat().st_size==FILES[name][0], "Missing or truncated L4 ZIP")
    weights = verify_encoders(parent)
    split = assign(previous)
    fixed(out/"ids.json", ids)
    fixed(out/"assignment.json", split)
    fixed(out/"release.json",release)
    fixed(out/"run.json", dict(model=REV, geometry=list(EXTENT), voxels=list(DIMS), sweeps=sweeps,
          assignments=sha(out/"assignment.json"), release=sha(out/"release.json"), frozen=weights,
          parent_manifest=sha(parent/"cache/manifest.json"), reuse_from=str(parent), seed=SEED,
          beta=[BETA], eval_beta=list(EVAL), buffer=BUFFER))
    print(f"L4 only, beta {BETA} | {len(split['train'])} train / {len(split['val'])} tuning | "
          f"{len(ids['val'])} official validation at all five levels | {sweeps} sweeps")


def measure(task):
    vod,parent,out,fid,sweeps = task
    name = fid+".npz"
    path = out/"prepared"/name
    if path.exists():
        return
    scans = inputs.source(vod,out)
    with np.load(parent/"prepared"/name,allow_pickle=False) as src:
        observed,x = inputs.measurement(scans.scan(fid,BETA),np.linalg.inv(inputs.geometry(scans,fid)),
                                        src["radar"],sweeps)
        target = src["target"]
        lost = inputs.GRID.count(np.setdiff1d(target, observed, assume_unique=True)) > 0
        inputs.save_npz(path, observed=observed, measured=x, lost=lost, unsupported=not len(src["ng"]),
                        intact=~lost & (inputs.GRID.count(target)>0))


def prepare(vod, parent, out, workers, sweeps):
    from .run import BUFFER
    cache = out/"prepared"
    cache.mkdir(exist_ok=True)
    split = read(out/"assignment.json")
    original = read(parent/"assignment.json")
    require(split==assign(original),"L4 assignments changed")
    plan = dict(assignments=sha(out/"assignment.json"),source=str(vod),reuse_from=str(parent),
                run=sha(out/"run.json"),train_beta=[BETA],radar_frames=sweeps,support=[6,1.6],
                buffer=BUFFER,shape=list(DIMS[::-1]),code=sha(Path(__file__)),inputs=sha(inputs.__file__))
    fixed(cache/"plan.json",plan)
    if (cache/"ready.json").is_file():
        ready = read(cache/"ready.json")
        require(ready["plan"]==plan, "Saved L4 training plan differs")
        for name,digest in ready["files"].items():
            require(sha(cache/name)==digest,"L4 localizer cache changed "+name)
        print("Reusing completed L4 measurements and XGBoost")
        return
    tasks = [(vod,parent,out,fid,sweeps) for s in ("train","val") for fid,_ in split[s]]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for _ in tqdm(pool.map(measure,tasks,chunksize=4),total=len(tasks),desc="L4 observations"):
            pass
    # Rebuild exactly the old healthy profiles, fold by fold. No clear frames
    # enter the L4 training loader, the XGBoost examples or inner validation.
    reference = {}
    for i,(fid,level) in enumerate(original["train"]):
        if level==0:
            with np.load(parent/"prepared"/(fid+".npz"),allow_pickle=False) as data:
                require(np.array_equal(data["observed"],data["target"]), "Invalid reference "+fid)
                reference[i] = data["measured"]
    inputs.localize(cache,split,plan,workers,reference)
