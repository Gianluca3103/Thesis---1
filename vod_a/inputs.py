"""Inputs and train-only targets for the VoD R2 experiment."""
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm
from aura_fog.localization import Healthy, Fusion, Radar, observe, centers, keys
from aura_fog.r2_compare import raw, gate_keys
from aura_fog.r2_metrics import GRID, TOTAL, require
from aura_fog.experiment_b_data import tile_cutoff, SCALE
from aura_fog.radius_data import save_array
from vod_fog.cache import camera_from_sensor, MINIMUM, MAXIMUM
from .release import SEED, TRAIN, Scans, read, write, fixed, sha, read_cloud


def in_fov(xyz, inv):
    r = xyz[:, :3] @ inv[:2, :3].T + inv[:2, 3]
    return (r[:,0] > 0) & (np.abs(r[:,1]) <= np.tan(np.deg2rad(70))*r[:,0])


def region(scan, inv):
    ok = np.all((scan[:,:3]>=MINIMUM) & (scan[:,:3]<MAXIMUM), axis=1)
    sub = scan[ok]
    return sub[in_fov(sub, inv)]


@lru_cache(maxsize=4)
def coverage(matrix):
    xyz = centers(np.arange(TOTAL))
    return np.ascontiguousarray(in_fov(xyz, np.array(matrix).reshape(4,4)).reshape(raw.SHAPE[::-1]).T)


def geometry(scans, fid):
    l = camera_from_sensor((scans.lidar/"calib"/(fid+".txt")).read_bytes())
    r = camera_from_sensor((scans.rc/(fid+".txt")).read_bytes())
    return np.linalg.solve(l,r)


def radar_dir(scans, sweeps):
    if sweeps == 5:
        return scans.radar / "velodyne"
    if sweeps == 20:
        return scans.vod / "radar_20frames_verified_doppler_radial/training/velodyne"
    raise ValueError(f"Unknown radar history {sweeps}")


def support(scans, fid, transform, sweeps=5):
    radar = read_cloud(radar_dir(scans, sweeps)/(fid+".bin"), 7)
    radar[:,:3] = radar[:,:3] @ transform[:3,:3].T + transform[:3,3]
    if not np.isin(radar[:,6], np.arange(1-sweeps,1)).all():
        raise ValueError(f"{fid} expected up to {sweeps} stacked scans with ages {1-sweeps}..0")
    if tuple(raw.SHAPE) == (20, 256, 256):
        # Also restrict the support search, whose default Z halo spans +/-8 m.
        radar = radar[((radar[:,:3]>=MINIMUM) & (radar[:,:3]<MAXIMUM)).all(1)]
    if len(radar)<6:
        return radar[:0], np.empty((0,3), dtype=np.int32)
    filtered = raw.filter_and_crop(torch.from_numpy(radar), min_radar_voxels=6).numpy()
    if not len(filtered):
        return filtered, np.empty((0,3), dtype=np.int32)
    mask = coverage(tuple(np.linalg.inv(transform).ravel()))
    return filtered, raw.gate_coordinates(radar, {"kind":"full_scan"}, mask).astype(np.int32)


def measurement(scan, inv, radar, sweeps=5):
    lidar = region(scan, inv)
    desc = Radar(GRID, radar)
    desc.persistence *= 20. / sweeps  # Distinct sweep count / history length in place of the AURA denominator of 20.
    return np.unique(keys(lidar)), observe(GRID, lidar, desc)


def labels(clean, inv, fid):
    xyz = region(clean, inv)[:,:3]
    ground = raw.clean_ground_mask(xyz, seed=SEED+int(fid))
    if ground is None:
        return np.unique(keys(xyz)), np.empty(0,dtype=np.int32)
    return np.unique(keys(xyz)), np.unique(keys(xyz[~ground]))


def select_sites(observed, sites, probabilities, cutoff):
    observed = np.asarray(observed,dtype=np.int32)
    p = probabilities[GRID.tile(gate_keys(sites))]
    active = np.floor(p.astype(float)*SCALE) >= cutoff
    if not len(observed):
        active[:] = False
    return dict(faulty_xyz=torch.from_numpy(centers(observed).astype("f4")), fine_zyx=torch.from_numpy(sites[active]),
                fault_p=torch.from_numpy(p[active]))


def save_npz(path, **values):
    part = path.with_suffix(".part")
    with part.open("wb") as file:
        np.savez(file, **values)
    part.replace(path)


@lru_cache(maxsize=1)
def source(vod, out):
    torch.set_num_threads(1)
    return Scans(vod, read(out/"release.json"))


def one(task):
    vod, out, fid, level, sweeps = task
    path = out/"prepared"/(fid+".npz")
    if path.exists():
        return
    scans = source(vod, out)
    transform = geometry(scans, fid)
    inv = np.linalg.inv(transform)
    radar, sites = support(scans, fid, transform, sweeps)
    clean = scans.scan(fid, "clear")
    observed, x = measurement(scans.scan(fid, TRAIN[level]) if level else clean, inv, radar, sweeps)
    target, ng = labels(clean, inv, fid)
    lost = GRID.count(np.setdiff1d(target, observed, assume_unique=True)) > 0
    mask = np.zeros(raw.SHAPE, bool)
    mask[tuple(sites.T)] = True
    save_npz(path, observed=observed, support=np.packbits(mask), radar=radar, target=target, ng=ng,
             measured=x, lost=lost, intact=~lost & (GRID.count(target)>0))


@contextmanager
def sample(cache, fid, parent=None):
    """Read L4 observations over immutable clean and radar arrays from the same frame."""
    name = fid+".npz"
    with np.load(cache/name, allow_pickle=False) as data:
        if parent is None:
            yield data
        else:
            with np.load(Path(parent)/"prepared"/name, allow_pickle=False) as original:
                yield dict(observed=data["observed"], target=original["target"], ng=original["ng"],
                           radar=original["radar"], support=original["support"])


def matrix(cache, rows):
    x, y, intact, unsupported = [], [], [], []
    for fid, _ in rows:
        with np.load(cache/(fid+".npz"), allow_pickle=False) as data:
            bad = bool(data["unsupported"]) if "unsupported" in data else not len(data["ng"])
            if bad:
                unsupported.append(fid)
            x.append(data["measured"])
            y.append(data["lost"])
            intact.append(data["intact"])
    return np.stack(x), np.stack(y), np.stack(intact), unsupported


def fit(rows, x, y, idx, workers, reference=None):
    healthy = Healthy(GRID)
    for i in idx:
        # In L4-only training, reuse the earlier clear calibration observations
        # only for this fold's fit IDs. They never become classifier examples.
        if reference is not None:
            if i in reference:
                healthy.update(0, reference[i])
        elif rows[i][1] == 0:
            healthy.update(0, x[i])
    # VoD is front only. Populate the unused profile slot for the shared codec.
    for a in (healthy.n, healthy.profiles, healthy.count, healthy.total):
        a[1] = a[0]
    healthy.finish()
    booster = Fusion()
    booster.fit_xgboost_only(np.concatenate([healthy.features(0, x[i]) for i in idx]),
                             y[idx].ravel(), SEED, workers)
    return healthy, booster


def predict(healthy, booster, x):
    inputs = np.concatenate([healthy.features(0, a) for a in x])
    return booster.booster.inplace_predict(np.ascontiguousarray(inputs)).reshape(len(x),GRID.size)


def fold_indices(rows, buffer=4):
    f = np.array([int(fid) for fid,_ in rows])
    blocks = np.unique(f//100)
    for hold in np.array_split(np.random.default_rng(SEED).permutation(blocks),5):
        val = np.isin(f//100, hold)
        near = np.unique((f[val,None]+np.arange(-buffer,buffer+1)).ravel())
        yield np.flatnonzero(~np.isin(f, near)), np.flatnonzero(val)


def prepare(vod, out, workers, sweeps=5, buffer=4):
    cache = out/"prepared"
    cache.mkdir(exist_ok=True)
    split = read(out/"assignment.json")
    plan = dict(assignments=sha(out/"assignment.json"), source=str(vod), train_beta=list(TRAIN[1:]),
                code=sha(Path(__file__)), radar_frames=sweeps, support=[6,1.6],
                buffer=buffer, shape=list(raw.SHAPE), radar=str(radar_dir(Scans(vod, {}),sweeps)))
    fixed(cache/"plan.json", plan)
    if (cache/"ready.json").is_file():
        for name,digest in read(cache/"ready.json")["files"].items():
            require(sha(cache/name)==digest, "Localizer cache changed "+name)
        print("Using completed VoD XGBoost and R2 input cache")
        return
    tasks = [(vod,out,fid,level,sweeps) for key in ("train","val") for fid,level in split[key]]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for _ in tqdm(pool.map(one, tasks, chunksize=4),total=len(tasks),desc="VoD support and fog"):
            pass
    localize(cache, split, plan, workers)


def localize(cache, split, plan, workers, reference=None):
    train = split["train"]
    buffer = plan["buffer"]
    x,y,_,skip = matrix(cache,train)
    p = np.full(y.shape,np.nan,"f4")
    for j,(idx, hold) in enumerate(fold_indices(train, buffer)):
        print(f"XGBoost {j+1}/5 | fitting {len(idx)}, predicting {len(hold)} held-out frames")
        p[hold] = predict(*fit(train,x,y,idx,workers,reference), x[hold])
    require(np.isfinite(p).all(), "Incomplete cross-fitted predictions")
    save_array(cache/"train.npy",p)
    print("Final train-only XGBoost")
    healthy, m = fit(train, x,y,np.arange(len(train)),workers,reference)
    m.save(cache,healthy)
    x,y,intact,skip_val = matrix(cache,split["val"])
    print("Frames without non-ground supervision, excluded from R2 fitting/tuning",len(skip),len(skip_val))
    p = predict(healthy,m,x)
    require(np.isfinite(p).all(), "Invalid tuning scores")
    if reference is not None and not intact.any():
        # Dense fog can leave no intact columns. Only the unrestricted IoU
        # cutoff is used here, so there is no healthy-area budget to estimate.
        require(y.any(), "Tuning set has no fog-affected tiles")
        bins = np.floor(p.astype(float)*SCALE).astype(int)
        tp, fp = [np.bincount(bins[m], minlength=SCALE+2)[::-1].cumsum()[::-1] for m in (y,~y)]
        iou = tp[1:]/(tp[0]+fp[1:])
        cutoff = int(np.flatnonzero(iou==iou.max())[-1])+1
    else:
        cutoff = int(tile_cutoff(p,y,intact))
    save_array(cache/"val.npy",p)
    print(f"Inner tuning XGBoost threshold {cutoff/SCALE:.4f}")
    files = ("models.npz","xgboost.json","train.npy","val.npy")
    write(cache/"ready.json",dict(cutoff=cutoff, plan=plan, unsupported=skip+skip_val, files={f:sha(cache/f) for f in files}))


if __name__=="__main__":
    prepare(Path(os.environ["VOD"]), Path(os.environ["OUT"]), int(os.getenv("GATE_WORKERS","4")))
