"""One immutable maximum-radius correspondence table per frame and split."""
from hashlib import sha256
import json
import time
from zipfile import BadZipFile

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from aura_fog.localization import centers, keys
from vod_a import inputs
from vod_a.release import Scans, fixed, sha, write
from vod_wide.stage import DIMS, EXTENT
from .ops import STEP, SIZE


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def manifest(source, ready, radii):
    return dict(format=1, dataset="VoD", split=sha(source/"assignment.json"),
                fault="CVL_beta_0.200", release=sha(source/"release.json"),
                prepared=sha(source/"prepared/ready.json"), cutoff=ready["cutoff"],
                gate=[5, 6, 1.6], candidates=sha(inputs.__file__),
                builder=sha(__file__), grid=list(DIMS), bounds=list(EXTENT), spacing=list(STEP),
                augmentation="none", filter="unmeasured_all_ground_included",
                radii=list(radii), max_displacement=max(radii))


def correspondence(ids, clean, observed, radii):
    ids = np.asarray(ids, dtype=np.int32)
    if np.isin(ids, observed).any():
        raise ValueError("Measured anchor in offset cache")
    origin = centers(ids)
    k = keys(clean)
    keep = ~np.isin(k, observed)
    xyz = clean[keep]
    unique, inv, counts = np.unique(k[keep], return_inverse=True, return_counts=True)
    occupied = np.isin(ids, unique)
    # cKDTree uses a strict bound. Allow float32 sensor rounding at exact band edges.
    tol = 2.e-6
    dist, nearest = cKDTree(xyz).query(origin, distance_upper_bound=max(radii)+tol)
    valid = occupied | np.isfinite(dist)
    delta = np.zeros_like(origin, dtype=np.float32)
    hit = valid & ~occupied
    delta[hit] = xyz[nearest[hit]]-origin[hit]
    if occupied.any():
        mean = np.stack([np.bincount(inv, weights=axis) for axis in xyz.T], axis=1)/counts[:, None]
        delta[occupied] = mean[np.searchsorted(unique, ids[occupied])]-origin[occupied]
    band = np.full(len(ids), -1, dtype=np.int8)
    band[occupied] = 0
    band[hit] = 1+np.searchsorted(radii, dist[hit]-tol)
    return dict(ids=ids, delta=delta, band=band, valid=valid, occupied=occupied,
                distance=dist.astype("f4"))


def reband(data, cfg):
    band = data["band"].copy()
    keep = ~data["occupied"] & data["valid"]
    band[keep] = np.searchsorted(cfg.radii, data["distance"][keep]-2.e-6)+1
    band[keep & (data["distance"] > cfg.radius_m+2.e-6)] = -1
    return band


def read_frame(path, stamp, ids):
    with np.load(path, allow_pickle=False) as file:
        data = dict(file)
    if (str(data["stamp"]) != stamp or not np.array_equal(data["ids"], ids)
            or data["delta"].shape != (len(ids), 3)
            or not np.isfinite(data["delta"]).all() or np.isnan(data["distance"]).any()
            or any(data[k].dtype != np.dtype(t) for k,t in (
                ("ids","i4"),("delta","f4"),("distance","f4"),("band","i1"),
                ("valid","?"),("occupied","?")))
            or any(data[k].shape != ids.shape for k in ("band","valid","occupied","distance"))
            or not np.array_equal(data["band"] >= 0, data["valid"])
            or not np.array_equal(data["band"] == 0, data["occupied"])):
        raise ValueError("Incompatible offset cache " + str(path))
    return data


class Labels:
    def __init__(self, vod, folder, split, info, build=False, original=None):
        self.scans = Scans(vod, {})
        self.folder = folder/split
        self.version = digest([split, info])
        self.build = build
        self.radii = info["radii"]
        self.original = original if split == "val" else None

    def __call__(self, row, fid, target, observed):
        gate = inputs.gate_keys(row["fine_zyx"].numpy())
        ids = gate[~np.isin(gate, observed)].astype("i4")
        missing = np.setdiff1d(target, observed)
        path = self.folder/(fid+".npz")
        src = (self.scans.lidar/"velodyne"/(fid+".bin")).stat()
        stamp = digest([self.version, fid, src.st_size, src.st_mtime_ns,
                        sha256(target.tobytes()).hexdigest(), sha256(observed.tobytes()).hexdigest()])
        try:
            data = read_frame(path, stamp, ids)
            rebuilt = False
        except (OSError, KeyError, ValueError, EOFError, BadZipFile):
            if not self.build:
                raise RuntimeError(f"Run cache first, stale or absent {path}")
            inv = np.linalg.inv(inputs.geometry(self.scans, fid))
            clean = inputs.region(self.scans.scan(fid, "clear"), inv)[:, :3]
            if not np.array_equal(np.unique(keys(clean)), target):
                raise ValueError("Stale original occupancy " + fid)
            data = correspondence(ids, clean, observed, self.radii)
            inputs.save_npz(path, stamp=stamp, **data)
            rebuilt = True
        if self.build:
            row["built"] = np.array([rebuilt, path.stat().st_size, len(ids)])
        else:
            row["adaptive"] = dict(**data, missing=missing, measured=observed)
            if self.original is not None:
                with np.load(self.original/(fid+".npz"), allow_pickle=False) as base:
                    zyx = np.argwhere(np.unpackbits(base["support"]).reshape(DIMS[::-1]))
                    row["radar_gate"] = inputs.gate_keys(zyx)


class Build(torch.utils.data.Dataset):
    def __init__(self, dataset):
        self.ds = dataset

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        return self.ds[i]["built"]


def build(vod, source, folder, info, workers, limit=None):
    from vod_a.train import FogRows
    fixed(folder/"config.json", info)
    for split in ("train", "val"):
        start = time.monotonic()
        (folder/split).mkdir(exist_ok=True)
        labels = Labels(vod, folder, split, info, build=True)
        ds = Build(FogRows(source/"prepared", split, include_ground=True, offset_labels=labels))
        total = len(ds)
        if limit:
            ds = torch.utils.data.Subset(ds, range(min(limit, total)))
        stats = np.zeros(3, dtype=np.int64)
        for row in tqdm(DataLoader(ds, batch_size=None, num_workers=workers), desc=split+" offsets"):
            stats += row.numpy()
        result = dict(frames=len(ds), built=int(stats[0]), bytes=int(stats[1]),
                      anchors=int(stats[2]), seconds=time.monotonic()-start,
                      projected_bytes=int(total*stats[1]/len(ds)))
        print(split, result)
        write(folder/(split+(".sample.json" if limit else ".json")), result)


def targets(rows, cfg, device):
    data = [r["adaptive"] for r in rows]
    def pack(k):
        return torch.from_numpy(np.concatenate([d[k].astype("i8")+i*SIZE
                                                 for i, d in enumerate(data)])).to(device)
    return (torch.from_numpy(np.concatenate([d["delta"] for d in data])).to(device),
            torch.from_numpy(np.concatenate([reband(d, cfg) for d in data])).to(device),
            pack("missing"), pack("measured"))
