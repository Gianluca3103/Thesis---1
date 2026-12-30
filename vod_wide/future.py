"""Offline clean VoD targets. No radar values, fog labels or network inputs are generated here."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache, partial
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np
from tqdm import tqdm

from models.radar_lidar_stage2.ground_range_geometry import plane_support
from vod_fog.cache import camera_from_sensor, _archive
from vod_a import inputs
from vod_a.release import SEED, Scans, fixed, read_cloud, sha
from aura_fog.r2_metrics import require, write_csv

# TU Delft's detection clips, training partition only. Consecutive IDs can cross clips.
# https://github.com/tudelft-iv/view-of-delft-dataset/blob/main/docs/SENSORS_AND_DATA.md#scenes
TRAIN_CLIPS = ((544,1311), (1312,1802), (1803,2199), (2200,2531), (3277,3574),
               (3610,4047), (4049,4386), (4387,4651), (6759,7542), (8481,8748),
               (8749,9095), (9518,9775), (9776,9930))
HORIZONS = (5,10)


def transform(xyz, matrix):
    return xyz @ matrix[:3,:3].T + matrix[:3,3]


def pose(path, calibration):
    if not path.is_file() or not path.stat().st_size:
        return None
    # VoD's odomToCamera stores T_odom_from_camera despite the field name.
    lines = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    value = next((r["odomToCamera"] for r in lines if "odomToCamera" in r), None)
    if value is None:
        return None
    t = np.array(value, dtype=float).reshape(4,4)
    if not (np.isfinite(t).all() and np.allclose(t[3], [0,0,0,1]) and
            np.allclose(t[:3,:3].T @ t[:3,:3], np.eye(3), atol=1e-4)
            and np.linalg.det(t[:3,:3]) > 0):
        return None
    return t @ calibration


def window(fid, training, poses):
    index = int(fid)
    end = next(b for a,b in TRAIN_CLIPS if a <= index <= b)
    require(fid in training, "Non-training anchor "+fid)
    ids = []
    prev = poses[fid]
    if prev is None:
        return ids,"anchor_pose"
    for age in range(1,11):
        other = f"{index+age:05d}"
        if index+age > end:
            return ids,"clip"
        if other not in training:
            return ids,"split"
        current = poses[other]
        if current is None:
            return ids,"future_pose"
        step = np.linalg.solve(prev,current)
        if np.linalg.norm(step[:3,3]) > 3 or np.trace(step[:3,:3]) < 1+2*np.cos(np.deg2rad(15)):
            return ids,"pose_jump"
        ids.append(other)
        prev = current
    return ids,"complete"


@dataclass
class Box:
    token: tuple
    origin: np.ndarray
    rotation: np.ndarray
    half: np.ndarray

    def inside(self, xyz, margin):
        # Cheap axis-aligned rejection before the oriented test.
        extent = abs(self.rotation) @ (self.half+margin)
        near = np.flatnonzero((abs(xyz[:,0]-self.origin[0]) <= extent[0]) &
                              (abs(xyz[:,1]-self.origin[1]) <= extent[1]))
        local = (xyz[near]-self.origin) @ self.rotation
        return near[(abs(local) <= self.half+margin).all(1)]


def boxes(path, calibration, tracked):
    if not path.is_file():
        return None
    result = []
    for line in path.read_text().splitlines():
        p = line.split()
        if not p or p[0].lower()=="dontcare":
            continue
        h,w,length,x,y,z,ry = map(float,p[8:15])
        require(min(h,w,length)>0 and np.isfinite([h,w,length,x,y,z,ry]).all(),
                "Invalid VoD label "+str(path))
        # Same upright LiDAR convention as the official VoD visualization helpers.
        base = np.linalg.solve(calibration, [x,y,z,1.])[:3]
        yaw = -ry - np.pi/2
        c,s = np.cos(yaw),np.sin(yaw)
        rot = np.array([[c,-s,0],[s,c,0],[0,0,1]])
        token = (p[0],int(p[1])) if tracked and int(p[1])>=0 else None
        result.append(Box(token,base+[0,0,h/2],rot,np.array([length,w,h])/2))
    ids = [b.token[1] for b in result if b.token is not None]
    require(len(ids)==len(set(ids)), "Duplicate track ID. Check VOD_TRACK_DIR at "+str(path))
    return result


def find_tracks(vod, ids):
    explicit = os.environ.get("VOD_TRACK_DIR")
    options = [Path(explicit)] if explicit else []
    if not explicit:
        for folder in (vod, vod.parent, vod.parent.parent):
            options.extend([folder/"label_2_with_track_ids"/"label_2",folder/"label_2_with_track_ids",
                            folder/"label_2", folder/"lidar/training/label_2"])
    for path in options:
        tokens = set()
        for fid in ids[::max(1,len(ids)//30)]:
            label = path/(fid+".txt")
            if label.is_file():
                tokens.update(int(p[1]) for line in label.read_text().splitlines()
                              if (p:=line.split()) and p[0].lower()!="dontcare")
        if len(tokens)>8 and max(tokens)>10:
            return path
    require(not explicit,"VOD_TRACK_DIR must point to the folder containing track-ID .txt files")
    return None


@dataclass
class Frame:
    xyz: np.ndarray
    objects: list
    static: np.ndarray
    moving: list


def partition(xyz, objects):
    if objects is None:
        return Frame(xyz,None,xyz[:0],[])
    occupied = np.zeros(len(xyz),np.int16)
    groups = []
    for obj in objects:
        occupied[obj.inside(xyz,.12)] += 1
        if obj.token is not None:
            groups.append((obj,obj.inside(xyz,0.)))
    moving = [(box,xyz[idx[occupied[idx]==1]]) for box,idx in groups]
    return Frame(xyz,objects,xyz[occupied==0],moving)


@lru_cache(maxsize=14)
def frame(vod, tracks, fid):
    folder = vod/"lidar/training"
    xyz = read_cloud(folder/"velodyne"/(fid+".bin"),4)[:,:3].copy()
    require(len(xyz)>0, "Empty clean scan "+fid)
    calibration = camera_from_sensor((folder/"calib"/(fid+".txt")).read_bytes())
    label = (tracks or folder/"label_2")/(fid+".txt")
    return partition(xyz,boxes(label,calibration,tracks is not None))


def align(future, current, relative, age):
    """Align the background by odometry and matched objects in their box coordinates."""
    static = transform(future.static,relative)
    keep = np.ones(len(static),bool)
    matched = {}
    for box in current.objects:
        keep[box.inside(static,.05)] = False
        if box.token is not None:
            matched[box.token] = box
    pieces = [static[keep]]
    tracked = 0
    for b,points in future.moving:
        anchor = matched.get(b.token)
        if anchor is None or not len(points):
            continue
        if np.linalg.norm(transform(b.origin,relative)-anchor.origin) > 6*age:
            continue
        local = (points-b.origin) @ b.rotation
        local = local[(abs(local)<=anchor.half+.05).all(1)]
        pieces.append(local @ anchor.rotation.T + anchor.origin)
        tracked += len(local)
    return np.concatenate(pieces).astype(np.float32),tracked


def beam(xyz):
    # Approximate angular visibility, only along rays with a measured clean return at t.
    r = np.hypot(xyz[:,0],xyz[:,1])
    az = np.floor((np.degrees(np.arctan2(xyz[:,1],xyz[:,0]))+180)*5).astype(int)
    el = np.floor((np.degrees(np.arctan2(xyz[:,2],r))+90)*5).astype(int)
    return el*1801+az, np.hypot(r,xyz[:,2])


def visible(anchor, extra):
    idx,depth = beam(anchor)
    nearest = np.full(901*1801,np.inf,dtype=np.float32)
    np.minimum.at(nearest,idx,depth)
    idx,depth = beam(extra)
    return depth <= nearest[idx]+.5


def additions(current, aligned, inv, seed):
    """Keep the original non-ground decisions. Only classify new cells using the same plane."""
    anchor = inputs.region(current,inv)
    original = np.unique(inputs.keys(anchor))
    plane,_ = plane_support(anchor,seed=seed)
    full,ng = [],[]
    hidden = 0
    if aligned and plane is not None:
        for clouds in (aligned[:5],aligned[5:]):
            if not clouds:
                continue
            extra = inputs.region(np.concatenate(clouds),inv)
            good = visible(current,extra)
            hidden += int((~good).sum())
            extra = extra[good]
            non_ground = abs(extra[:,2]-extra[:,:2] @ plane[:2]-plane[2]) > .15
            k = inputs.keys(extra)
            full.append(k)
            ng.append(k[non_ground])
    result = {}
    for i,h in enumerate(HORIZONS,1):
        for name,groups in (("full",full),("ng",ng)):
            a = np.unique(np.concatenate(groups[:i])) if groups else np.empty(0,np.int32)
            result[f"{name}{h}"] = np.setdiff1d(a,original,assume_unique=True).astype(np.int32)
    return result,hidden,plane is not None


def one(task, *, vod, tracks, folder):
    fid,ids,reason,matrices = task
    path = folder/(fid+".npz")
    if not path.is_file():
        require(shutil.disk_usage(folder).free>2**30, "Low SSD1 space. Free space and resume.")
        current = frame(vod,tracks,fid)
        aligned,tracked = [],0
        for age,(other,relative) in enumerate(zip(ids,matrices,strict=True),1):
            future = frame(vod,tracks,other)
            if current.objects is None or future.objects is None:
                reason = "missing_boxes"
                break
            extra,count = align(future,current,relative,age)
            aligned.append(extra)
            tracked += count
        inv = np.linalg.inv(inputs.geometry(Scans(vod,{}),fid))
        data,hidden,ground = additions(current.xyz,aligned,inv,SEED+int(fid))
        if not ground:
            reason = "no_plane"
        _archive(path, **data, ids=np.asarray(ids[:len(aligned)],dtype="U5"),reason=np.array(reason),
                 tracked=np.array(tracked), hidden=np.array(hidden))
    with np.load(path,allow_pickle=False) as rec:
        used = rec["ids"].tolist()
        require(used==ids[:len(used)],"Changed future window for "+fid)
        return dict(frame=fid, future=" ".join(used), count=len(used), reason=str(rec["reason"]),
                    tracked=int(rec["tracked"]), hidden=int(rec["hidden"]),
                    **{k:len(rec[k]) for k in ("full5","full10","ng5","ng10")}, digest=sha(path))


def build(vod, folder, split, workers):
    ids = sorted(f for f,_ in split["train"])
    training = set(ids)
    require(len(training)==len(ids) and training.isdisjoint([f for f,_ in split["val"]]+split["buffer"]),
            "Overlapping training and validation or guard frames")
    tracks = find_tracks(vod,ids)
    print("Future LiDAR | track labels",tracks or "unavailable, excluding future object boxes")
    folder.mkdir(parents=True,exist_ok=True)
    lidar = vod/"lidar/training"
    poses = {}
    radar_calib = Scans(vod,{}).rc
    fingerprint = hashlib.sha256()
    for f in tqdm(ids,desc="Verify clean training sources"):
        calibration = camera_from_sensor((lidar/"calib"/(f+".txt")).read_bytes())
        path = lidar/"pose"/(f+".json")
        poses[f] = pose(path,calibration)
        for p in (path,lidar/"velodyne"/(f+".bin"),lidar/"calib"/(f+".txt"),
                  (tracks or lidar/"label_2")/(f+".txt"), radar_calib/(f+".txt")):
            stat = p.stat() if p.exists() else None
            fingerprint.update(str((p,stat.st_size if stat else None,stat.st_mtime_ns if stat else None)).encode())
    fixed(folder/"sources.json",dict(code=sha(__file__), files=fingerprint.hexdigest(),
          train=ids, tracks=str(tracks), horizons=list(HORIZONS)))
    tasks = []
    for fid in ids:
        neighbors,reason = window(fid,training,poses)
        tasks.append((fid,neighbors,reason,[np.linalg.solve(poses[fid],poses[i]) for i in neighbors]))
    fn = partial(one,vod=vod,tracks=tracks,folder=folder)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(tqdm(pool.map(fn,tasks,chunksize=20),total=len(ids),desc="Clean t+1..5 and t+1..10"))
    for h in HORIZONS:
        total = sum(r[f"ng{h}"] for r in rows)
        require(total>0,"No additional non-ground labels. Check poses and labels.")
        print(f"+{h}: {sum(r['count']>=h for r in rows):,}/{len(rows):,} complete windows | "
              f"{total:,} new non-ground voxels before masking")
    print("Window endpoints",dict(Counter(r["reason"] for r in rows)))
    write_csv(folder/"windows.csv",rows)
    fixed(folder/"ready.json",dict(sources=sha(folder/"sources.json"), windows=sha(folder/"windows.csv"),
                                  frames=len(ids)))


@dataclass
class ExtraTargets:
    folder: Path
    horizon: int

    def __call__(self,fid,target,ng):
        require(self.horizon in HORIZONS,"Unexpected training horizon")
        with np.load(self.folder/(fid+".npz"),allow_pickle=False) as f:
            full,extra = f[f"full{self.horizon}"],f[f"ng{self.horizon}"]
        require(np.isin(extra,full,assume_unique=True).all(),"Extra non-ground labels outside target")
        return np.union1d(target,full),np.union1d(ng,extra)
