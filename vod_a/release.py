"""Read the authors' fog scans directly. Never unpack or load the ZIP pickle files."""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import zipfile

import numpy as np


DATA = "https://huggingface.co/datasets/hx24/VoD_fog_simulation/resolve/e4ded353b5d7f2103edb8bca6ea7b57801b2cfaf/"
WEIGHTS = "https://huggingface.co/hx24/L4DR_VoD/resolve/709efdf33df09f67a63c978525a6f6a614395ec8/"
FILES = {
    "_CVL_beta_0.005.zip": (9669014020, "035296504afb9a4995bd88b1246c1e64b1a07649bb6a1435514d6936760a07d3"),
    "_CVL_beta_0.010.zip": (9639203255, "7cc31ceaf49bab3fd0ede0b7ba851f9a83bd857fca3b04e6cc895b52e95e37ba"),
    "_CVL_beta_0.020.zip": (9603644779, "54b6f36ac74944d430a24bde32997d014bc636148c6d948404f04aa6c660f6eb"),
    "_CVL_beta_0.030.zip": (9586371600, "e138c5b8a485b68f6d27cf9394b87c105386f82a94927b7b0a193f6f1398edcd"),
    "_CVL_beta_0.060.zip": (9556553124, "252a4c681d8f6908abf00210ef2201f1cc42ee9092d02083b8a674e63dfb2a65"),
    "_CVL_beta_0.100.zip": (9560610303, "83bf0de7f579024fe23490598187176c091414d089044b41cfdfd18e7299e002"),
    "_CVL_beta_0.200.zip": (9818480785, "e8c6bf80e6f0fa1a84dc07b64ddc01595f395d2d4e9a586245a0e73a9f0dc765"),
    "VoD_KITTI.pth": (745177082, "9aa496b033ccad77f4c2b9439f5246c75b5bb5242aa7daae089367424476ff67"),
}
TRAIN = ("clear", "0.005", "0.010", "0.020", "0.030")
EVAL = ("clear", "0.030", "0.060", "0.100", "0.200")
CLASSES = ("Car", "Pedestrian", "Cyclist")
SEED = 3103


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def fixed(path, value):
    if path.exists() and read(path) != value:
        raise ValueError(f"Run inputs changed at {path}. Use another OUT directory.")
    write(path, value)


def splits(vod):
    result = {}
    for split, expected in (("train", 5139), ("val", 1296)):
        frames = (vod/"lidar/ImageSets"/(split+".txt")).read_text().split()
        if len(set(frames)) != len(frames) or len(frames) != expected or not all(
                len(f)==5 and f.isdigit() for f in frames):
            raise ValueError(f"Expected {expected} unique VoD {split} frames")
        result[split] = frames
    if set(result["train"]) & set(result["val"]):
        raise ValueError("Overlapping train/val IDs")
    return result


def assignment(ids):
    # Temporal blocks from official training only. Drop a four-frame buffer for five-scan radar.
    blocks = np.unique([int(f)//100 for f in ids])
    rng = np.random.default_rng(SEED)
    inner = set(rng.permutation(blocks)[:max(1, round(len(blocks)*.12))])
    tuning = sorted(f for f in ids if int(f)//100 in inner)
    exclude = {int(f)+i for f in tuning for i in range(-4, 5)}
    training = sorted(f for f in ids if int(f) not in exclude)
    def assign(frames):
        levels = np.resize([0,1,0,2,0,3,0,4], len(frames))
        rng.shuffle(levels)
        return [[fid, int(level)] for fid,level in zip(frames, levels)]
    return dict(train=assign(training), val=assign(tuning),
                buffer=sorted(set(ids)-set(training)-set(tuning)))


def ensure(root, name, size, digest):
    dest = root/("checkpoints" if name.endswith(".pth") else "archives")/name
    candidates = [dest, root/name, *sorted(root.glob("*/"+name)), *sorted(root.glob("*/*/"+name))]
    existing = next((p for p in candidates if p.is_file() and p.stat().st_size==size), None)
    if existing is None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            raise ValueError(f"Incomplete file {dest}. Move it to {dest}.part to resume.")
        part = Path(str(dest)+".part")
        if not part.exists() or part.stat().st_size < size:
            print("Downloading", name, flush=True)
            url = (WEIGHTS if name.endswith(".pth") else DATA)+name
            command = ["curl", "-fLSs", "--retry", "5", "--connect-timeout", "25",
                            "--speed-time", "180", "--speed-limit", "1024", "--continue-at", "-",
                            "-o", str(part), "-w", "%{size_download} bytes at %{speed_download} bytes/sec\n", url]
            with subprocess.Popen(command) as download:
                while download.poll() is None:
                    try:
                        download.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        have = part.stat().st_size if part.exists() else 0
                        print(f"{name} | {have/size:.1%} | {have/2**30:.2f} GiB", flush=True)
                if download.returncode:
                    raise subprocess.CalledProcessError(download.returncode,command)
        existing = part
    print("Checking SHA-256", existing, flush=True)
    if existing.stat().st_size != size or sha(existing) != digest:
        raise ValueError(f"Bad release file {existing}. Move it aside before retrying.")
    if existing.name.endswith(".part"):
        existing.replace(dest)
        existing = dest
    return str(existing.resolve())


@lru_cache(maxsize=7)
def archive(path, pid):
    # Never use the parent's seek offset from a forked DataLoader worker.
    return zipfile.ZipFile(path, "r")


def read_cloud(path, width):
    if path.stat().st_size % (4*width):
        raise ValueError(f"Truncated point cloud {path}")
    points = np.fromfile(path, dtype="<f4").reshape(-1, width)
    if not np.isfinite(points).all():
        raise ValueError(f"Nonfinite scan {path}")
    return points


class Scans:
    def __init__(self, vod, files):
        self.vod = Path(vod)
        self.files = files
        self.lidar = self.vod/"lidar/training"
        self.radar = next((self.vod/p/"training" for p in
            ("radar_5frames","radar_5_scans","radar_5f") if (self.vod/p/"training/velodyne").is_dir()), None)
        if self.radar is None:
            raise FileNotFoundError(f"Missing VoD five-scan radar at {vod}")
        self.rc = self.radar/"calib"
        if not self.rc.is_dir():
            self.rc = self.vod/"radar/training/calib"

    def scan(self, fid, beta):
        if beta == "clear":
            return read_cloud(self.lidar/"velodyne"/(fid+".bin"), 4)
        folder = "_CVL_beta_"+beta
        z = archive(self.files[folder+".zip"], os.getpid())
        cloud = np.frombuffer(z.read(folder+"/"+fid+".bin"), dtype="<f4").reshape(-1,4).copy()
        if len(cloud)==0 or not np.isfinite(cloud).all():
            raise ValueError(f"Invalid fog scan {fid} beta {beta}")
        return cloud

    def radar5(self, fid):
        return read_cloud(self.radar/"velodyne"/(fid+".bin"), 7)


def prepare(vod, root, out):
    ids = splits(vod)
    all_ids = ids["train"]+ids["val"]
    scans = Scans(vod, {})
    for path, ext in ((scans.lidar/"velodyne",".bin"),(scans.radar/"velodyne",".bin"),
                      (scans.lidar/"calib",".txt"),(scans.rc,".txt"),(scans.lidar/"label_2",".txt")):
        missing = [fid for fid in all_ids if not (path/(fid+ext)).is_file()]
        if missing:
            raise FileNotFoundError(f"{path} missing {len(missing)} files, starting with {missing[:5]}")
    fixed(out/"ids.json", ids)
    fixed(out/"assignment.json", assignment(ids["train"]))
    required = sum(max(0,size-max([0]+[f.stat().st_size for pattern in ("", "*/", "*/*/")
        for f in root.glob(pattern+name+"*") if f.name in (name, name+".part") and f.is_file()]))
        for name,(size,_) in FILES.items())
    print(f"Additional release downloads {required/2**30:.2f} GiB on {root}")
    if shutil.disk_usage(root).free < required + 6*2**30:
        raise OSError("Free space needed for missing downloads plus at least 6 GiB working space")
    files = {}
    for name,(size,digest) in FILES.items():
        path = ensure(root, name, size, digest)
        if name.endswith(".zip"):
            with zipfile.ZipFile(path) as z:
                for fid in all_ids:
                    info = z.getinfo(name[:-4]+"/"+fid+".bin")
                    if not info.file_size or info.file_size % 16:
                        raise ValueError(f"Malformed XYZI in {name}, {fid}")
        files[name] = path
    write(out/"release.json", files)


def append(scan, added):
    if added.dtype != np.float32 or added.ndim != 2 or added.shape[1]!=3 or not np.isfinite(added).all():
        raise ValueError("Invalid R2 predictions")
    # Reconstruction predicts occupancy only. Zero indicates unavailable intensity.
    return np.concatenate([scan, np.pad(added, ((0,0),(0,1)))], axis=0)


def read_repairs(out, frames, level):
    result = {}
    for start in range(0,len(frames),48):
        with np.load(out/"repairs"/f"{start:05d}.npz",allow_pickle=False) as data:
            for fid in frames[start:start+48]:
                result[fid] = data[f"{fid}_{level}"]
    return result


if __name__ == "__main__":
    prepare(*(Path(os.environ[k]) for k in ("VOD","ROOT","OUT")))
