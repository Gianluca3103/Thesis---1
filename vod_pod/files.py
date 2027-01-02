"""Generate a private rsync allowlist. Uses only Python's standard library on SSD1."""
import hashlib
import json
from pathlib import Path
import re
import sys

SSD = Path("/mnt/3D10B36523559581")
ROOT = Path("Gianluca/VoD_Fog_Official_L4DR")
VOD = Path("View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC")
SOURCE = ROOT/"experiment_A_l4dr_L4_only_v1/radar5"
PARENT = ROOT/"experiment_A_l4dr_range_v1/radar5"
FOG = "_CVL_beta_0.200.zip"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text())


def required(ssd):
    base = ssd/SOURCE
    vod = ssd/VOD
    ready = read(base/"prepared/ready.json")
    plan = ready["plan"]
    if (plan["source"] != str(vod) or plan["reuse_from"] != str(ssd/PARENT)
            or plan["train_beta"] != ["0.200"] or plan["radar_frames"] != 5
            or plan["support"] != [6,1.6] or read(base/"r2/results.json")["epoch"] != 26):
        raise ValueError("Expected the original SSD1 L4 radar5 experiment, epoch 26")
    split = read(base/"assignment.json")
    ids = read(base/"ids.json")
    official = ids["val"]
    inner = [f for f,level in split["val"]]
    fit = [f for name in ("train","val") for f,level in split[name]]
    if (any(not re.fullmatch(r"[0-9]{5}",f) for f in fit+official)
            or any(level != 4 for name in ("train","val") for _,level in split[name])
            or not set(fit).issubset(ids["train"]) or set(fit).intersection(official)
            or len(set(official)) != 1296 or len(official) != 1296 or len(set(fit)) != len(fit)):
        raise ValueError("Unexpected VoD IDs, overlap or training severity")
    for name in ("ids.json","assignment.json","release.json","run.json","cache/manifest.json",
                 "scene_encoder/best.ckpt","models/autoencoders/faulty_lidar_voxel/best.ckpt",
                 "prepared/ready.json","prepared/train.npy","prepared/val.npy",
                 "prepared/models.npz","prepared/xgboost.json","r2/best_fault_area.ckpt",
                 "r2/results.json","repairs/policy.json"):
        yield SOURCE/name
    for name in ("cache/manifest.json","models/autoencoders/clean_lidar/best.ckpt",
                 "models/autoencoders/radar_voxel/best.ckpt"):
        yield PARENT/name
    for start in range(0,len(official),48):
        yield SOURCE/"repairs"/f"{start:05d}.npz"
    for fid in fit:
        if fid not in ready["unsupported"]:
            yield SOURCE/"prepared"/(fid+".npz")
            yield PARENT/"prepared"/(fid+".npz")
    for split_name in ("train","val"):
        yield VOD/"lidar/ImageSets"/(split_name+".txt")
    radar = next((p for p in ("radar_5frames","radar_5_scans","radar_5f")
                  if (vod/p/"training/velodyne").is_dir()),None)
    if not radar:
        raise FileNotFoundError("The original five-sweep VoD radar folder is missing")
    rc = radar if (vod/radar/"training/calib").is_dir() else "radar"
    # The training loader reads cached inputs. Only the two geometry splits need raw LiDAR.
    for fid in inner+official:
        yield VOD/"lidar/training/velodyne"/(fid+".bin")
        yield VOD/"lidar/training/calib"/(fid+".txt")
        yield VOD/rc/"training/calib"/(fid+".txt")
    for fid in official:
        yield VOD/radar/"training/velodyne"/(fid+".bin")


def checked(ssd, rel):
    src = ssd/rel
    if rel.is_absolute() or ".." in rel.parts or not src.is_file():
        raise FileNotFoundError(f"Missing required file {src}")
    # Some releases link the calibration directories. Only follow links within
    # the corresponding dataset or experiment tree.
    tree = next(k for k in (VOD,SOURCE,PARENT) if k in rel.parents)
    src.resolve(strict=True).relative_to(ssd.resolve()/tree)
    return src


def manifest(ssd, folder):
    entries = {}
    total = 0
    for i,rel in enumerate(required(ssd),1):
        p = checked(ssd,rel)
        entries[rel.as_posix()] = sha(p)
        total += p.stat().st_size
        if i%2500==0:
            print(f"Checked {i:,} files",flush=True)
    (folder/"paths").write_text("".join(k+"\n" for k in sorted(entries)))
    (folder/"manifest.json").write_text(json.dumps(entries,sort_keys=True))
    print(f"Private SSH selection | {len(entries):,} files | {total/2**30:.2f} GiB before compression")


def inventory(ssd):
    for i, rel in enumerate(required(ssd), 1):
        if not checked(ssd, rel).stat().st_size:
            raise ValueError(f"Empty transfer file {rel}")
        if i % 2500 == 0:
            print(f"Found {i:,} nonempty files", flush=True)
    print(f"Found {i:,} required nonempty files")


def verify(ssd, path):
    entries = read(path)
    if set(entries) != {p.as_posix() for p in required(ssd)}:
        raise ValueError("Incomplete or unexpected transfer manifest")
    for i, (name,digest) in enumerate(entries.items(), 1):
        if sha(checked(ssd,Path(name)))!=digest:
            raise ValueError(f"Transfer mismatch at {name}. Rerun the Ubuntu transfer.")
        if i % 1000 == 0:
            print(f"Verified {i:,}/{len(entries):,} files", flush=True)
    print("Verified",len(entries),"private input files")


def fog():
    from vod_a.release import ensure, FILES
    name = Path(read(SSD/SOURCE/"release.json")[FOG])
    if name.name != FOG or name.parent not in (SSD/ROOT, SSD/ROOT/"archives"):
        raise ValueError(f"Unexpected original L4 path {name}")
    archive = Path(ensure(SSD/ROOT, FOG, *FILES[FOG]))
    if name.resolve() != archive.resolve():
        if name.exists() or name.is_symlink():
            raise ValueError(f"Unexpected existing L4 archive {name}")
        name.symlink_to(archive)
    print("Official L4 ready",name)


if __name__=="__main__":
    if sys.argv[1]=="list":
        manifest(SSD,Path(sys.argv[2]))
    elif sys.argv[1]=="inventory":
        inventory(SSD)
    elif sys.argv[1]=="verify":
        verify(SSD,Path(sys.argv[2]))
    elif sys.argv[1]=="fog":
        fog()
    else:
        raise ValueError("Expected list, inventory, verify or fog")
