"""Experiment B protocol. All sensor files come from the existing local release."""
from pathlib import Path
import zipfile
import numpy as np

from vod_a.release import EVAL, FILES, Scans, read, sha, splits
from .model import EXTENT


def matched_ids(ids, assignment, unsupported):
    groups = {}
    seen = set()
    for part in ("train", "val"):
        rows = assignment[part]
        if any(level != 4 for fid, level in rows):
            raise ValueError("Both inner splits must contain L4 only")
        frames = [f for f, _ in rows]
        if not frames or len(set(frames)) != len(frames) or seen.intersection(frames):
            raise ValueError("Duplicate, empty or overlapping R2 partitions")
        seen.update(frames)
        groups[part] = frames
    buffer = set(assignment["buffer"])
    if (seen & buffer or seen | buffer != set(ids["train"]) or
            (seen | buffer) & set(ids["val"]) or not set(unsupported) <= seen):
        raise ValueError("VoD split mismatch or leakage")
    skip = set(unsupported)
    for part in groups:
        groups[part] = [fid for fid in groups[part] if fid not in skip]
        if not groups[part]:
            raise ValueError("No supported frames in "+part)
    return dict(train=groups["train"], tune=groups["val"], official=ids["val"],
                excluded=sorted(skip), buffer=sorted(buffer))


def local_inputs(vod, source):
    ids = splits(vod)
    run = read(source/"run.json")
    ready = read(source/"prepared/ready.json")
    files = read(source/"release.json")
    assignment = read(source/"assignment.json")
    if (run["sweeps"] != 5 or run["beta"] != ["0.200"] or run["geometry"] != list(EXTENT)
            or read(source/"ids.json") != ids or run["release"] != sha(source/"release.json")
            or run["assignments"] != sha(source/"assignment.json")
            or ready["plan"]["run"] != sha(source/"run.json")
            or ready["plan"]["assignments"] != run["assignments"]
            or ready["plan"]["support"] != [6, 1.6] or ready["plan"]["radar_frames"] != 5
            or ready["plan"]["source"] != str(vod) or ready["plan"]["train_beta"] != [EVAL[4]]
            or run["eval_beta"] != list(EVAL) or run["buffer"] != 19):
        raise ValueError("Expected the original R2 L4 radar5 1.6 m run")
    groups = matched_ids(ids, assignment, ready["unsupported"])
    protected = {int(f)+offset for f in groups["tune"] for offset in range(-19,20)}
    if any(int(f) in protected for f in groups["train"]):
        raise ValueError("R2 temporal buffer violated")
    scans = Scans(vod, files)
    required = groups["train"]+groups["tune"]+groups["official"]
    for folder in (scans.lidar, scans.radar):
        for fid in required:
            path = folder/"velodyne"/(fid+".bin")
            if not path.is_file():
                raise FileNotFoundError(path)
    for beta in EVAL[1:]:
        folder = "_CVL_beta_"+beta
        name = folder+".zip"
        path = Path(files[name])
        if path.name != name or path.stat().st_size != FILES[name][0]:
            raise ValueError("Invalid local fog archive "+str(path))
        want = required if beta == EVAL[4] else groups["official"]
        with zipfile.ZipFile(path) as archive:
            for fid in want:
                member = archive.getinfo(folder+"/"+fid+".bin")
                if not member.file_size or member.file_size % 16:
                    raise ValueError("Bad scan "+member.filename)
    return scans, groups


def measurements(scans, fid, beta, training):
    if (training and beta != EVAL[4]) or beta not in EVAL:
        raise ValueError("Experiment B trains exclusively on the published L4 scans")
    lidar = scans.scan(fid, beta)
    radar = scans.radar5(fid)
    if not np.isin(radar[:, 6], np.arange(-4, 1)).all():
        raise ValueError("Unexpected radar history in "+fid)
    # Same channels and normalization as vod_a.detectors.VoD. The VoD loader
    # applies the calibrated transform to LiDAR coordinates after this call.
    radar = (radar-[0, 0, 0, -13., -3., -.1, 0])/[1, 1, 1, 14., 8., 6., 1]
    return lidar, radar.astype(np.float32)


def best_epoch(history):
    return max(history, key=lambda x: x["tune"]["mAP"])["epoch"]
