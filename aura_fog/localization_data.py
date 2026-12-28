"""Read the completed AEVA benchmark, keeping input computation separate from labels."""
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import shutil

import numpy as np

from vod_fog.cache import _archive, _atomic, _json, _sha
from .localization import Grid, Radar, keys, observe, targets

LEVELS = range(5)


def schedule(root, pilot):
    root = Path(root)
    if not (root / "complete.json").is_file():
        raise ValueError(f"Finish the AEVA fog build first. Missing {root / 'complete.json'}")
    cfg = (root / "config.json").read_bytes()
    complete = json.loads((root / "complete.json").read_bytes())
    settings = json.loads(cfg)
    c = settings["config"]
    if (complete["config"] != _sha(cfg) or settings["dataset"] != "FZI-AURA"
            or c["lidar_family"] != "aeva" or c["sweeps"] != 20 or settings["format"] != 2):
        raise ValueError("Expected the matching FZI-AURA AEVA L0-L4 20-sweep fog cache")
    seen, groups = {}, {}
    with (root / "views.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            split, frame, scene = r["split"], r["frame"], r["scene"]
            side = ("front", "rear").index(r["side"])
            if split not in ("train", "val", "test") or not frame.isdecimal() or int(frame) % 2 != side:
                raise ValueError("Bad AEVA view identity")
            if seen.setdefault(scene, split) != split:
                raise ValueError(f"Scene {scene} crosses dataset splits")
            tag = (split, frame)
            level = int(r["level"])
            prev, levels = groups.setdefault(tag, (scene, set()))
            if prev != scene or level in levels:
                raise ValueError(f"Duplicate or inconsistent record for {tag}")
            levels.add(level)
    if (len(groups) != complete["views"] or complete["conditions"] != len(groups) * 5
            or any(levels != set(LEVELS) for _, levels in groups.values())):
        raise ValueError("Expected all five levels of every view")
    jobs = {k: [] for k in ("train", "val", "test")}
    times = sorted({int(fid) // 2 for _, fid in groups})
    if pilot and (len(seen) != 1 or len(times) != 36):
        raise ValueError("The temporal pilot requires the single 36-keyframe local scene")
    for (split, frame), (scene, _) in groups.items():
        target = split
        if pilot:
            # Both directions and all levels stay together. Drop four keyframes per gap.
            i = times.index(int(frame) // 2)
            if i < 12:
                target = "train"
            elif 16 <= i < 24:
                target = "val"
            elif i >= 28:
                target = "test"
            else:
                continue
        jobs[target].append((split, frame, scene))
    if not all(jobs.values()):
        raise ValueError("Missing train, validation or test split. No automatic split substitution.")
    return jobs, complete["config"]


def extract_view(root, grid, view):
    split, frame, _ = view
    with np.load(root / "inputs" / split / f"{frame}.npz", allow_pickle=False) as data:
        # Decode the shared coordinate pool once. No other condition enters observe().
        radar = Radar(grid, data["radar"])
        pool = data["xyz"]
        features, occupied = [], []
        for level in LEVELS:
            idx = np.cumsum(data[f"L{level}_delta"], dtype=np.int32)
            if (idx < 0).any() or (idx >= len(pool)).any():
                raise ValueError(f"Invalid coordinate lookup in {view}")
            lidar = np.column_stack((pool[idx], data[f"L{level}_signal"]))
            features.append(observe(grid, lidar, radar))
            occupied.append(np.unique(keys(lidar)))
    labels = []
    with np.load(root / "ground_truth" / split / f"{frame}.npz", allow_pickle=False) as gt:
        clean = gt["clean"]
        if not np.array_equal(clean, occupied[0]):
            raise ValueError(f"Clear view mismatch {view}")
        for level in LEVELS:
            missing = gt[f"L{level}_missing"]
            if not np.array_equal(missing, np.setdiff1d(clean, occupied[level], assume_unique=True)):
                raise ValueError(f"Inconsistent labels in {view} at L{level}")
            rows = targets(grid, clean, missing, radar)
            if grid.metres == 2 and not np.array_equal(rows[:, 1], gt[f"L{level}_missing_tiles"].ravel()):
                raise ValueError(f"Tile mapping mismatch in {view} at L{level}")
            labels.append(rows)
    return features, labels


def extract_chunk(job):
    root, dest, metres, views, reserve = job
    marker = dest.with_suffix(".sha256")
    if dest.exists() and marker.exists() and _sha(dest.read_bytes()) == marker.read_text():
        return len(views)
    if shutil.disk_usage(dest.parent).free < reserve * 2**30 + 64 * 2**20:
        raise OSError("Disk reserve reached. Free space and resume.")
    grid = Grid(metres)
    x, y = zip(*(extract_view(root, grid, view) for view in views))
    digest = _archive(dest, observed=np.asarray(x), labels=np.asarray(y))
    _atomic(marker, digest.encode())
    return 0


def extract(root, grid, folder, views, config, workers, reserve):
    folder.mkdir(parents=True, exist_ok=True)
    identity = _json(dict(version=1, config=config, metres=grid.metres, views=views))
    info = folder / "split_plan.json"
    if info.exists() and info.read_bytes() != identity:
        raise ValueError(f"Feature configuration changed. Choose a new destination outside {folder}.")
    _atomic(info, identity)
    todo, paths = [], {}
    chunk = min(32, 32768 // grid.size)
    for split, rows in views.items():
        paths[split] = []
        for i in range(0, len(rows), chunk):
            path = folder / f"{split}-{i:06}.npz"
            selected = rows[i:i + chunk]
            paths[split].append((path, selected))
            todo.append((root, path, grid.metres, selected, reserve))
    count = reused = 0
    total = sum(map(len, views.values()))
    with ProcessPoolExecutor(workers) as pool:
        for start in range(0, len(todo), 4 * workers):
            batch = todo[start:start + 4 * workers]
            for job, old in zip(batch, pool.map(extract_chunk, batch)):
                count += len(job[3])
                reused += old
                print(f"AEVA features | {count:,}/{total:,} views x 5 | {reused:,} reused", flush=True)
    return paths


def read_chunks(paths, with_labels=True):
    for path, views in paths:
        with np.load(path, allow_pickle=False) as d:
            yield views, d["observed"], d["labels"] if with_labels else None
