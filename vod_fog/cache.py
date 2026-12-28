"""Build a lossless, resumable VoD weather benchmark. See CACHE.md."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import time
import zipfile

import numpy as np

from . import ALPHAS, frame_seed, inject


RADAR = "radar_20frames_verified_doppler_radial"
MINIMUM = np.array([0, -16, -2], dtype="<f4")
MAXIMUM = np.array([32, 16, 2], dtype="<f4")
STEP = np.array([0.20, 0.20, 0.25], dtype="<f4")
SHAPE = (160, 160, 16)
LEVELS = range(len(ALPHAS))
GIB = 1024 ** 3


def camera_from_sensor(raw):
    for line in raw.decode("utf-8").splitlines():
        if line.startswith("Tr_velo_to_cam:"):
            t = np.eye(4)
            t[:3] = np.asarray(line.split()[1:], dtype=float).reshape(3, 4)
            if not np.isfinite(t).all() or abs(np.linalg.det(t[:3, :3])) < 1e-10:
                raise ValueError("Invalid sensor calibration")
            return t
    raise ValueError("Missing Tr_velo_to_cam")


def occupancy(scan, radar_from_lidar):
    """Sorted unique XYZ keys, independent of radar detections and fault predictions."""
    xyz = np.asarray(scan[:, :3], dtype="<f4")
    xyz = xyz[((xyz >= MINIMUM) & (xyz < MAXIMUM)).all(axis=1)]
    # All sites in this volume lie within VoD's 80 m radar range.
    radar = xyz @ radar_from_lidar[:2, :3].T + radar_from_lidar[:2, 3]
    keep = (radar[:, 0] > 0) & (np.abs(radar[:, 1]) <= np.tan(np.deg2rad(70)) * radar[:, 0])
    cells = ((xyz[keep] - MINIMUM) / STEP).astype(np.int32)
    np.minimum(cells, np.asarray(SHAPE, np.int32) - 1, out=cells)
    x, y, z = cells.T
    return np.unique((x * 160 + y) * 16 + z)


def tile_counts(keys):
    """Per-tile counts of distinct voxels in 2 by 2 m columns."""
    tiles = (keys // (160 * 16 * 10)) * 16 + (keys // 16 % 160) // 10
    return np.bincount(tiles, minlength=256).reshape(16, 16).astype(np.uint16)


def truth(clean_keys, observed_keys, echo):
    missing = np.setdiff1d(clean_keys, observed_keys, assume_unique=True)
    extra = np.setdiff1d(observed_keys, clean_keys, assume_unique=True)
    return dict(echo=echo, missing=missing, extra=extra,
                missing_tiles=tile_counts(missing), extra_tiles=tile_counts(extra))


def _level(level):
    if level not in LEVELS:
        raise ValueError("Expected L0 through L4")
    return "L" + str(int(level))


def load_input(cache, split, frame, level, *, radar=True):
    """Pass only this result to a method. No level, file names or labels are included."""
    root = Path(cache) / "inputs" / split
    with np.load(root / _level(level) / f"{frame}.npz", allow_pickle=False) as f:
        data = {"lidar": np.ascontiguousarray(f["lidar"])}
    with np.load(root / "shared" / f"{frame}.npz", allow_pickle=False) as f:
        data["radar_from_lidar"] = f["radar_from_lidar"]
        if radar:
            if "radar" not in f:
                raise FileNotFoundError(f"Missing {RADAR} for {split}/{frame}")
            data["radar"] = f["radar"]
    return data


def load_truth(cache, split, frame, level):
    """For supervision or scoring only. The echo mask indexes uncropped input rows."""
    with np.load(Path(cache) / "ground_truth" / split / f"{frame}.npz", allow_pickle=False) as f:
        prefix = _level(level) + "_"
        result = {k[len(prefix):]: f[k] for k in f.files if k.startswith(prefix)}
        result["clean"] = f["clean"]
    return result


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _json(obj):
    return (json.dumps(obj, sort_keys=True, indent=2) + "\n").encode()


def _atomic(path, data):
    """One writer holds the Ubuntu launcher lock. An interrupted frame is rebuilt."""
    tmp = path.with_suffix(path.suffix + ".part")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _archive(path, **arrays):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for name, array in arrays.items():
            with z.open(name + ".npy", "w") as member:
                np.lib.format.write_array(member, array, allow_pickle=False)
    data = stream.getvalue()
    _atomic(path, data)
    return _sha(data)


def _verified(marker, sources, paths):
    if not marker.exists():
        return None
    try:
        record = json.loads(marker.read_text())
        if record["sources"] != sources or len(record["rows"]) != len(ALPHAS):
            return None
        if all(_sha(path.read_bytes()) == record["files"][name] for name, path in paths.items()):
            return record["rows"]
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        pass
    return None


def _frame(job):
    split, frame, files, out, seed, reserve = job
    raw = {name: path.read_bytes() for name, path in files.items()}
    sources = {key: _sha(data) for key, data in raw.items()}
    base = out / "inputs" / split
    paths = {_level(i): base / _level(i) / f"{frame}.npz" for i in LEVELS}
    paths["shared"] = base / "shared" / f"{frame}.npz"
    paths["truth"] = out / "ground_truth" / split / f"{frame}.npz"
    marker = out / "records" / split / f"{frame}.json"
    prior = _verified(marker, sources, paths)
    if prior is not None:
        return prior, True, 0
    clean = np.frombuffer(raw["lidar"], dtype="<f4").reshape(-1, 4)
    if not len(clean):
        raise ValueError("Empty LiDAR scan")
    if shutil.disk_usage(out).free < reserve + 6 * clean.nbytes:
        raise OSError(f"Free-space reserve reached in {out}. Free space and rerun to resume.")
    lidar_from_radar = np.linalg.solve(camera_from_sensor(raw["lc"]), camera_from_sensor(raw["rc"]))
    transform = np.linalg.inv(lidar_from_radar)
    shared = dict(radar_from_lidar=transform)
    if "radar" in raw:
        radar = np.frombuffer(raw["radar"], dtype="<f4").reshape(-1, 7).copy()
        if not np.isfinite(radar).all():
            raise ValueError("Nonfinite radar values")
        radar[:, :3] = radar[:, :3] @ lidar_from_radar[:3, :3].T + lidar_from_radar[:3, 3]
        shared["radar"] = radar
    marker.unlink(missing_ok=True)
    hashes = {"shared": _archive(paths["shared"], **shared)}
    clean_keys = occupancy(clean, transform)
    targets = {"clean": clean_keys}
    rows = []
    for level in LEVELS:
        key = _level(level)
        rng = frame_seed(seed, frame, level)
        scan, echo = inject(clean, level, seed=rng)
        hashes[key] = _archive(paths[key], lidar=np.asfortranarray(scan))
        observed = occupancy(scan, transform) if level else clean_keys
        labels = truth(clean_keys, observed, echo)
        targets.update({key + "_" + k: v for k, v in labels.items()})
        n_miss, n_extra = len(labels["missing"]), len(labels["extra"])
        if len(observed) != len(clean_keys) - n_miss + n_extra:
            raise ValueError("Inconsistent occupancy counts")
        rows.append(dict(split=split, frame=frame, level=level, alpha=ALPHAS[level],
                         rng_seed=rng, radar_available=int("radar" in raw),
                         points=len(scan), echoes=int(echo.sum()), clean_voxels=len(clean_keys),
                         observed_voxels=len(observed), missing=n_miss, extra=n_extra))
    hashes["truth"] = _archive(paths["truth"], **targets)
    if not all(_sha(path.read_bytes()) == hashes[name] for name, path in paths.items()):
        raise OSError("Cache readback failed")
    _atomic(marker, _json(dict(sources=sources, files=hashes, rows=rows)))
    return rows, False, sum(p.stat().st_size for p in paths.values())


def _worker(job):
    try:
        return _frame(job)
    except Exception as exc:
        raise RuntimeError(f"{job[0]}/{job[1]} failed: {exc}") from exc


def source_files(root, split, frame):
    parts = ("testing", "training") if split == "test" else ("training",)

    def find(folder, subdir, extension, *, optional=False, preferred=parts):
        for part in preferred:
            path = root / folder / part / subdir / (frame + extension)
            if path.is_file():
                return path
        if not optional:
            raise FileNotFoundError(f"Missing {split}/{frame} {folder}/{subdir} under {root}")

    lidar = find("lidar", "velodyne", ".bin")
    order = tuple(dict.fromkeys([lidar.parent.parent.name, *parts]))
    rc = find(RADAR, "calib", ".txt", optional=True, preferred=order)
    data = dict(lidar=lidar, lc=find("lidar", "calib", ".txt", preferred=order),
                rc=rc or find("radar", "calib", ".txt", preferred=order))
    radar = find(RADAR, "velodyne", ".bin", optional=True, preferred=order)
    if radar:
        data["radar"] = radar
    return data


def _manifest(out, split, rows):
    stream = io.StringIO()
    columns = ("split", "frame", "level", "alpha", "rng_seed", "radar_available",
               "points", "echoes", "clean_voxels", "observed_voxels", "missing", "extra")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    _atomic(out / (split + ".csv"), stream.getvalue().encode())
    report = {}
    for level in LEVELS:
        selected = [r for r in rows if r["level"] == level]
        total = {k: sum(r[k] for r in selected)
                 for k in ("points", "echoes", "clean_voxels", "missing", "extra", "radar_available")}
        total["frames"] = len(selected)
        union = total["clean_voxels"] + total["extra"]
        total["raw_iou"] = ((total["clean_voxels"] - total["missing"]) / union if union else None)
        report[_level(level)] = total
        iou = "n/a" if not union else f"{total['raw_iou']:.3%}"
        print(f"  L{level} | echoes {total['echoes']:,} | missing {total['missing']:,} "
              f"| extra {total['extra']:,} | raw IoU {iou}", flush=True)
    _atomic(out / (split + "_summary.json"), _json(report))


def build(root, out, *, splits=("val", "train", "test"), seed=42, workers=4,
          reserve_gib=5, limit=None):
    root, out = Path(root).resolve(), Path(out).resolve()
    if out == root or root in out.parents:
        raise ValueError("Choose a cache outside the VoD source")
    if (workers < 1 or seed < 0 or reserve_gib < 0 or (limit is not None and limit < 1)
            or not splits or len(set(splits)) != len(splits) or set(splits) - {"train", "val", "test"}):
        raise ValueError("Invalid build options")
    membership = {}
    for split in splits:
        ids = (root / "lidar/ImageSets" / f"{split}.txt").read_text().split()
        if not ids or any(not f.isascii() or not f.isdigit() or len(f) > 5 for f in ids):
            raise ValueError(f"Invalid frame list for {split}")
        membership[split] = [f.zfill(5) for f in ids][:limit]
    flat = [f for ids in membership.values() for f in ids]
    if len(flat) != len(set(flat)):
        raise ValueError("Duplicate frame IDs within or between splits")
    out.mkdir(parents=True, exist_ok=True)
    config = dict(format="vod-fog-1", source=str(root), seed=seed, alphas=ALPHAS,
                  numpy=np.__version__, radar=RADAR, splits=membership,
                  grid=dict(minimum=[0, -16, -2], maximum=[32, 16, 2],
                            step=[0.2, 0.2, 0.25], half_fov_deg=70),
                  table_sha256=_sha(Path(__file__).with_name("hahner_20ns.npz").read_bytes()))
    path = out / "config.json"
    if path.exists():
        if path.read_bytes() != _json(config):
            raise ValueError(f"Configuration changed. Use a separate output directory from {out}")
    else:
        if any(out.iterdir()):
            raise ValueError(f"Use an empty directory for a new cache: {out}")
        _atomic(path, _json(config))
    done = out / "COMPLETE.json"
    done.unlink(missing_ok=True)
    print(f"{len(flat):,} source frames | {len(flat)*5:,} examples | {workers} workers "
          f"| free {shutil.disk_usage(out).free/GIB:.1f} GiB | {out}", flush=True)
    unavailable = []
    with ProcessPoolExecutor(workers) as pool:
        for split, frames in membership.items():
            print(f"Checking {len(frames):,} {split} source files and calibration", flush=True)
            jobs = []
            for frame in frames:
                files = source_files(root, split, frame)
                if "radar" not in files:
                    unavailable.append(f"{split}/{frame}")
                jobs.append((split, frame, files, out, seed, reserve_gib * GIB))
            missing = sum("radar" not in j[2] for j in jobs)
            if missing:
                print(f"WARNING: {missing} {split} frames lack {RADAR}. "
                      "Building LiDAR and labels. Rerun after adding the stacks.", flush=True)
            for level in [*map(_level, LEVELS), "shared"]:
                (out / "inputs" / split / level).mkdir(parents=True, exist_ok=True)
            for folder in ("ground_truth", "records"):
                (out / folder / split).mkdir(parents=True, exist_ok=True)
            start = time.monotonic()
            rows, reused, written = [], 0, 0
            # Bound in-flight work so low-space failures do not queue an entire split.
            chunk = workers * 8
            for offset in range(0, len(jobs), chunk):
                for i, (records, old, size) in enumerate(pool.map(_worker, jobs[offset:offset+chunk]), offset+1):
                    rows.extend(records)
                    reused += int(old)
                    written += size
                    if i in (1, 16, len(jobs)) or i % 100 == 0:
                        speed = i / max(time.monotonic() - start, .001)
                        print(f"{split} {i:,}/{len(jobs):,} | {reused:,} verified and reused | "
                              f"{speed:.1f} frames/s | new {written/GIB:.2f} GiB | "
                              f"free {shutil.disk_usage(out).free/GIB:.1f} GiB", flush=True)
            _manifest(out, split, rows)
    _atomic(out / "missing_radar.txt", "".join(f + "\n" for f in unavailable).encode())
    if unavailable:
        raise SystemExit(f"LiDAR and ground truth ready. {len(unavailable)} missing radar stacks "
                         f"listed in {out / 'missing_radar.txt'}. Add them and rerun.")
    _atomic(done, _json(dict(frames=len(flat), examples=len(flat)*5, splits=list(splits))))
    print(f"Complete | {done}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vod-root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--splits", nargs="+", choices=("train", "val", "test"), default=["val","train","test"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--reserve-gib", type=float, default=5)
    p.add_argument("--limit", type=int, help="Smoke test with a separate output directory")
    args = p.parse_args()
    build(args.vod_root, args.out, splits=args.splits, seed=args.seed, workers=args.workers,
          reserve_gib=args.reserve_gib, limit=args.limit)


if __name__ == "__main__":
    main()
