"""Generate synthetic fog views on the existing FZI-AURA AEVA 20-sweep split."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import io
import itertools
import json
from pathlib import Path
import shutil
import tarfile

from fzi_aura.geometry import transform_matrix, transform_points
import numpy as np

from vod_fog import ALPHAS, inject
from vod_fog.cache import (GIB, LEVELS, MAXIMUM, MINIMUM, SHAPE, STEP, _archive,
                           _atomic, _json, _sha, _verified, truth)


def read_scan(raw):
    stream = io.BytesIO(raw)
    header = {}
    for line in stream:
        words = line.decode("ascii").split()
        if words and not words[0].startswith("#"):
            header[words[0].upper()] = words[1:]
            if "DATA" in header:
                break
    names = header["FIELDS"]
    if (header["DATA"] != ["binary"] or header.get("COUNT", ["1"] * len(names)) != ["1"] * len(names)
            or not {"x", "y", "z", "intensity"}.issubset(names)):
        raise ValueError(f"Expected scalar binary AEVA XYZI fields, got {names}")
    dtype = np.dtype([(name, "<" + kind.lower() + size) for name, kind, size in
                      zip(names, header["TYPE"], header["SIZE"], strict=True)])
    pc = np.frombuffer(raw, dtype=dtype, count=int(header["POINTS"][0]), offset=stream.tell())
    scan = np.column_stack([pc[key] for key in ("x", "y", "z", "intensity")]).astype(np.float32)
    if not np.isfinite(scan).all():
        raise ValueError("Nonfinite AEVA coordinates or intensity")
    # Fixed signal proxy for this synthetic experiment. No scene-dependent normalization.
    scan[:, 3] = np.rint(np.clip((scan[:, 3] + 80) * 4.25, 0, 255))
    return scan


def raw_scan(path):
    compressed = path.with_suffix(path.suffix + ".zst")
    if compressed.is_file():
        from pyarrow import CompressedInputStream
        with CompressedInputStream(str(compressed), "zstd") as stream:
            return stream.read()
    return path.read_bytes()


def calibration(raw, cfg):
    transforms = {}
    sensors = json.loads(raw)["sensors"]
    for key, sensor in sensors.items():
        if key.startswith(("lidar/", "radar/")):
            t = sensor["transform_base_link_from_sensor"]
            transforms[key] = transform_matrix(t["translation_xyz"], t["rotation_xyzw"])
    height = [transforms["lidar/" + s][2, 3] for s in ("top_left", "top_right")
              if "lidar/" + s in transforms]
    if not height:
        height = [transforms["lidar/" + s][2, 3] for s in cfg["lidars"] if "lidar/" + s in transforms]
    if not height:
        raise ValueError("Missing LiDAR calibration")
    radars = [[np.linalg.inv(transforms["radar/" + s]) for s in group] for group in cfg["radars"]]
    return transforms, np.array([0, 0, np.mean(height)]), radars


def crop(base, side, shift, radars, coverage):
    orientation = (-1, -1, 1) if side else (1, 1, 1)
    xyz = ((base - shift) * orientation).astype(np.float32)
    candidates = np.flatnonzero(((xyz >= MINIMUM) & (xyz < MAXIMUM)).all(axis=1))
    inside = np.zeros(len(candidates), dtype=bool)
    az = np.tan(np.deg2rad(coverage["azimuth_deg"]))
    el = np.tan(np.deg2rad(coverage["elevation_deg"]))
    for matrix in radars[side]:
        x, y, z = transform_points(base[candidates], matrix).T
        horizontal = np.hypot(x, y)
        distance = np.hypot(horizontal, z)
        inside |= ((x > 0) & (np.abs(y) <= az*x) & (np.abs(z) <= el*horizontal)
                   & (distance >= coverage["near_m"]) & (distance <= coverage["far_m"]))
    rows = candidates[inside]
    return rows, xyz[rows]


def voxel_keys(xyz):
    grid = ((xyz - MINIMUM) / STEP).astype(np.int32)
    np.minimum(grid, np.asarray(SHAPE, np.int32) - 1, out=grid)
    x, y, z = grid.T
    return (x * SHAPE[1] + y) * SHAPE[2] + z


def occupancy(xyz):
    return np.unique(voxel_keys(xyz))


class View:
    """One view with a shared coordinate pool to avoid storing identical XYZ five times."""
    def __init__(self, split, scene, fid, blob):
        self.tag = dict(split=split, scene=scene, frame=fid, side=("front", "rear")[int(fid) % 2])
        self.labels, self.rows = {}, []
        with np.load(io.BytesIO(blob), allow_pickle=False) as f:
            if str(f["frame_id"]) != fid:
                raise ValueError(f"Stage II frame ID mismatch for {self.tag}")
            self.clean = f["clean"]
            ground = np.unpackbits(f["ground"], count=len(self.clean)).astype(bool)
            self.data = {"radar": f["radar"]}
        radar = self.data["radar"]
        if (radar.ndim != 2 or radar.shape[1] != 7 or not len(radar) or not np.isfinite(radar).all()
                or np.any((radar[:, 6] < -19) | (radar[:, 6] > 0))):
            raise ValueError(f"Invalid cached 20-sweep radar rows at {self.tag}")
        self.labels["clean"] = occupancy(self.clean)
        self.labels["non_ground"] = occupancy(self.clean[~ground])
        self.xyz, self.sensor, self.offset = [], [], 0

    def add(self, level, rows, xyz, signal, sensor, echo):
        prefix = f"L{level}_"
        if level == 0:
            # Allow roundoff from different BLAS builds only within the very same voxel.
            if (echo.any() or xyz.shape != self.clean.shape
                    or not np.allclose(xyz, self.clean, atol=1e-5, rtol=0)
                    or not np.array_equal(voxel_keys(xyz), voxel_keys(self.clean))):
                raise ValueError(f"Raw L0 differs from the original Stage II clean view at {self.tag}. "
                                 "Check scene, sensor order and calibration.")
            xyz = self.clean
            self.clear_rows = rows
            self.lookup = np.full(len(echo), -1, np.int32)
            self.lookup[rows] = np.arange(len(rows))
        is_echo = echo[rows]
        new = is_echo if level else np.ones(len(rows), dtype=bool)
        idx = self.lookup[rows]
        idx[new] = np.arange(self.offset, self.offset + new.sum())
        if (idx < 0).any():
            raise ValueError(f"Unexpected new direct returns in {self.tag}")
        if level:
            xyz[~is_echo] = self.clean[idx[~is_echo]]
        self.xyz.append(xyz[new])
        self.sensor.append(sensor[rows[new]])
        self.offset += int(new.sum())
        self.data[prefix + "delta"] = np.diff(idx, prepend=np.int32(0))
        self.data[prefix + "signal"] = np.rint(signal[rows]).astype(np.uint8)
        keys = occupancy(xyz)
        labels = truth(self.labels["clean"], keys, is_echo)
        labels["lost"] = echo[self.clear_rows]
        labels["missing_after_removal"] = np.setdiff1d(
            self.labels["clean"], occupancy(xyz[~is_echo]), assume_unique=True)
        labels["missing_non_ground"] = np.intersect1d(labels["missing"], self.labels["non_ground"],
                                                      assume_unique=True)
        self.labels.update({prefix + k: v for k, v in labels.items()})
        self.rows.append(dict(**self.tag, level=level, alpha=ALPHAS[level], points=len(rows),
                              echoes=int(is_echo.sum()), lost_points=int(labels["lost"].sum()),
                              clear_voxels=len(self.labels["clean"]), observed_voxels=len(keys),
                              missing=len(labels["missing"]), extra=len(labels["extra"]),
                              missing_after_removal=len(labels["missing_after_removal"]),
                              missing_non_ground=len(labels["missing_non_ground"])))

    def save(self, paths, marker, sources):
        files = {"input": _archive(paths["input"], xyz=np.concatenate(self.xyz),
                                   sensor=np.concatenate(self.sensor), **self.data),
                 "truth": _archive(paths["truth"], **self.labels)}
        _atomic(marker, _json(dict(sources=sources, files=files, rows=self.rows)))


def simulate(views, scans, cfg, geom, seed, scene, time):
    transforms, shift, radars = geom
    sensors = np.concatenate([np.full(len(pc), cfg["lidars"].index(name), np.uint8)
                              for name, pc in scans.items()])
    for level in LEVELS:
        xyz, signal, echo = [], [], []
        for name, scan in scans.items():
            stream_seed = int(_sha(_json([seed, scene, time, name, level]))[:16], 16)
            fog, soft = inject(scan, level, seed=stream_seed)
            xyz.append(transform_points(fog, transforms["lidar/" + name]))
            signal.append(fog[:, 3])
            echo.append(soft)
        base, strength, soft = map(np.concatenate, (xyz, signal, echo))
        for side, view in views.items():
            rows, coords = crop(base, side, shift, radars, cfg["radar_coverage"])
            view.add(level, rows, coords, strength, sensors, soft)


def records(folder, shard, index):
    path = folder / shard["file"]
    if path.stat().st_size != shard["bytes"]:
        raise ValueError(f"Size mismatch for {path}")
    count = 0
    with tarfile.open(path, "r:") as archive:
        for member in archive:
            fid = Path(member.name).stem
            if not member.isfile() or not fid.isdecimal() or int(fid) // 10000 != index:
                raise ValueError(f"Unexpected member {member.name} in {path}")
            count += 1
            yield (int(fid) % 10000) // 2, fid, archive.extractfile(member).read()
    if count != shard["count"]:
        raise ValueError(f"Count mismatch for {path}")


def process(job):
    args, cfg, split, shard, scene, directory = job
    folder = args.cache / split
    out = args.out
    cal = (directory / "calibration.json").read_bytes()
    geom = calibration(cal, cfg)
    samples = (directory / "samples.jsonl").read_bytes().splitlines()
    index = int(shard["file"].split("-")[1])
    results, reused, size = [], 0, 0
    for time, group in itertools.groupby(records(folder, shard, index), key=lambda x: x[0]):
        if shutil.disk_usage(out).free < args.reserve_gib * GIB + 64 * 2**20:
            raise OSError("SSD2 free-space reserve reached. Free space and rerun to resume.")
        files = json.loads(samples[time])["lidar"]["motion_compensated"]
        raw = {s: raw_scan(directory / files[s]) for s in cfg["lidars"] if s in files}
        if not raw:
            raise ValueError(f"Missing AEVA scans for {scene}/{time}")
        shared = {s: _sha(data) for s, data in raw.items()}
        shared.update(calibration=_sha(cal), sample=_sha(samples[time]))
        views, pending = {}, {}
        for _, fid, blob in group:
            paths = {"input": out / "inputs" / split / f"{fid}.npz",
                     "truth": out / "ground_truth" / split / f"{fid}.npz"}
            marker = out / "records" / split / f"{fid}.json"
            sources = dict(shared, stage2=_sha(blob))
            prior = _verified(marker, sources, paths)
            if prior is not None:
                results.extend(prior)
                reused += 1
                size += sum(p.stat().st_size for p in paths.values())
            else:
                side = int(fid) % 2
                views[side] = View(split, scene, fid, blob)
                pending[side] = paths, marker, sources
        if views:
            simulate(views, {k: read_scan(v) for k, v in raw.items()}, cfg, geom, args.seed, scene, time)
            for side, view in views.items():
                view.save(*pending[side])
                size += sum(p.stat().st_size for p in pending[side][0].values())
                results.extend(view.rows)
    return results, reused, size


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cache", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--reserve-gib", type=float, default=20)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.workers < 1 or not np.isfinite(args.reserve_gib) or args.reserve_gib < 0:
        p.error("Invalid worker count or disk reserve")
    manifest = (args.cache / "manifest.json").read_bytes()
    metadata = json.loads(manifest)
    cfg = metadata["config"]
    grid = cfg["grid"]
    if (cfg.get("lidar_family") != "aeva" or cfg["sweeps"] != 20 or not cfg.get("radar_coverage")
            or not all(s.startswith("aeva_") for s in cfg["lidars"])
            or not all(np.array_equal(np.array(grid[k], np.float32), v) for k, v in
                       [("minimum_xyz", MINIMUM), ("maximum_xyz", MAXIMUM), ("voxel_xyz", STEP)])):
        p.error("Expected the FZI-AURA AEVA Stage II cache with 20 sweeps and the original grid")
    index = (args.data / "dataset.json").read_bytes()
    if _sha(index) != cfg["source_index"] or _sha((args.data / "available_data.json").read_bytes()) != cfg["source_availability"]:
        p.error("AURA source metadata differs from the input used for the Stage II cache")
    scenes = {s["scene_id"]: args.data / s["path"] for s in json.loads(index)["scenes"]}
    out = args.out
    if any(out.resolve().is_relative_to(src.resolve()) for src in (args.data, args.cache)):
        p.error("Choose a separate output directory outside both data sources")
    out.mkdir(parents=True, exist_ok=True)
    table = Path(__file__).resolve().parents[1] / "vod_fog" / "hahner_20ns.npz"
    identity = _json(dict(format=2, dataset="FZI-AURA", manifest_sha256=_sha(manifest), config=cfg,
                          response_sha256=_sha(table.read_bytes()),
                          seed=args.seed, alpha=ALPHAS, signal_range=[-80, -20], numpy=np.__version__,
                          simulation="Hahner 20ns synthetic AEVA proxy"))
    config = out / "config.json"
    if config.exists() and config.read_bytes() != identity:
        p.error("Output configuration changed. Choose a new output directory.")
    _atomic(config, identity)
    jobs = []
    for split in ("val", "train", "test"):
        for shard in metadata["splits"].get(split, []):
            name = shard["file"].rsplit("-", 1)[0]
            meta = json.loads((args.cache / split / (name + ".json")).read_bytes())
            if shard not in meta["shards"]:
                raise ValueError(f"Unmatched shard {shard}")
            scene = meta["scene"]
            jobs.append((args, cfg, split, shard, scene, scenes[scene]))
            for folder in ("inputs", "ground_truth", "records"):
                (out / folder / split).mkdir(parents=True, exist_ok=True)
    total = sum(job[3]["count"] for job in jobs)
    if not total:
        p.error("No AEVA records")
    print(f"FZI-AURA AEVA | {total:,} views x L0-L4 | {args.workers} CPU workers | {out}", flush=True)
    summary, seen = defaultdict(Counter), set()
    count = used = reused = 0
    # Invalidate the completion marker until every resumed file is verified.
    (out / "complete.json").unlink(missing_ok=True)
    with ProcessPoolExecutor(args.workers) as pool, (out / "views.csv.part").open("w", newline="") as log:
        # Bound queued work so a failure cannot leave hundreds of scenes still running.
        for start in range(0, len(jobs), args.workers * 2):
            for rows, recycled, size in pool.map(process, jobs[start:start + 2 * args.workers]):
                if not count:
                    writer = csv.DictWriter(log, fieldnames=list(rows[0]))
                    writer.writeheader()
                for row in rows:
                    key = (row["split"], row["frame"], row["level"])
                    if key in seen:
                        raise ValueError(f"Repeated view {key}")
                    seen.add(key)
                    writer.writerow(row)
                    bucket = summary[f'{row["split"]}/{row["side"]}/L{row["level"]}']
                    bucket["views"] += 1
                    for field in ("points", "echoes", "lost_points", "clear_voxels", "observed_voxels",
                                  "missing", "extra", "missing_after_removal", "missing_non_ground"):
                        bucket[field] += row[field]
                log.flush()
                count += len(rows) // len(ALPHAS)
                used += size
                reused += recycled
                print(f'{rows[0]["split"]} | {count:,}/{total:,} views | {reused:,} reused | '
                      f'projected {used / GIB * total / count:.1f} GiB | '
                      f'free {shutil.disk_usage(out).free/GIB:.1f} GiB', flush=True)
    if len(seen) != total * len(ALPHAS):
        raise ValueError("Incomplete view coverage")
    (out / "views.csv.part").replace(out / "views.csv")
    _atomic(out / "summary.json", _json(summary))
    _atomic(out / "complete.json", _json(dict(views=total, conditions=len(seen), config=_sha(identity))))
    print(f"Ready | {len(seen):,} view-conditions | {out / 'summary.json'}")


if __name__ == "__main__":
    main()
