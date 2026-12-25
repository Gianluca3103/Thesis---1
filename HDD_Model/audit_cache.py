"""Independent read-only checks of AURA shards and the three encoder indexes."""

import csv
import hashlib
import json
import tarfile
from collections import Counter
from dataclasses import asdict

import numpy as np
from tqdm import tqdm

from models.radar_lidar_stage2.mild_fault_data import frame_seed
from models.radar_lidar_stage2.sparse_geometry import GRID, voxel_indices_in_grid
from .shards import unpack_record, write_json
from .ssd_cache import voxel_cells
from .train import sha256

SHAPE = GRID.shape_zyx[::-1]
N = int(np.prod(SHAPE))
LOW = np.array(GRID.minimum_xyz)
SIZE = np.array(GRID.voxel_xyz)
SPLITS = ("train", "val", "test")


def csv_rows(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(rows)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def ratio(num, denom):
    return num / denom if denom else None


def side(fid):
    return "rear" if int(fid) % 2 else "front"


def keys(xyz):
    return np.ravel_multi_index(xyz.T, SHAPE)


def occupancy(points):
    inside, cells = voxel_indices_in_grid(points)
    require(bool(inside.all()), "Out-of-grid LiDAR or filtered radar")
    mask = np.zeros(N, dtype=bool)
    mask[keys(cells.numpy())] = True
    return mask


def replay_fault(clean, fraction, seed):
    n = len(clean)
    removed = min(int(fraction * n + .5), n // 2)
    order = np.argsort(np.arctan2(clean[:, 1], clean[:, 0]), kind="stable")
    start = int(np.random.default_rng(seed).integers(n))
    keep = np.ones(n, dtype=bool)
    keep[order[(start + np.arange(removed)) % n]] = False
    return clean[keep]


def check_view(row, split, seed):
    fid = row["frame_id"]
    fault = row["fault_kind"]
    clean = row["full_clean_xyz"]
    obs = row["faulty_xyz"]
    radar = row["filtered_radar"]
    gate = row["fine_zyx"].numpy()[:, ::-1]
    require(fault in ("partial_loss_30", "partial_loss_40", "partial_loss_50"), "Unknown fault")
    for cloud, width in ((clean, 3), (obs, 3), (radar, 7)):
        require(len(cloud) and cloud.ndim == 2 and cloud.shape[1] == width and
                np.isfinite(cloud.numpy()).all(), "Invalid points")
    expected = replay_fault(clean.numpy(), int(fault[-2:]) / 100, frame_seed(seed, split, fid))
    require(np.array_equal(obs.numpy(), expected), "Incorrect fault mask or altered measured coordinates")
    r = radar.numpy()
    ages = r[:, 6]
    require(np.all((ages >= -19) & (ages <= 0) & (ages == np.floor(ages))), "Invalid sweep indices")
    full, observed, target = map(occupancy, (clean, obs, row["non_ground_xyz"]))
    radar_sites = occupancy(radar[:, :3])
    g = keys(gate)
    require(len(g) > 0 and len(np.unique(g)) == len(g), "Empty or duplicate active gate")
    missing = target & ~observed
    return dict(view=fid, side=side(fid), fault=fault, lidar_points=len(clean), retained=len(obs),
                clean_cells=int(full.sum()), observed_cells=int(observed.sum()),
                ground_only_cells=int((full & ~target).sum()), missing_non_ground=int(missing.sum()),
                missing_in_gate=int(missing[g].sum()), missing_ground_in_gate=int((full[g] & ~target[g] & ~observed[g]).sum()),
                gate=len(g), observed_in_gate=int(observed[g].sum()), radar_points=len(r),
                radar_cells=int(radar_sites.sum()), radar_cells_in_gate=int(radar_sites[g].sum()),
                radar_ages=len(np.unique(ages)), radar_oldest=int(-ages.min()), radar_newest=int(-ages.max()),
                nonzero_doppler_rows=int((r[:, 4:6] != 0).any(1).sum()),
                clean_hash=hashlib.sha256(clean.numpy().tobytes()).hexdigest())


def scan(work, data, out):
    cache = work / "cache"
    manifest = read(cache / "manifest.json")
    config = manifest["config"]
    digest = sha256(cache / "manifest.json")
    index = work / "ssd_index" / digest
    expected = dict(format=2, lidar_family="aeva", sweeps=20, min_voxels=6, radius=1.6,
                    grid=json.loads(json.dumps(asdict(GRID))), radars=[["front_left", "front_right"], ["rear_center"]])
    for name, value in expected.items():
        require(config.get(name) == value, f"Unexpected cache setting {name}")
    require(read(cache / "config.json") == config, "Cache config differs from manifest")
    write_json(out / "manifest.json", manifest)
    source = {}
    for key, file in (("source_index", "dataset.json"), ("source_availability", "available_data.json")):
        source[file] = (sha256(data / file) == config[key]) if (data / file).is_file() else None
    all_scenes, fingerprints, records, errors = {}, {}, [], []
    recordings = {}
    results = dict(manifest_sha256=digest, source_matches=source, counts=manifest["counts"], splits={})
    for split in SPLITS:
        seen, scenes, pairs = set(), set(), Counter()
        counts = Counter()
        for shard in tqdm(manifest["splits"][split], desc=f"Check faults, gates and SSD index {split}"):
            path = cache / split / shard["file"]
            base = index / split / path.name
            try:
                meta = read(path.parent / (path.stem.rsplit("-", 1)[0] + ".json"))
                scene = meta["scene"]
                recordings.setdefault(scene.split("|")[0], set()).add(split)
                require(shard in meta["shards"], "Shard missing from scene metadata")
                scenes.add(scene)
                require(all_scenes.setdefault(scene, split) == split, "Scene shared across splits")
                table = read(base.with_suffix(".json"))
                require(path.stat().st_size == shard["bytes"], "Shard size mismatch")
                if path.stat().st_mtime_ns != table["source_mtime"]:
                    counts["mtime_changes"] += 1
                binary = base.with_suffix(".bin").read_bytes()
                require(len(binary) == table["bytes"], "Encoder binary size mismatch")
                with tarfile.open(path, "r:") as archive:
                    require(len(archive.getmembers()) == len(table["rows"]) == shard["count"], "View count mismatch")
                    for member, entry in zip(archive.getmembers(), table["rows"]):
                        fid = entry["id"]
                        try:
                            require(member.isfile() and member.name == f"{fid}.npz" and
                                    [member.offset_data, member.size] == entry["stage2"], "Index offset mismatch")
                            row = unpack_record(archive.extractfile(member).read())
                            require(row["frame_id"] == fid and fid not in seen, "Wrong or duplicate view ID")
                            require(len(row["fine_zyx"]) == entry["sites"], "Gate count differs from index")
                            values = check_view(row, split, config["seed"])
                            for name, array in (("radar", row["filtered_radar"].numpy()),
                                                ("clean", voxel_cells(row["full_clean_xyz"])),
                                                ("faulty", voxel_cells(row["faulty_xyz"]))):
                                start, size = entry[name]
                                require(array.tobytes() == binary[start:start + size], f"{name} encoder index differs")
                            seen.add(fid)
                            pairs[int(fid) // 2] += 1
                            other = fingerprints.setdefault(values["clean_hash"], (split, fid))
                            if other[0] != split:
                                errors.append(dict(split=split, scene=scene, view=fid, error=f"Identical clean scan to {other}"))
                            records.append(dict(split=split, scene=scene, **values))
                            for k, v in values.items():
                                if isinstance(v, int):
                                    counts[k] += v
                            counts[side(fid)] += 1
                            counts[values["fault"]] += 1
                            counts["views_with_observed_in_gate"] += int(values["observed_in_gate"] > 0)
                            counts["views_no_radar_cell_in_gate"] += int(not values["radar_cells_in_gate"])
                            counts["views_no_positive"] += int(not values["missing_in_gate"])
                        except Exception as exc:
                            errors.append(dict(split=split, shard=path.name, view=fid, error=str(exc)))
            except Exception as exc:
                errors.append(dict(split=split, shard=path.name, error=str(exc)))
        for s in ("front", "rear"):
            if counts[s] != manifest["counts"][split][s]:
                errors.append(dict(split=split, error=f"Incomplete {s} count"))
        results["splits"][split] = dict(counts, scenes=len(scenes), views=len(seen),
            paired_frames=sum(n == 2 for n in pairs.values()), single_views=sum(n == 1 for n in pairs.values()),
            coverage=ratio(counts["missing_in_gate"], counts["missing_non_ground"]),
            prevalence=ratio(counts["missing_in_gate"], counts["gate"] - counts["observed_in_gate"]))
        print(f"{split} | {len(seen):,} verified views | {counts['observed_in_gate']:,} observed sites inside gates")
    results["errors"] = len(errors)
    results["recording_prefixes_spanning_splits"] = {
        k:sorted(v) for k,v in recordings.items() if len(v) > 1}
    csv_rows(out / "cache_errors.csv", errors)
    csv_rows(out / "cache_views.csv", records)
    write_json(out / "cache.json", results)
    require(not errors, f"{len(errors)} cache errors. See cache_errors.csv before interpreting model results")
    return results
