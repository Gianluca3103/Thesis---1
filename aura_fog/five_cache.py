"""Derive five-sweep AEVA records from the original known-sector cohort."""
from collections import Counter
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from tqdm import tqdm
from HDD_Model.shards import ShardRows, SceneWriter, pack_record, write_json
from HDD_Model.ssd_cache import index_shard
from .r2_fov import check_scenes
from .r2_compare import OriginalGate, gate_keys, raw, read, sha256
from .r2_metrics import require

RUN = "aeva5_FOV_R2"


def latest_five(points):
    age = points[:, 6]
    require(np.all((age >= -19) & (age <= 0) & (age == np.floor(age))), "Invalid sweep ages")
    return points[age >= -4]


def sector(row, split, seed):
    clean = row["full_clean_xyz"].numpy()
    fraction = int(row["fault_kind"].rsplit("_", 1)[1])/100
    key = raw.frame_seed(seed, split, row["frame_id"])
    keep = raw.kept_points(clean, fraction, key)
    require(np.array_equal(clean[keep], row["faulty_xyz"].numpy()), "FOV mismatch")
    return keep, raw.partial_azimuth_region(clean, fraction, key)


def convert(row, split, gate):
    fid = row["frame_id"]
    time, side = divmod(int(fid) % 10000, 2)
    points = gate.history.at(time, raw.RADARS[side], gate.shift, raw.ORIENTATIONS[side])
    require(points is not None, f"Missing history {fid}")
    old = raw.filter_and_crop(torch.from_numpy(points), min_radar_voxels=6)
    require(torch.equal(old, row["filtered_radar"]), f"Source radar mismatch {split}/{fid}")
    keep, region = sector(row, split, gate.cfg["seed"])
    points = latest_five(points)
    if not len(points):
        return "empty_radar", None
    sites = raw.gate_coordinates(points, region, gate.coverage[side])
    if not len(sites):
        return "empty_gate", None
    require(np.isin(gate_keys(sites), gate_keys(row["fine_zyx"].numpy())).all(),
            f"New gate outside parent at {fid}")
    radar = raw.filter_and_crop(torch.from_numpy(points), min_radar_voxels=6).numpy()
    if not len(radar):
        return "empty_radar", None
    return ("front", "rear")[side], pack_record(
        fid, row["full_clean_xyz"].numpy(), keep, row["clean_ground_mask"].numpy(),
        radar, sites, row["fault_kind"], compressed=True)


def prepare(work, data):
    torch.set_num_threads(1)
    source, dest = work/"cache", work/RUN/"cache"
    parent = read(source/"manifest.json")
    cfg = parent["config"]
    require(cfg["lidar_family"] == "aeva" and cfg["source_index"] == sha256(data/"dataset.json")
            and cfg["source_availability"] == sha256(data/"available_data.json"),
            "AURA dataset differs from the original AEVA cache")
    scenes = check_scenes(source, parent)
    config = dict(cfg, sweeps=5, parent_sha256=sha256(source/"manifest.json"), five_version=1)
    dest.mkdir(exist_ok=True, parents=True)
    plan = dest/"plan.json"
    if plan.exists():
        require(read(plan) == config, "Five-sweep plan changed")
    else:
        write_json(plan, config)
    manifest = dict(config=config, splits={}, counts={})
    for split in raw.SPLITS:
        folder = dest/split
        folder.mkdir(exist_ok=True)
        dataset = raw.FZIAURADataset(data, split=split, cache_scenes=False)
        gate = OriginalGate(dataset, cfg)
        rows = ShardRows(source, split)
        counts, shards = Counter(front=0, rear=0), []
        for shard in tqdm(rows.shards, desc="Five sweeps "+split, unit="shard"):
            stem = Path(shard["file"]).stem
            index = int(stem.split("-")[1])
            scene = scenes[split][index]
            commit = folder/(stem+".json")
            if not commit.exists():
                require(shutil.disk_usage(folder).free > 5*2**30, "Low space on SSD2. Free space and resume.")
                require(dataset.scene_ids[index] == scene, "Scene changed")
                if gate.scene != scene:
                    gate.load(index, scene)
                stats, skipped = Counter(), {}
                rows_for_shard = ShardRows(source, split)
                rows_for_shard.shards = [shard]
                with SceneWriter(folder, stem, 512*2**20) as writer:
                    for row in rows_for_shard:
                        fid = row["frame_id"]
                        require(int(fid)//10000 == index, "Scene mismatch")
                        reason, blob = convert(row, split, gate)
                        stats[reason] += 1
                        if blob is None:
                            skipped[fid] = reason
                        else:
                            writer.add(fid, blob)
                write_json(commit, dict(scene=scene, counts=dict(stats), skipped=skipped, shards=writer.files))
            record = read(commit)
            require(record["scene"] == scene and sum(record["counts"].values()) == shard["count"]
                    and sum(s["count"] for s in record["shards"])+len(record["skipped"]) == shard["count"],
                    "Incomplete five-sweep shard")
            counts.update(record["counts"])
            shards.extend(record["shards"])
        require(shards and sum(counts.values()) == len(rows), "Incomplete split")
        print(split, dict(counts))
        manifest["splits"][split], manifest["counts"][split] = shards, dict(counts)
    write_json(dest/"manifest.json", manifest)
    root = dest.parent/"ssd_index"/sha256(dest/"manifest.json")
    for split, shards in manifest["splits"].items():
        folder = root/split
        folder.mkdir(exist_ok=True, parents=True)
        seen = set()
        for shard in tqdm(shards, desc="Index "+split):
            for entry in index_shard(dest/split/shard["file"], folder, shard):
                require(entry["id"] not in seen, "Duplicate frame")
                seen.add(entry["id"])


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
