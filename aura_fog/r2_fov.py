"""Evaluate the frozen R2 model with known or inferred partial-loss locations.

Only the original AEVA Stage II cache, radar files and model artifacts are used.
The predicted arms run before reading the known gate. A common per-view noise
field on full radar support pairs each shared voxel across all denoising calls.
"""
import argparse
from itertools import islice
from pathlib import Path
import shutil

import numpy as np
import torch
from tqdm import tqdm

from HDD_Model.shards import ShardRows
from models.radar_lidar_stage2.fault_only_gate import fault_only_coordinates
from vod_fog.cache import _atomic, _json, _sha
from .fov_localizer import POLICIES, SCALE, localizer, predict, truth
from .fov_metrics import ARMS, INPUT, KNOWN, LEARNED, area_mask, finish, score
from .localization import keys
from .r2_compare import EMPTY, OriginalGate, Reconstructor, gate_keys, raw, read, sha256
from .r2_metrics import GRID, TOTAL, mask, require


def reconstruct(fid, xyz, radar, sites, indices, noise, recon, occupied):
    if not len(indices):
        return EMPTY, EMPTY
    chosen = sites[indices]
    gate = gate_keys(chosen)
    valid = ~occupied[gate]
    if not valid.any():
        return EMPTY, EMPTY
    eps = noise[torch.as_tensor(indices, dtype=torch.long, device=noise.device)]
    allowed, predicted = recon.predict(fid, xyz, radar, chosen, eps)
    require(np.array_equal(allowed, valid), f"R2 voxelization differs for {fid}")
    return gate[valid], gate[valid & predicted]


def inferred(fid, xyz, radar, sites, flags, noise, recon):
    """No clean cloud or known locations enter these calls, even for empty masks."""
    occupied = mask(np.unique(keys(xyz)))
    tile = GRID.tile(gate_keys(sites))
    outputs = {}
    for arm, active in flags.items():
        idx = np.flatnonzero(active[tile])
        outputs[arm] = reconstruct(fid, xyz, radar, sites, idx, noise, recon, occupied)
    return outputs


def known_indices(sites, known, region):
    # Check that the *original* inward boundary rule and the rebuilt full
    # radar support reproduce the cached gate byte for byte in the same order.
    support = np.zeros(raw.SHAPE, bool)
    support[tuple(sites.T)] = True
    expected = fault_only_coordinates(support, region).numpy()
    require(np.array_equal(expected, known), "Original sector and cached R2 gate disagree")
    index = np.full(TOTAL, -1, np.int32)
    index[gate_keys(sites)] = np.arange(len(sites))
    selected = index[gate_keys(known)]
    require((selected >= 0).all(), "Cached R2 site outside full radar support")
    return selected


def evaluate(row, scene, seed, gate, booster, thresholds, recon, *, split="test"):
    fid = row["frame_id"]
    side = int(fid) % 2
    xyz, radar = row["faulty_xyz"].numpy(), row["filtered_radar"].numpy()
    scores = predict(booster, xyz, radar, side)
    flags = {arm: scores >= round(SCALE * thresholds[policy]["threshold"])
             for arm, policy in zip(LEARNED, POLICIES)}
    sites = gate(scene, fid, radar)
    noise = recon.noise(fid, len(sites))
    predictions = inferred(fid, xyz, radar, sites, flags, noise, recon)

    # Only the control, consistency checks and scoring can use injector data.
    clean_xyz = row["full_clean_xyz"].numpy()
    fault = row["fault_kind"]
    require(fault in raw.PARTIAL_ONLY_TYPES, f"Unexpected fault type {fault}")
    fraction = int(fault.rsplit("_", 1)[1]) / 100
    fault_seed = raw.frame_seed(seed, split, fid)
    keep = raw.kept_points(clean_xyz, fraction, fault_seed)
    require(np.array_equal(clean_xyz[keep], xyz), f"Cannot reproduce cached FOV damage at {fid}")
    region = raw.partial_azimuth_region(clean_xyz, fraction, fault_seed)
    idx = known_indices(sites, row["fine_zyx"].numpy(), region)
    clean, observed, missing = truth(row)
    predictions[INPUT] = (EMPTY, EMPTY)
    predictions[KNOWN] = reconstruct(fid, xyz, radar, sites, idx, noise, recon, mask(observed))
    ng = np.unique(keys(row["non_ground_xyz"].numpy()))
    counts = score(observed, clean, missing, ng, area_mask(region), gate_keys(sites), predictions, flags)
    return dict(frame=fid, scene=scene, side=("front", "rear")[side], fault=fault, arms=counts)


def check_scenes(cache, manifest):
    seen = {}
    mapping = {}
    for split in raw.SPLITS:
        mapping[split] = {}
        for shard in manifest["splits"][split]:
            name = shard["file"].rsplit("-", 1)[0]
            idx = int(name.split("-")[1])
            if idx not in mapping[split]:
                scene = read(cache/split/(name+".json"))["scene"]
                require(seen.setdefault(scene, split) == split, f"Overlapping scene {scene}")
                mapping[split][idx] = scene
        require(mapping[split], f"Missing {split} scenes")
    return mapping


def run(args):
    import xgboost as xgb
    torch.set_num_threads(1)
    require(torch.cuda.is_available(), "Use the Stage II CUDA environment")
    cache = args.work/"cache"
    manifest = read(cache/"manifest.json")
    cfg = manifest["config"]
    require(cfg["lidar_family"] == "aeva" and cfg["source_index"] == sha256(args.data/"dataset.json")
            and cfg["source_availability"] == sha256(args.data/"available_data.json"),
            "Raw AEVA dataset does not match the Stage II cache")
    scene_ids = check_scenes(cache, manifest)
    rows = {s: ShardRows(cache, s) for s in raw.SPLITS}
    sizes = {s:len(r) for s, r in rows.items()}
    print(f"AEVA FOV | disjoint scenes | {sizes} | train XGBoost only")
    dataset = raw.FZIAURADataset(args.data, split="test", cache_scenes=False)
    gate = OriginalGate(dataset, cfg)
    recon = Reconstructor(args.work, torch.device("cuda"))
    modules = ("fov_localizer", "fov_metrics", "r2_fov", "r2_compare", "r2_metrics",
               "evaluate_localization", "localization")
    config = dict(manifest=sha256(cache/"manifest.json"), sizes=sizes, xgboost=xgb.__version__,
                  threads=args.threads, implementation={m:sha256(Path(__file__).with_name(m+".py"))
                                                      for m in modules})
    folder = args.work/"diagnostics"/("r2-fov-"+_sha(_json(config))[:12])
    folder.mkdir(parents=True, exist_ok=True)
    print(f"FOV-only localizer and validation report in {folder}")
    booster, model = localizer(folder, rows["train"], rows["val"], args.threads)
    total = min(args.limit or sizes["test"], sizes["test"])
    settings = dict(config=config, localizer=model, r2=recon.info, test_views=total,
                    noise="paired by XYZ on full radar support", limit=args.limit)
    tag = "test" if args.limit is None else "smoke"
    out = folder/(tag+"-"+_sha(_json(settings))[:12])
    counts = out/"counts"
    counts.mkdir(parents=True, exist_ok=True)
    _atomic(out/"settings.json", _json(settings))
    print(f"Paired FOV reconstruction | {total:,} test views | {out}")
    records, seen = [], set()
    with torch.no_grad():
        for row in tqdm(islice(rows["test"], total), total=total, desc="R2 known vs XGBoost", unit="view"):
            fid = row["frame_id"]
            scene = scene_ids["test"][int(fid)//10000]
            require(fid not in seen, "Duplicate test view")
            seen.add(fid)
            path = counts/(fid+".json")
            if path.exists():
                result = read(path)
                require(result["frame"] == fid and result["scene"] == scene
                        and result["fault"] == row["fault_kind"] and set(result["arms"]) == set(ARMS),
                        f"Unexpected saved counts {path}")
            else:
                require(shutil.disk_usage(out).free > 256*2**20, "Low disk space. Free space and resume.")
                result = evaluate(row, scene, cfg["seed"], gate, booster, model["validation"], recon)
                _atomic(path, _json(result))
            records.append(result)
    require(len(records) == total, "Incomplete test evaluation")
    finish(out, settings, records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--limit", type=int, help="Limit only test views for a separate smoke run")
    args = parser.parse_args()
    if args.threads < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Use positive limits and CPU thread counts")
    run(args)
