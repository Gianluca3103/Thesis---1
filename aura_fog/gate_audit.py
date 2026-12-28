"""Read-only exposure audit for the 2 m XGBoost masks on held-out AEVA views."""
from concurrent.futures import ProcessPoolExecutor
import csv

import numpy as np

from .localization import FEATURES, Grid, Radar, keys
from .evaluate_localization import SCALE, examples, ratio
from vod_fog.cache import _atomic, _json


def tile_sites(grid):
    flat = np.arange(160 * 160 * 16, dtype=np.int32)
    return np.argsort(grid.tile(flat), kind="stable").reshape(grid.size, -1).astype(np.int32)


def opportunities(grid, radar, sites, masks, observed):
    """Count unobserved, radar-supported sites in each flagged tile, without labels."""
    union = np.any(masks, axis=0)
    supported = radar.supported(sites[union].ravel())
    counts = []
    for keep, occupied in zip(masks, observed):
        open_sites = np.setdiff1d(supported, occupied, assume_unique=True)
        counts.append(grid.count(open_sites) * keep)
    return np.array(counts)


def measure(job):
    root, views, scores, labels, cuts = job
    grid = Grid(2)
    sites = tile_sites(grid)
    result = []
    for (split, frame, scene), s, counts in zip(views, scores, labels):
        with np.load(root / "inputs" / split / f"{frame}.npz", allow_pickle=False) as d:
            radar = Radar(grid, d["radar"])
            pool = d["xyz"]
            observed = [np.unique(keys(pool[np.cumsum(d[f"L{l}_delta"], dtype=np.int32)]))
                        for l in range(5)]
        candidates = opportunities(grid, radar, sites, s >= min(cuts.values()), observed)
        clean, missing, supported = counts.transpose(2, 0, 1)
        if np.any((s >= min(cuts.values())) & (supported > candidates)):
            raise ValueError(f"Candidate support disagrees with cached labels at {frame}")
        intact = (missing == 0) & (clean > 0)
        for policy, threshold in cuts.items():
            flag = s >= threshold
            features = [flag & (missing > 0), flag & (missing == 0), ~flag & (missing > 0),
                        flag & intact, intact, flag & (clean == 0), missing, supported,
                        flag * missing, flag * supported, candidates * flag,
                        candidates * flag * intact, candidates * flag * (clean == 0),
                        flag & intact & (candidates > 0)]
            result.append((scene, int(frame) % 2, policy, np.stack(features).sum(2).T))
    return result


FIELDS = ("tp", "fp", "fn", "intact_fp", "intact_tiles", "empty_fp", "missing",
          "supported_missing", "covered", "joint", "candidates", "intact_candidates",
          "empty_candidates", "intact_tiles_with_candidates")


def summarize(v):
    d = dict(zip(FIELDS, map(int, v)))
    return dict(**d, tile_iou=ratio(d["tp"], d["tp"] + d["fp"] + d["fn"]),
                intact_rate=ratio(d["intact_fp"], d["intact_tiles"]),
                exposed_intact_rate=ratio(d["intact_tiles_with_candidates"], d["intact_tiles"]),
                coverage=ratio(d["covered"], d["missing"]),
                joint_coverage=ratio(d["joint"], d["missing"]),
                non_target_candidates=d["candidates"] - d["joint"])


def bootstrap(scenes):
    # Resample entire scenes, keeping levels, directions and neighbouring timestamps together.
    if len(scenes) < 2:
        return None
    rng = np.random.default_rng(42)
    weights = rng.multinomial(len(scenes), np.full(len(scenes), 1 / len(scenes)), size=2000)
    draws = [summarize(row) for row in weights @ scenes]
    return {k: np.percentile([r[k] for r in draws if r[k] is not None], [2.5, 97.5]).tolist()
            for k in ("tile_iou", "intact_rate", "coverage", "joint_coverage")
            if any(r[k] is not None for r in draws)}


def audit(root, healthy, model, paths, cuts, folder, workers):
    print("Checking unobserved sites permitted by the cached radar and each mask", flush=True)
    totals = {}
    with ProcessPoolExecutor(workers) as pool:
        for start in range(0, len(paths), workers * 2):
            batch = paths[start:start + workers * 2]
            jobs = []
            for (_, views), (_, x, labels) in zip(batch, examples(healthy, batch)):
                probs = model.scores(x.reshape(-1, len(FEATURES)))["5_xgboost"]
                scores = np.floor(probs.astype(float) * SCALE).reshape(x.shape[:-1])
                jobs.append((root, views, scores, labels, cuts))
            for result in pool.map(measure, jobs):
                for scene, side, policy, counts in result:
                    key = (scene, side, policy)
                    if key not in totals:
                        totals[key] = np.zeros_like(counts, dtype=np.int64)
                    totals[key] += counts
            print(f"Gate audit | {start + len(batch)}/{len(paths)} test chunks", flush=True)

    intervals, rows = {}, []
    for policy in cuts:
        by_scene = {}
        all_counts = np.zeros((2, 5, len(FIELDS)), np.int64)
        for (scene, side, name), counts in totals.items():
            if name == policy:
                all_counts[side] += counts
                by_scene[scene] = by_scene.get(scene, 0) + counts.sum(0)
        intervals[policy] = bootstrap(np.array(list(by_scene.values())))
        for scene, v in by_scene.items():
            rows.append(dict(policy=policy, scene=scene, side="all", level="all", **summarize(v)))
        for direction, counts in (("all", all_counts.sum(0)), ("front", all_counts[0]), ("rear", all_counts[1])):
            for level in ("all", 0, 1, 2, 3, 4):
                values = summarize(counts.sum(0) if level == "all" else counts[level])
                rows.append(dict(policy=policy, scene="all", side=direction, level=level, **values))
                if direction == "all" and level in ("all", 0, 4):
                    print(f'{policy:15} {str(level):3} | eligible missing {values["joint"]:,}/{values["missing"]:,}'
                          f' | flagged intact tiles {values["intact_fp"]:,}/{values["intact_tiles"]:,}'
                          f' | intact tiles with openings {values["intact_tiles_with_candidates"]:,}'
                          f' | openings in empty tiles {values["empty_candidates"]:,}')
    with (folder / "gate_audit.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _atomic(folder / "scene_bootstrap_95.json", _json(intervals))
    print("Openings count candidate voxels only. No reconstruction or point deletion was performed.")
