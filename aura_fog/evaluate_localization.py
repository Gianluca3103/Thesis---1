"""Fit on training scenes, set thresholds on validation, score frozen rules on test."""
import argparse
import csv
from pathlib import Path
import tempfile

import numpy as np

from .localization import FEATURES, Fusion, Grid, Healthy
from .localization_data import LEVELS, extract, read_chunks, schedule
from .localization_report import write_report
from vod_fog.cache import _atomic, _json


def examples(healthy, paths):
    for views, x, labels in read_chunks(paths):
        sides = np.array([int(frame) % 2 for _, frame, _ in views])
        features = np.array([[healthy.features(side, level) for level in view]
                             for side, view in zip(sides, x)])
        yield sides, features, labels


def fit(grid, paths, args, folder):
    healthy = Healthy(grid)
    for views, x, _ in read_chunks(paths, with_labels=False):
        for (_, frame, _), conditions in zip(views, x):
            healthy.update(int(frame) % 2, conditions[0])
    healthy.finish()
    n = sum(len(v) for _, v in paths) * len(LEVELS) * grid.size
    if args.xgboost_all:
        size = n
        print(f"XGBoost only | all {n:,} training tiles | feature matrix "
              f"{n * len(FEATURES) * 4 / 2**30:.2f} GiB", flush=True)
    else:
        size = min(n, args.fit_tiles)
        selection = np.sort(np.random.default_rng(args.seed).choice(n, size, replace=False))
    data = np.empty((size, len(FEATURES)), dtype=np.float32)
    y = np.empty(size, dtype=bool)
    start = offset = 0
    for _, features, labels in examples(healthy, paths):
        flat = features.reshape(-1, len(FEATURES))
        end = offset + len(flat)
        if args.xgboost_all:
            stop, idx = end, slice(None)
        else:
            stop = np.searchsorted(selection, end)
            idx = selection[start:stop] - offset
        data[start:stop] = flat[idx]
        y[start:stop] = labels.reshape(-1, 3)[idx, 1] > 0
        start, offset = stop, end
    if start != len(y) or offset != n:
        raise RuntimeError("Incomplete fit sample")
    print(f"Fitting strategy 5 on {len(y):,} training tiles | {y.sum():,} positive", flush=True)
    model = Fusion()
    if args.xgboost_all:
        model.fit_xgboost_only(data, y, args.seed, args.workers)
    else:
        model.fit(data, y, args.seed, args.workers)
    model.save(folder, healthy)
    return healthy, model


SCALE = 10000
POLICIES = {"iou": 1., "healthy_1pct": .01, "healthy_5pct": .05, "healthy_10pct": .10}


def histograms(healthy, model, paths):
    # One histogram per method, direction and level. Retain all equal scores together.
    result = {}
    for sides, x, labels in examples(healthy, paths):
        values = model.scores(x.reshape(-1, len(FEATURES)))
        for name, scores in values.items():
            if name not in result:
                result[name] = np.zeros((2, 5, 5, SCALE + 2), dtype=np.int64)
            if not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1:
                raise ValueError(f"Invalid scores from {name}")
            scores = np.floor(scores.astype(float) * SCALE).astype(int).reshape(x.shape[:-1])
            for side in np.unique(sides):
                mask = sides == side
                for level in LEVELS:
                    idx = scores[mask, level].ravel()
                    clean, missing, supported = labels[mask, level].reshape(-1, 3).T
                    weights = [missing > 0, missing == 0, (missing == 0) & (clean > 0),
                               missing, supported]
                    for j, w in enumerate(weights):
                        result[name][side, level, j] += np.bincount(
                            idx, w, minlength=SCALE + 2).astype(np.int64)
    return result


def cumulative(hist):
    return np.cumsum(hist[:, ::-1], axis=1)[:, ::-1]


def select(per_level):
    tp, fp, healthy_fp, _, _ = cumulative(per_level.sum(0))
    if not tp[0] or not healthy_fp[0]:
        raise ValueError("Validation needs both affected tiles and intact surfaces")
    iou = tp / (tp[0] + fp)
    # Threshold 1.0001 closes all tiles. Ties prefer the higher cutoff.
    cutoffs = {}
    def choose(mask):
        legal = mask & (np.arange(len(tp)) > 0)
        best = np.flatnonzero(legal & (iou == iou[legal].max()))[-1]
        return int(best)

    for policy, budget in POLICIES.items():
        cutoffs[policy] = choose(healthy_fp <= budget * healthy_fp[0])
    by_level = np.stack([cumulative(h)[2] for h in per_level])
    cutoffs["each_level_5pct"] = choose((by_level <= .05 * by_level[:, :1]).all(0))
    cutoffs["each_level_1pct"] = choose((by_level <= .01 * by_level[:, :1]).all(0))
    return cutoffs


def ratio(a, b):
    return float(a / b) if b else None


def metrics(counts, cutoff):
    tp, fp, healthy_fp, covered, supported_covered = map(int, counts[:, cutoff])
    pos, neg, intact, missing, supported = map(int, counts[:, 0])
    fn, tn = pos - tp, neg - fp
    return dict(threshold=cutoff / SCALE, tp=tp, fp=fp, fn=fn, tn=tn,
                tile_iou=ratio(tp, tp + fp + fn), precision=ratio(tp, tp + fp),
                recall=ratio(tp, pos), accuracy=ratio(tp + tn, pos + neg),
                healthy_activation=ratio(healthy_fp, intact), healthy_fp=healthy_fp,
                healthy_tiles=intact, activation=ratio(tp + fp, pos + neg),
                voxel_coverage=ratio(covered, missing), covered=covered, missing=missing,
                supported_coverage=ratio(supported_covered, supported),
                joint_coverage=ratio(supported_covered, missing),
                empty_tile_fp=fp - healthy_fp,
                supported_covered=supported_covered, supported_missing=supported)


def report(histograms, cutoffs, split):
    rows = []
    for name, h in histograms.items():
        for side, sides in [("all", h), ("front", h[:1]), ("rear", h[1:])]:
            grouped = sides.sum(0)
            for level in ["all", *LEVELS]:
                hist = grouped.sum(0) if level == "all" else grouped[level]
                counts = cumulative(hist)
                for policy, cut in cutoffs[name].items():
                    rows.append(dict(split=split, side=side, level=level, method=name,
                                     policy=policy, **metrics(counts, cut)))
    return rows


def percent(x):
    return f"{100 * x:6.2f}%" if x is not None else "     --"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--metres", type=float, default=2., choices=(.5, 1., 2.))
    p.add_argument("--fit-tiles", type=int, default=500_000)
    p.add_argument("--xgboost-all", action="store_true",
                   help="Train only XGBoost with every training tile on the 2 m grid")
    p.add_argument("--reserve-gib", type=float, default=20)
    p.add_argument("--temporal-pilot", action="store_true", help="Single local scene only")
    args = p.parse_args()
    if args.xgboost_all and args.metres != 2:
        p.error("Full XGBoost uses the 2 m grid")
    if (args.workers < 1 or args.fit_tiles < 1 or not np.isfinite(args.reserve_gib)
            or args.reserve_gib < 0 or args.out.resolve().is_relative_to(args.cache.resolve())):
        p.error("Check output path, worker count, training sample size and free space reserve")
    import xgboost as xgb
    views, config = schedule(args.cache, args.temporal_pilot)
    mode = "single-scene-temporal-pilot" if args.temporal_pilot else "scene-split"
    grid = Grid(args.metres)
    work = args.out / f"{mode}-{grid.metres:g}m"
    counts = {s: len(v) for s, v in views.items()}
    if args.xgboost_all and not args.temporal_pilot and counts != dict(train=21422, val=2701, test=2643):
        print(f"View totals differ from the original 26,766 views. Using the full supplied cache {counts}.")
    print(f"AEVA {mode} | {grid.metres:g} m tiles | L0-L4 | views {counts}", flush=True)
    paths = extract(args.cache, grid, work / "features", views, config, args.workers, args.reserve_gib)
    folder = Path(tempfile.mkdtemp(dir=work, prefix="all-xgb-" if args.xgboost_all else "results-"))
    print(f"Writing to {folder.resolve()}", flush=True)
    healthy, model = fit(grid, paths["train"], args, folder)
    print("Selecting cutoffs on validation only", flush=True)
    validation = histograms(healthy, model, paths["val"])
    cutoffs = {name: select(h.sum(0)) for name, h in validation.items()}
    _atomic(folder / "thresholds.json", _json({name: {policy: c / SCALE for policy, c in d.items()}
                                               for name, d in cutoffs.items()}))
    rows = report(validation, cutoffs, "val")
    print("Evaluating frozen thresholds on held-out views", flush=True)
    rows.extend(report(histograms(healthy, model, paths["test"]), cutoffs, "test"))
    with (folder / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _atomic(folder / "report.json", _json(dict(mode=mode, views=counts, cache_config=config,
            seed=args.seed, tile_metres=grid.metres, fit_tiles_limit=None if args.xgboost_all else args.fit_tiles,
            train_tiles=counts["train"] * 5 * grid.size if args.xgboost_all else
                        min(counts["train"] * 5 * grid.size, args.fit_tiles),
            xgboost=xgb.__version__, metrics=rows)))
    write_report(folder, healthy, model, paths["test"], rows, mode, cutoffs, SCALE)
    print("Test | pooled L0-L4 | tile scores and missing voxel coverage")
    print("Method       Val policy      Cutoff    IoU       P       R    Healthy   Cover   Radar   Joint")
    for r in rows:
        if r["side"] == r["level"] == "all" and r["split"] == "test":
            print(f'{r["method"]:12} {r["policy"]:14} {r["threshold"]:7.4f} ' +
                  " ".join(percent(r[k]) for k in ("tile_iou", "precision", "recall",
                                                   "healthy_activation", "voxel_coverage",
                                                   "supported_coverage", "joint_coverage")))
    print("Healthy = activation on intact surfaces. Radar = coverage of radar-supported missing voxels.")
    print("Joint = flagged and radar-supported / all missing voxels. No points have been added.")
    if args.xgboost_all:
        from .gate_audit import audit
        audit(args.cache, healthy, model, paths["test"], cutoffs["5_xgboost"], folder, args.workers)
    print(f"Results | {folder.resolve()}")


if __name__ == "__main__":
    main()
