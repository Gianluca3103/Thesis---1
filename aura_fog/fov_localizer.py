"""Train only the 2 m tile localizer, using native AEVA partial-loss records."""

import numpy as np
from tqdm import tqdm

from .evaluate_localization import SCALE, cumulative, metrics, select
from .localization import Fusion, Radar, keys
from .r2_metrics import GRID, require
from vod_fog.cache import _atomic, _json

POLICIES = ("iou", "healthy_1pct")
X, Y = (np.indices((GRID.n, GRID.n)).reshape(2, -1) + .5) * GRID.metres
Y = Y - 16
ANGLES = np.arctan2(Y, X)
HALF = np.arcsin(np.minimum(1, (GRID.metres / np.sqrt(2)) / GRID.r))
FEATURES = ("rear", "x", "y", "range", "lidar_points", "lidar_voxels", "radar_voxels",
            "persistence", "rcs", "lidar_near", "radar_near", "radar_lidar_ratio",
            "gap_left", "gap_right", "rays_in_tile_angle", "rays_in_2deg")


def features(xyz, radar, side):
    """No clean reference, fault type, seed, injector mask or pre-clipped gate."""
    require(xyz.ndim == 2 and xyz.shape[1] == 3 and np.isfinite(xyz).all() and len(xyz),
            "Expected nonempty measured XYZ")
    k = keys(xyz)
    density = GRID.count(np.unique(k))
    r = Radar(GRID, radar)
    # Forward and rear views both have x >= 0 in view coordinates. Search
    # directions in the entire measured cloud, including outside this tile.
    rays = np.sort(np.arctan2(xyz[:, 1], xyz[:, 0]).astype(float))
    index = np.searchsorted(rays, ANGLES)
    padded = np.r_[-np.pi / 2, rays, np.pi / 2]
    def hits(width):
        return np.searchsorted(rays, ANGLES + width) - np.searchsorted(rays, ANGLES - width)
    data = np.column_stack((np.full(GRID.size, side), X, Y, GRID.r, GRID.count(k), density,
                            r.density, r.persistence, r.rcs, GRID.surroundings(density),
                            GRID.surroundings(r.density), r.density / (density + 1),
                            ANGLES - padded[index], padded[index + 1] - ANGLES,
                            hits(HALF), hits(np.deg2rad(1)))).astype("f4")
    require(data.shape == (GRID.size, len(FEATURES)) and np.isfinite(data).all(), "Bad FOV features")
    return data


def truth(row):
    clean = np.unique(keys(row["full_clean_xyz"].numpy()))
    observed = np.unique(keys(row["faulty_xyz"].numpy()))
    missing = np.setdiff1d(clean, observed, assume_unique=True)
    require(len(clean) == len(observed) + len(missing), "FOV faults should only remove points")
    return clean, observed, missing


def train(rows, threads):
    data = np.empty((len(rows), GRID.size, len(FEATURES)), dtype="f4")
    labels = np.empty(data.shape[:2], dtype=bool)
    n = 0
    for n, row in enumerate(tqdm(rows, desc="FOV training features", unit="view"), 1):
        data[n-1] = features(row["faulty_xyz"].numpy(), row["filtered_radar"].numpy(),
                              int(row["frame_id"]) % 2)
        labels[n-1] = GRID.count(truth(row)[2]) > 0
    require(n == len(rows), "Incomplete FOV training records")
    print(f"Fitting FOV XGBoost | {labels.size:,} train tiles | {labels.sum():,} damaged")
    model = Fusion()
    model.fit_xgboost_only(data.reshape(-1, data.shape[-1]), labels.ravel(), 3103, threads)
    return model.booster


def predict(booster, xyz, radar, side):
    p = booster.inplace_predict(features(xyz, radar, side))
    require(p.shape == (GRID.size,) and ((p >= 0) & (p <= 1)).all(), "Invalid tile scores")
    return np.floor(p.astype(float) * SCALE).astype(int)


def calibrate(rows, booster):
    hist = np.zeros((1, 5, SCALE + 2), dtype=np.int64)
    n = 0
    for n, row in enumerate(tqdm(rows, desc="Calibrating XGBoost on FOV validation", unit="view"), 1):
        score = predict(booster, row["faulty_xyz"].numpy(), row["filtered_radar"].numpy(),
                        int(row["frame_id"]) % 2)
        clean, _, lost = truth(row)
        missing = GRID.count(lost)
        intact = (missing == 0) & (GRID.count(clean) > 0)
        for j, weight in enumerate((missing > 0, missing == 0, intact, missing)):
            hist[0, j] += np.bincount(score, weight, minlength=SCALE+2).astype(np.int64)
    require(n == len(rows), "Incomplete FOV validation records")
    chosen = select(hist)
    report = {}
    for name in POLICIES:
        # Radar gating is evaluated downstream. Omit support fields from the tile-only report.
        m = metrics(cumulative(hist[0]), chosen[name])
        report[name] = {k: m[k] for k in ("threshold", "tile_iou", "precision", "recall",
                                         "healthy_activation", "voxel_coverage", "tp", "fp", "fn")}
    return report


def localizer(folder, train_rows, val_rows, threads):
    import xgboost as xgb
    from .r2_compare import read, sha256
    path, report = folder/"fov_xgb.ubj", folder/"validation.json"
    if not path.is_file():
        booster = train(train_rows, threads)
        _atomic(path, booster.save_raw(raw_format="ubj"))
    digest = sha256(path)
    booster = xgb.Booster(params={"nthread": 1})
    booster.load_model(path)
    booster.set_param({"nthread": 1, "device": "cpu"})
    require(booster.num_features() == len(FEATURES), "Wrong localizer feature set")
    if not report.is_file():
        result = dict(sha256=digest, features=FEATURES, validation=calibrate(val_rows, booster))
        _atomic(report, _json(result))
    result = read(report)
    require(result["sha256"] == digest and result["features"] == list(FEATURES),
            "FOV model or validation report changed")
    for policy, m in result["validation"].items():
        print(f"Validation {policy} | cutoff {m['threshold']:.4f} | tile IoU {m['tile_iou']:.2%} "
              f"| missing voxels covered {m['voxel_coverage']:.2%} | intact tiles flagged "
              f"{m['healthy_activation']:.2%}")
    return booster, result
