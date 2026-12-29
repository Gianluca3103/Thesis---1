"""Tile-level AURA AEVA fault localization. All inference features use one view."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.optimize import minimize
from scipy.special import expit
from scipy.spatial import cKDTree

from vod_fog.cache import MINIMUM, SHAPE, STEP


def keys(xyz):
    indices = ((xyz[:, :3] - MINIMUM) / STEP).astype(np.int32)
    np.clip(indices, 0, np.array(SHAPE, np.int32) - 1, out=indices)
    x, y, z = indices.T
    return (SHAPE[1] * x + y) * SHAPE[2] + z


def centers(k):
    cells = np.stack((k // (SHAPE[1]*SHAPE[2]), k // SHAPE[2] % SHAPE[1], k % SHAPE[2]), axis=1)
    return MINIMUM + (cells + 0.5) * (0.2, 0.2, 0.25)


@dataclass
class Grid:
    metres: float = 2.

    def __post_init__(self):
        if self.metres not in (0.5, 1, 2):
            raise ValueError("Choose 0.5, 1 or 2 metre tiles")
        # A partial tile along the far edges still contains valid cells.
        self.n = int(np.ceil(SHAPE[0] / (5 * self.metres)))
        self.size = self.n ** 2
        low = np.indices((self.n, self.n)).reshape(2, -1) * self.metres
        x, y = (low + np.minimum(low+self.metres, SHAPE[0]/5)) / 2
        y += MINIMUM[1]
        self.r = np.hypot(x, y)
        self.band = (self.r / 4).astype(int)
        self.sector = np.clip(np.floor((np.degrees(np.arctan2(y, x)) + 60) / 15), 0, 7).astype(int)
        self.bands = max(9, int(self.band.max())+1)
        self.polar = self.sector * self.bands + self.band

    def tile(self, k):
        # Assign by physical voxel centre, including the 0.5 m grid.
        xy = k // SHAPE[2]
        scale = int(self.metres * 10)
        return ((xy // SHAPE[1] * 2 + 1) // scale) * self.n + (xy % SHAPE[1] * 2 + 1) // scale

    def count(self, k):
        return np.bincount(self.tile(k), minlength=self.size)

    def surroundings(self, x):
        return uniform_filter(x.reshape(self.n, self.n).astype(float),
                              size=2 * round(2 / self.metres) + 1, mode="constant").ravel()


class Radar:
    """Cache only the radar data common to the five conditions of one view."""
    def __init__(self, grid, radar):
        self.grid = grid
        if (radar.ndim != 2 or radar.shape[1] != 7 or not np.isfinite(radar).all()
                or not np.isin(radar[:, 6], np.arange(-19, 1)).all()):
            raise ValueError("Expected finite 20-sweep AURA radar rows")
        k = keys(radar)
        unique = np.unique(k)
        self.tree = cKDTree(centers(unique))
        self.density = grid.count(unique)
        tile = grid.tile(k)
        tile_age = np.unique(tile * 20 - radar[:, 6].astype(np.int32))
        self.persistence = np.bincount(tile_age // 20, minlength=grid.size) / 20
        self.rcs = np.bincount(tile, radar[:, 3], minlength=grid.size) / np.maximum(
            1, np.bincount(tile, minlength=grid.size))

    def supported(self, k):
        d, _ = self.tree.query(centers(k), k=[6], distance_upper_bound=1.6 + 1e-9)
        return k[d[:, 0] <= 1.6 + 1e-9]


def observe(grid, lidar, radar):
    """The input is one observed XYZI and its radar. No labels, timestep or level."""
    if lidar.ndim != 2 or lidar.shape[1] != 4 or not np.isfinite(lidar).all():
        raise ValueError("Expected finite LiDAR XYZI")
    k = keys(lidar)
    unique = np.unique(k)
    tiles = grid.tile(k)
    points = np.bincount(tiles, minlength=grid.size)
    total = np.bincount(tiles, lidar[:, 3], minlength=grid.size)
    signal = total / np.maximum(points, 1)
    density = grid.count(unique)
    return np.column_stack((density, radar.density, radar.persistence, radar.rcs, points, signal,
                            grid.surroundings(density), grid.surroundings(radar.density))).astype("f4")


def targets(grid, clean, missing, radar):
    """Scoring only. Missing is the exact set difference before any echo removal."""
    return np.column_stack((grid.count(clean), grid.count(missing),
                            grid.count(radar.supported(missing)))).astype("i4")


def polar(grid, observed):
    # Annular mean signal and number of occupied voxels at or beyond this range.
    def pool(a):
        return np.bincount(grid.polar, a, minlength=8*grid.bands).reshape(8, grid.bands)

    hits = pool(observed[:, 4])
    strength = pool(observed[:, 4] * observed[:, 5])
    tail = np.cumsum(pool(observed[:, 0])[:, ::-1], axis=1)[:, ::-1]
    return hits, strength, tail


def radar_bin(radar):
    return np.minimum(8, np.floor(np.log2(1 + radar)).astype(int))


class Healthy:
    """L0 training-set reference profiles, separate for front and rear."""
    def __init__(self, grid):
        self.grid = grid
        self.count = np.zeros((2, grid.bands, 9))
        self.total = np.zeros_like(self.count)
        self.profiles = np.zeros((2, 3, 8, grid.bands))
        self.n = np.zeros(2)

    def update(self, side, observed):
        cells = self.grid.band * 9 + radar_bin(observed[:, 1])
        size = self.grid.bands * 9
        self.count[side] += np.bincount(cells, minlength=size).reshape(-1, 9)
        self.total[side] += np.bincount(cells, observed[:, 0], minlength=size).reshape(-1, 9)
        self.profiles[side] += polar(self.grid, observed)
        self.n[side] += 1

    def finish(self):
        if not self.n.all():
            raise ValueError("Need both front and rear L0 training views")
        means = self.total.sum(2) / np.maximum(self.count.sum(2), 1)
        self.expected = (self.total + 10 * means[:, :, None]) / (self.count + 10)
        self.strength = self.profiles[:, 1] / np.maximum(self.profiles[:, 0], 1)
        self.tail = self.profiles[:, 2] / self.n[:, None, None]

    def density_score(self, side, lidar, radar):
        expected = self.expected[side, self.grid.band, radar_bin(radar)]
        deficit = np.maximum(0, 1 - lidar / np.maximum(1, expected))
        return deficit * radar / (radar + 3.)

    def visibility(self, side, observed):
        # Fit nonnegative attenuation in log space by angular sector. Only LiDAR
        # columns enter polar(). Pool toward the whole view for sparse sectors.
        hits, strength, tail = polar(self.grid, observed)
        direct = strength / np.maximum(hits, 1)
        reference = self.strength[side]
        log_loss = np.maximum(0, np.log((reference + 1) / (direct + 1)))
        ranges = np.arange(2, self.grid.bands*4, 4)
        w = (hits / (hits + 50)) * (reference > 0)
        numer = (w * ranges * log_loss).sum(1)
        denom = (w * ranges**2).sum(1)
        pooled = numer.sum() / max(1, denom.sum())
        decay = (numer + 200 * pooled) / (denom + 200)
        g = self.grid
        atten = 1 - np.exp(-decay[g.sector] * g.r)
        expected = self.tail[side]
        loss = np.maximum(0, (expected - tail) / (expected + 10))[g.sector, g.band]
        return .7 * atten + .3 * loss, atten, loss

    def features(self, side, observed):
        lidar, radar, persistence, rcs, points, signal, around_l, around_r = observed.T
        density = self.density_score(side, lidar, radar)
        visibility, atten, loss = self.visibility(side, observed)
        return np.column_stack((density, visibility, atten, loss, self.grid.r,
                                np.log1p(lidar), np.log1p(radar), persistence, rcs,
                                np.log1p(points), signal, np.log1p(around_l),
                                np.log1p(around_r), density * visibility,
                                persistence * visibility)).astype("f4")


FEATURES = ["density_deficit", "visibility_loss", "attenuation", "tail_deficit", "range",
            "lidar_voxels_log", "radar_voxels_log", "sweep_fraction", "mean_rcs",
            "points_log", "signal", "nearby_lidar_log", "nearby_radar_log",
            "deficit_visibility", "persistence_visibility"]


class Fusion:
    def _fit_trees(self, matrix, seed, threads):
        import xgboost as xgb
        self.booster = xgb.train(dict(objective="binary:logistic", tree_method="hist",
                                      max_depth=4, eta=.08, min_child_weight=10,
                                      seed=seed, nthread=threads, device="cpu"),
                                 matrix, num_boost_round=80)

    def fit_xgboost_only(self, x, y, seed, threads):
        import xgboost as xgb
        if not (y.any() and (~y).any()):
            raise ValueError("Fitting requires both missing and unaffected tiles")
        self.weights = self.mean = self.std = np.empty(0)
        matrix = xgb.QuantileDMatrix(x, label=y.astype("f4"), nthread=threads)
        if matrix.num_row() != len(y):
            raise ValueError("XGBoost row count mismatch")
        self._fit_trees(matrix, seed, threads)

    def fit(self, x, y, seed, threads, trees=True):
        if not (y.any() and (~y).any()):
            raise ValueError("Fitting requires both missing and unaffected tiles")
        self.mean = x.mean(axis=0, dtype=float)
        self.std = x.std(axis=0, dtype=float).clip(1e-5)
        z = (x - self.mean) / self.std

        def loss(w):
            logit = z @ w[:-1] + w[-1]
            residual = expit(logit) - y
            nll = np.logaddexp(0., logit) - y * logit
            return (nll.mean() + 0.0001 * w[:-1] @ w[:-1],
                    np.r_[z.T @ residual / len(z) + 0.0002 * w[:-1], residual.mean()])

        result = minimize(loss, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B")
        if not result.success:
            raise RuntimeError(result.message)
        self.weights = result.x
        self.booster = None
        if trees:
            import xgboost as xgb
            self._fit_trees(xgb.DMatrix(x, label=y.astype("f4"), nthread=threads), seed, threads)

    def scores(self, x):
        w = self.weights
        result = {}
        if w.size:
            result = {"1_density": x[:, 0], "2_visibility": x[:, 1],
                      "5_logistic": expit(((x - self.mean) / self.std) @ w[:-1] + w[-1])}
        if self.booster is not None:
            result["5_xgboost"] = self.booster.inplace_predict(np.ascontiguousarray(x))
        return result

    def save(self, folder, healthy):
        folder = Path(folder)
        np.savez(folder / "models.npz", features=FEATURES, mean=self.mean, std=self.std,
                 weights=self.weights, expected=healthy.expected, strength=healthy.strength,
                 tail=healthy.tail, metres=healthy.grid.metres)
        if self.booster is not None:
            self.booster.save_model(folder / "xgboost.json")

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        fusion = cls()
        with np.load(folder / "models.npz", allow_pickle=False) as data:
            if list(data["features"]) != FEATURES:
                raise ValueError("Feature version mismatch")
            healthy = Healthy(Grid(float(data["metres"])))
            for name in ("expected", "strength", "tail"):
                setattr(healthy, name, data[name])
            for name in ("mean", "std", "weights"):
                setattr(fusion, name, data[name])
        fusion.booster = None
        if (folder / "xgboost.json").exists():
            import xgboost as xgb
            fusion.booster = xgb.Booster()
            fusion.booster.load_model(folder / "xgboost.json")
        return healthy, fusion


def localize(healthy, fusion, lidar, radar, side, cutoffs):
    """Return scores and predicted tile masks for a single observed front/rear view.

    cutoffs maps method names to numeric thresholds saved for one validation policy.
    """
    grid = healthy.grid
    observed = observe(grid, lidar, Radar(grid, radar))
    features = healthy.features(("front", "rear").index(side), observed)
    result = {}
    for name, score in fusion.scores(features).items():
        s = score.astype(float).reshape(grid.n, grid.n)
        result[name] = (s, np.floor(s * 10000) >= round(cutoffs[name] * 10000))
    return result
