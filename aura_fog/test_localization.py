import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from .evaluate_localization import SCALE, cumulative, metrics, select
from .gate_audit import bootstrap, opportunities, summarize, tile_sites
from .localization import Fusion, Grid, Healthy, Radar, keys, localize, observe, targets
from .localization_data import schedule
from vod_fog.cache import _sha, tile_counts


class LocalizationTests(unittest.TestCase):
    def test_grid(self):
        rng = np.random.default_rng(42)
        k = rng.integers(0, 160 * 160 * 16, 2000)
        np.testing.assert_array_equal(Grid().count(k), tile_counts(k).ravel())
        for metres in (.5, 1, 2):
            g = Grid(metres)
            self.assertEqual(g.tile(np.array([0, 409599])).tolist(), [0, g.size - 1])
            self.assertEqual(g.count(k).sum(), len(k))

    def test_support_uses_distinct_sites(self):
        grid = Grid()
        radar = np.zeros((6, 7), dtype="f4")
        radar[:, 0] = 2.1
        radar[:, 1] = .1
        radar[:, 6] = -np.arange(6)
        k = keys(radar[:1])
        a = Radar(grid, radar)
        self.assertEqual(a.supported(k).size, 0)
        self.assertAlmostEqual(a.persistence.sum(), .3)
        radar[:, 0] += .2 * np.arange(6)
        b = Radar(grid, radar)
        self.assertEqual(targets(grid, k, k, b)[:, 2].sum(), 1)

    def test_feature_separation(self):
        grid = Grid()
        lidar = np.array([[8, .2, 0, 80], [10, 4, .5, 20]], "f4")
        a = observe(grid, lidar, Radar(grid, np.zeros((0, 7), "f4")))
        b = observe(grid, lidar, Radar(grid, np.array([[8, .2, 0, 20, 0, 0, -4]], "f4")))
        h = Healthy(grid)
        for side in range(2):
            h.update(side, a)
        h.finish()
        clean = h.features(0, a)
        np.testing.assert_array_equal(clean[:, 1], h.features(0, b)[:, 1])
        np.testing.assert_array_equal(clean[:, 0], np.zeros(grid.size))
        lidar[:, 3] *= .1
        dim = observe(grid, lidar, Radar(grid, np.zeros((0, 7), "f4")))
        self.assertGreater(h.features(0, dim)[:, 1].sum(), clean[:, 1].sum())
        self.assertTrue(np.isfinite(h.features(0, dim)).all())

    def test_metrics_and_validation_limits(self):
        h = np.zeros((5, 5, SCALE + 2), dtype=np.int64)
        # A low score wins on overlap yet exceeds the per-level budget in L4.
        h[:, :, 0] = [0, 98, 98, 0, 0]
        h[4, :, 9000] = [1, 0, 0, 9, 2]
        h[4, :, 2000] = [20, 10, 10, 40, 4]
        t = select(h)
        self.assertEqual(t["iou"], 2000)
        self.assertEqual(t["each_level_5pct"], 9000)
        m = metrics(cumulative(h.sum(0)), 9000)
        self.assertAlmostEqual(m["tile_iou"], 1/21)
        self.assertAlmostEqual(m["supported_coverage"], 2/6)
        self.assertAlmostEqual(m["voxel_coverage"], 9/49)
        self.assertEqual(m["healthy_activation"], 0)
        self.assertIsNone(metrics(cumulative(h[0]), 9000)["recall"])

    def test_inference_round_trip(self):
        g = Grid()
        h = Healthy(g)
        lidar = np.array([[3, 0, .1, 70]], "f4")
        radar = np.array([[3, 0, .1, 12, 0, 0, -10]], "f4")
        observed = observe(g, lidar, Radar(g, radar))
        for side in range(2):
            h.update(side, observed)
        h.finish()
        f = Fusion()
        x = h.features(0, observed)
        f.fit(x, g.r > 15, seed=42, threads=1)
        cutoffs = {name: .5 for name in f.scores(x)}
        with tempfile.TemporaryDirectory() as d:
            f.save(d, h)
            result = localize(*Fusion.load(d), lidar, radar, "front", cutoffs)
        for method, score in f.scores(x).items():
            np.testing.assert_allclose(score, result[method][0].ravel())
            np.testing.assert_array_equal(score >= .5, result[method][1].ravel())
        f.fit_xgboost_only(x, g.r > 15, seed=42, threads=1)
        with tempfile.TemporaryDirectory() as d:
            f.save(d, h)
            result = localize(*Fusion.load(d), lidar, radar, "front", cutoffs)
        self.assertEqual(list(result), ["5_xgboost"])
        np.testing.assert_allclose(f.scores(x)["5_xgboost"], result["5_xgboost"][0].ravel())

    def test_candidate_exposure(self):
        g = Grid(2)
        radar = np.zeros((6, 7), dtype="f4")
        radar[:, 0] = 2.1 + .2 * np.arange(6)
        radar[:, 1] = .1
        r = Radar(g, radar)
        sites = tile_sites(g)
        k = keys(radar)
        t = g.tile(k)[0]
        masks = np.zeros((3, g.size), dtype=bool)
        masks[1:, t] = True
        opened = opportunities(g, r, sites, masks, [k, k, k[:0]])
        self.assertEqual(opened[0].sum(), 0)
        self.assertEqual(opened[2].sum() - opened[1].sum(), 6)
        self.assertEqual(opened[2, t], len(r.supported(sites[t])))
        self.assertFalse(opportunities(g, r, sites, masks[:1], [k]).any())

    def test_scene_totals(self):
        values = np.array([4, 3, 5, 1, 25, 2, 20, 15, 14, 11, 350, 60, 120, 1])
        summary = summarize(values)
        self.assertEqual(summary["non_target_candidates"], 339)
        self.assertEqual(summary["joint_coverage"], .55)
        self.assertIsNone(bootstrap(np.array([values])))
        interval = bootstrap(np.array([values, 2*values]))
        np.testing.assert_allclose(interval["joint_coverage"], [.55, .55])

    def test_leakage_guard(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            raw = json.dumps(dict(dataset="FZI-AURA", format=2,
                                  config=dict(lidar_family="aeva", sweeps=20))).encode()
            (root / "config.json").write_bytes(raw)
            (root / "complete.json").write_text(json.dumps(dict(config=_sha(raw), views=3, conditions=15)))
            with (root / "views.csv").open("w", newline="") as stream:
                w = csv.writer(stream)
                w.writerow(["scene", "split", "side", "frame", "level"])
                for split in ("train", "val", "test"):
                    for level in range(5):
                        w.writerow(["duplicate", split, "front", 42, level])
            with self.assertRaisesRegex(ValueError, "crosses"):
                schedule(root, False)


if __name__ == "__main__":
    unittest.main()
