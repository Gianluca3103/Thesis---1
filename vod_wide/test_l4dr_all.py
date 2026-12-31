"""CPU fixtures for the L4DR-only sweep. No user data or GPU required."""
import csv
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

import vod_a
from vod_a.release import read, sha, write
from . import l4dr_all as batch, test_dense_detection as fixtures, score


class All(unittest.TestCase):
    def setUp(self):
        fixture = fixtures.Detection()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.root, self.old = fixture.root, fixture.old
        self.export = fixture.export
        self.l4 = self.root/"l4"

    def single(self, n):
        out = self.l4/f"radar{n}"
        temp = self.export(n, 5)
        out.parent.mkdir(exist_ok=True)
        temp.rename(out)
        write(out/"run.json", dict(sweeps=n, beta=["0.200"], release=sha(out/"release.json")))
        write(out/"prepared/ready.json", dict(cutoff=3573, plan=dict(
              radar_frames=n, support=[6, 1.6], train_beta=["0.200"])))
        write(out/"prepared/xgboost.json", {})
        write(out/"repairs/policy.json", dict(r2=sha(out/"r2/best_fault_area.ckpt"),
              ready=sha(out/"prepared/ready.json"), cutoff=3573, threshold=.51,
              xgb=sha(out/"prepared/xgboost.json"), frames=sha(out/"ids.json")))
        return out

    def test_six_runs_ten_policies_one_frozen_detector_and_resume(self):
        for n in (5, 20):
            self.single(n)
        runs = [self.export(n, h) for n, h in batch.dd.RUNS]
        runs.extend(self.l4/f"radar{n}" for n in (5, 20))
        ckpt = self.old/"VoD_KITTI.pth"
        ckpt.write_bytes(b"released")
        for path in [self.old] + runs:
            write(path/"release.json", {"VoD_KITTI.pth": str(ckpt)})
        for path in runs[-2:]:
            write(path/"run.json", dict(read(path/"run.json"), release=sha(path/"release.json")))
        dest = self.root/"l4dr_all"
        jobs, failures = batch.plan(self.root, self.l4, False)
        self.assertEqual(failures, [])
        self.assertEqual(len(jobs), 6)
        det = Mock()
        det.__file__ = str(Path(vod_a.__file__).with_name("detectors.py"))

        def config(upstream, shared, scans, name):
            self.assertEqual(name, "L4DR")
            (shared/"L4DR.yaml").write_text("detector")
            return SimpleNamespace(DATA_CONFIG=SimpleNamespace(POINT_CLOUD_RANGE=score.EXTENT))

        det.config.side_effect = config
        det.VoD.side_effect = lambda *a: SimpleNamespace(added=None)
        det.annotations.return_value = [{"annos": {}}] * 1296
        det.trainer.predict.return_value = ([], {})
        det.ap.return_value = {"R40_moderate": dict.fromkeys((*batch.dd.CLASSES, "mAP"), 40.)}
        rows = []
        with patch.object(vod_a, "detectors", det, create=True), patch.object(score, "Scans"):
            for job in jobs:
                batch.score_one(dest, job)
                rows.extend(batch.comparisons(dest, job))
            batch.score_one(dest, jobs[0])
        det.train_clean.assert_not_called()
        self.assertEqual(det.trainer.predict.call_count, 12)
        batch.report(dest, rows)
        with (dest/"comparison.csv").open(newline="") as stream:
            records = list(csv.DictReader(stream))
        self.assertEqual(len(records), 10)
        self.assertEqual(sum(r["policy"] == "fixed" for r in records), 4)
        self.assertEqual(sum(r["policy"] == "single_calibrated" for r in records), 2)
        self.assertEqual({r["detector_radar_sweeps"] for r in records}, {"5"})

    def test_single_guards(self):
        path = self.single(20)
        with self.assertRaisesRegex(ValueError, "Different L4"):
            batch.single_meta(path, 5, self.root)
        (path/"r2/best_fault_area.ckpt").write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            batch.single_meta(path, 20, self.root)

    def test_extras_by_actual_epoch_and_run(self):
        live = self.export()
        ident = dict(training=dict(future_supervision=sha(live/"experiment.json")))
        ema = dict(identity=ident, weights="ema", model={"x": torch.ones(1)}, epoch=10, score=.1)
        for group in ("snapshots", "previews"):
            folder = batch.dd.run_path(self.root/group/"epoch10", 5, 5)
            (folder/"r2").mkdir(parents=True)
            torch.save(ema, folder/"r2/best_fault_area.ckpt")
        torch.save(dict(ema, epoch=14), live/"r2/saved_for_epoch14.ckpt")
        torch.save(dict(identity=ident, history=[{"epoch": 15}, {"epoch": 16}],
                        ema_model=ema["model"]), live/"r2/last.ckpt")
        items = batch.retained(self.root, 5, 5, 14)
        self.assertEqual([e for e, p in items], [10, 16])
        self.assertIn("snapshots", items[0][1].parts)
        out = batch.output(self.root/"l4dr_all", 5, 5, 10)
        with patch.object(batch.snapshot, "reconstruct") as build:
            batch.prepare(self.root, dict(n=5, h=5, epoch=10, out=str(out), checkpoint=str(items[0][1])))
            build.assert_called_once_with(self.root, out, 5, 5, 10)
        self.assertEqual(torch.load(out/"r2/best_fault_area.ckpt", weights_only=True)["epoch"], 10)
        torch.save(dict(ema, identity={}), live/"r2/saved_for_epoch1.ckpt")
        with self.assertRaisesRegex(ValueError, "Unrecognized"):
            batch.retained(self.root, 5, 5, 14)


if __name__ == "__main__":
    unittest.main()
