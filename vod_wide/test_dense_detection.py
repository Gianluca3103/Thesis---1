"""CPU fixtures for the dense VoD detection sidecar. No weights or scans needed."""
import csv
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import vod_a
from vod_a.release import read, sha, write
from . import dense_detection as dd, dense_snapshot as snapshot, score


class Detection(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.old = self.root/"old"
        self.ids = {"train": [f"{i:05d}" for i in range(5139)],
                    "val": [f"{i:05d}" for i in range(6000, 7296)]}
        for split, frames in self.ids.items():
            path = self.root/"lidar/ImageSets"/(split+".txt")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("\n".join(frames))
        write(self.old/"ids.json", self.ids)
        write(self.old/"release.json", {})
        env = patch.dict(os.environ, VOD=str(self.root), OLD=str(self.old),
                         DETECTOR=str(self.root), MILD_RUN=str(self.root/"mild"))
        env.start()
        self.addCleanup(env.stop)

    def export(self, n=5, h=5):
        out = dd.run_path(self.root, n, h)
        write(out/"ids.json", self.ids)
        write(out/"release.json", {})
        write(out/"experiment.json", dict(radar_frames=n, horizon=h, validation="single",
                                         support=[6, 1.6]))
        write(out/"r2/results.json", dict(epoch=14, threshold=.51))
        path = out/"r2/best_fault_area.ckpt"
        path.write_bytes(b"selected EMA")
        write(out/"repairs/policy.json", dict(r2=sha(path), experiment=sha(out/"experiment.json"),
              frames=sha(out/"ids.json"), level=4, threshold=.51, epoch=14))
        write(out/"official.json", [dict(policy="calibrated", region="scene", views=1296,
              radar_sweeps=n, training_future=h, selected_epoch=14, threshold=.51)])
        for i in range(0, 1296, 48):
            np.savez(out/"repairs"/f"{i:05d}.npz", **{
                f+key: np.full((1, 3), val, dtype=np.float32)
                for f in self.ids["val"][i:i+48] for key, val in [("_4", h), ("_fixed", -1)]})
        return out

    def test_validate_before_scoring(self):
        out = self.export()
        self.assertEqual(len(dd.validated(out, 5, 5, self.root)["chunks"]), 27)
        with self.assertRaisesRegex(ValueError, "Unexpected R2"):
            dd.validated(out, 20, 5, self.root)
        (out/"r2/best_fault_area.ckpt").write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            dd.validated(out, 5, 5, self.root)

    def test_modes_reuse_and_pairing(self):
        self.export()
        self.export(h=10)
        det = Mock()
        det.__file__ = str(Path(vod_a.__file__).with_name("detectors.py"))
        def config(upstream, shared, scans, name):
            (shared/(name+".yaml")).write_text("detector")
            return SimpleNamespace(DATA_CONFIG=SimpleNamespace(POINT_CLOUD_RANGE=score.EXTENT))
        det.config.side_effect = config
        det.VoD.side_effect = lambda *a: SimpleNamespace(added=None)
        det.annotations.return_value = [{"annos": {}}] * 1296
        calls = []
        def inference(model, data, workers, batch):
            self.assertEqual(batch, 1)
            added = data.added
            if added is not None:
                self.assertEqual(len(added), 1296)
            calls.append((data.beta, None if added is None else added["06000"][0, 0]))
            return len(calls), {}
        det.trainer.predict.side_effect = inference
        det.ap.side_effect = lambda gt, value: {
            "R40_moderate": dict.fromkeys((*dd.CLASSES, "mAP"), value*10.)}
        ckpt = self.old/"PP_lidar-clean.pth"
        ckpt.write_bytes(b"frozen")
        with patch.object(vod_a, "detectors", det, create=True), patch.object(score, "Scans"), \
                patch.object(score, "clean", return_value=(Mock(), ckpt)) as load:
            for h in (5, 10, 5):
                dd.worker(self.root, 5, h, "PP_lidar", False)
                self.assertEqual(load.call_args.args[-1], self.root/"mild")
            dd.worker(self.root, 5, 5, "PP_lidar", False, include_fixed=True)
            snapshot.table(self.root, 5, 5)
        self.assertEqual(calls, [("clear", None), ("0.200", None), ("0.200", 5), ("0.200", 10),
                                 ("0.200", -1)])
        dest = self.root/"detection"
        with (dd.run_path(dest, 5, 5)/"comparison.csv").open(newline="") as stream:
            data = list(csv.DictReader(stream))
            self.assertEqual([(r["policy"], float(r["threshold"]), float(r["reconstructed_mAP"]))
                              for r in data], [("fixed", .5, 50.), ("calibrated", .51, 30.)])
        dd.report(dest, {(5, 5, "PP_lidar"), (5, 10, "PP_lidar")})
        with (dest/"comparison.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([float(r["gain_mAP_pp"]) for r in rows], [10., 20.])
        folder = dd.run_path(dest, 5, 5)
        file = folder/"PP_lidar-0-raw.json"
        write(file, dict(read(file), checkpoint="wrong"))
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            dd.comparison(folder, 5, 5, "PP_lidar")

    def test_watcher_skips_incomplete_defers_oom_and_respects_low_memory(self):
        ready = dd.run_path(self.root, 20, 10)/"official.json"
        write(ready, [])
        with patch.object(dd, "training", side_effect=[True, True, True, True, False, False]), \
                patch.object(dd, "free_mib", side_effect=[1000, 14000, 14000, 14000, 20000]), \
                patch.object(dd.time, "sleep") as sleep, patch.object(dd, "report"), \
                patch.object(dd.subprocess, "call", side_effect=[dd.RETRY_IDLE, 0, 0, 0]) as launch:
            with self.assertRaisesRegex(SystemExit, "Incomplete"):
                dd.watch(self.root)
        sleep.assert_called_once_with(30)
        self.assertEqual([c.args[0][-4:] for c in launch.call_args_list],
                         [["20", "10", name, "1"] for name in dd.NAMES] +
                         [["20", "10", dd.NAMES[0], "0"]])

    def test_serial_all_four(self):
        for n, h in dd.RUNS:
            write(dd.run_path(self.root, n, h)/"official.json", [])
        with patch.object(dd, "training", side_effect=[True]+[False]*12), \
                patch.object(dd, "free_mib", return_value=20000), patch.object(dd, "report"), \
                patch.object(dd.time, "sleep") as sleep, patch.object(dd.subprocess, "call", return_value=0) as launch:
            dd.watch(self.root, serial=True)
        sleep.assert_called_once_with(30)
        self.assertEqual(launch.call_count, 12)
        self.assertTrue(all(c.args[0][-1] == "0" for c in launch.call_args_list))


if __name__ == "__main__":
    unittest.main()
