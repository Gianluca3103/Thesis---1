"""Exercise the actual export reader, score cache and reporting with stub detectors."""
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
from . import loss_detection as ld, score


class LossDetection(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, ROOT=str(self.root), VOD=str(self.root), DETECTOR=str(self.root))
        env.start()
        self.addCleanup(env.stop)
        self.ids = {"train": [f"{i:05d}" for i in range(5139)],
                    "val": [f"{i:05d}" for i in range(6000, 7296)]}
        for split, frames in self.ids.items():
            path = self.root/"lidar/ImageSets"/(split+".txt")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("\n".join(frames))
        self.ckpt = self.root/"weights"
        self.ckpt.write_bytes(b"frozen")
        for i, (name, (_, weights)) in enumerate(ld.TRIALS.items(), 1):
            out = self.root/name
            write(out/"ids.json", self.ids)
            write(out/"release.json", {"VoD_KITTI.pth":str(self.ckpt)})
            write(out/"experiment.json", dict(loss_variant=name, loss_weights=weights, support=[6,1.6],
                  radar_frames=5, supervision="full_clean_single_scan"))
            write(out/"r2/results.json", dict(epoch=i, threshold=.1*i))
            path = out/"r2/best_fault_area.ckpt"
            path.write_bytes(name.encode())
            write(out/"repairs/policy.json", dict(r2=sha(path), experiment=sha(out/"experiment.json"),
                  frames=sha(out/"ids.json"), level=4, epoch=i, threshold=.1*i))
            for j in range(0, 1296, 48):
                np.savez(out/"repairs"/f"{j:05d}.npz", **{
                    f+key: np.full((1, 3), val, dtype="f4")
                    for f in self.ids["val"][j:j+48] for key, val in [("_4", i+.125), ("_fixed", -i)]})

    def test_selected_weights(self):
        out = self.root/"bce"
        self.assertEqual(len(ld.validate(out, self.ids)["chunks"]), 27)
        (out/"r2/best_fault_area.ckpt").write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "Stale"):
            ld.validate(out, self.ids)

    def test_all_comparisons_and_resume(self):
        det = Mock()
        det.__file__ = str(Path(vod_a.__file__).with_name("detectors.py"))
        def config(upstream, shared, scans, name):
            (shared/(name+".yaml")).write_text(name)
            return SimpleNamespace(DATA_CONFIG=SimpleNamespace(POINT_CLOUD_RANGE=score.EXTENT))
        det.config.side_effect = config
        det.VoD.side_effect = lambda *a: SimpleNamespace(added=None)
        det.annotations.return_value = [{"annos": {}}] * 1296
        calls = []
        def inference(model, ds, workers, batch):
            calls.append((ds.beta, None if ds.added is None else ds.added["06000"][0,0]))
            return len(calls), {}
        det.trainer.predict.side_effect = inference
        det.ap.side_effect = lambda gt, value: {
            "R40_moderate": dict.fromkeys((*ld.dd.CLASSES, "mAP"), float(value))}
        frozen = Mock(return_value=(Mock(), self.ckpt, det.VoD))
        with patch.object(vod_a, "detectors", det, create=True), patch.object(score, "Scans"), \
                patch("vod_wide.clean_detectors.frozen_loader", return_value=frozen), \
                patch.object(score, "clean", side_effect=AssertionError("unexpected training")):
            for name in (*ld.DETECTORS, "L4DR"):
                ld.worker(self.root, name)
        self.assertEqual(calls, ([("clear", None), ("0.200", None)] +
                         [("0.200", x) for x in (1.125, -1, 2.125, -2, 3.125, -3)])*3)
        dest = self.root/"detection"
        ld.report(dest, ld.DETECTORS)
        with (dest/"comparison.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 18)
        self.assertEqual([float(r["gain_mAP_pp"]) for r in rows], [2,1,4,3,6,5]*3)
        self.assertEqual({r["run"] for r in rows}, set("ABC"))
        self.assertEqual(rows[0]["threshold"], "0.5")
        self.assertEqual(rows[1]["threshold"], "0.1")
        self.assertEqual(rows[-1]["detector_radar_sweeps"], "0")
        path = self.root/"wbce/repairs/00000.npz"
        path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Run inputs changed"):
            ld.worker(self.root, "L4DR")
