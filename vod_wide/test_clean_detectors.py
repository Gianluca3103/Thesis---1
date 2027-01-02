"""CPU fixtures for checkpoint discovery, preprocessing and clean-only fitting."""
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
import yaml

import vod_a
from vod_a.release import sha, write
from . import clean_detectors as cd


class CleanDetectors(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.home = self.root/"home"
        self.detector = self.root/"SVEFusion"
        self.legacy = self.home/"SVEFusion-training-host/outputs/clean/latest.pth"
        self.legacy.parent.mkdir(parents=True)
        self.native = self.root/"experiment_A_l4dr_range_v1/detectors/SVEFusion-clean.pth"
        self.native.parent.mkdir(parents=True)
        self.ids = {"train": ["00003", "00004"], "val": ["00009"]}
        write(self.root/"ids.json", self.ids)
        self.digest = sha(self.root/"ids.json")
        self.state = dict(model={"w": torch.tensor([2.])}, epoch=80,
                          identity=dict(detector="SVEFusion", training="clean",
                                        split=self.digest, epochs=80))

    def make_legacy(self):
        cfg = self.legacy.parent/"config.yaml"
        cfg.write_text(yaml.safe_dump(dict(MODEL=dict(NAME="SVEFusion"),
            CLASS_NAMES=list(cd.CLASSES), DATA_CONFIG=dict(POINT_CLOUD_RANGE=list(cd.EXTENT),
                RADAR_TRAIN_MEAN=[1, 2, 3], RADAR_TRAIN_STD=[2, 3, 4]))))
        write(self.legacy.parent/"splits.json", self.ids)
        meta = dict(mode="clean", epochs=80, config_sha256=sha(cfg), data_sha256="old")
        torch.save(dict(self.state, identity=meta), self.legacy)

    def discover(self):
        return cd.find_sve(cd.candidates(self.root, self.detector, self.home),
                           self.ids, self.digest, self.detector, 80)

    def test_find_and_prioritize_native(self):
        self.make_legacy()
        spec = self.discover()
        self.assertEqual(spec["format"], "legacy_centroids")
        self.assertEqual(spec["std"], [2., 3., 4.])
        torch.save(self.state, self.native)
        self.assertEqual(self.discover()["path"], str(self.native))

    def test_reject_mismatch_and_incomplete(self):
        self.make_legacy()
        write(self.legacy.parent/"splits.json", dict(self.ids, val=["00003"]))
        torch.save(dict(self.state, epoch=5), self.native)
        self.assertIsNone(self.discover())
        for key, value in (("training", "faulty"), ("split", "other"), ("detector", "PP_lidar")):
            meta = {**self.state["identity"], key: value}
            torch.save(dict(self.state, identity=meta), self.native)
            self.assertIsNone(self.discover())
        self.native.write_bytes(b"partial")
        self.assertIsNone(self.discover())

    def test_legacy_preserves_radar_age_and_preprocesses_additions(self):
        self.make_legacy()
        spec = self.discover()
        with patch.dict("sys.modules", common=NS(centroid_lidar=lambda xyz: np.c_[xyz, np.zeros(len(xyz))])):
            dataset = cd.legacy_dataset(NS(VoD=object), spec)()
        dataset.training = False
        dataset.beta = "0.200"
        dataset.added = {"00009": np.array([[6, 7, 8]], dtype="f4")}
        dataset.scans = Mock()
        dataset.scans.scan.return_value = np.array([[1, 2, 3, .7]], dtype="f4")
        dataset.scans.radar5.return_value = np.array([[4, 5, 6, 3, 5, 7, -4]], dtype="f4")
        lidar, radar = dataset.get_pc("00009")
        np.testing.assert_array_equal(lidar, [[1, 2, 3, 0], [6, 7, 8, 0]])
        np.testing.assert_array_equal(radar, [[4, 5, 6, 1, 1, 1, -4]])
        dataset.scans.scan.assert_called_once_with("00009", "0.200")

    def test_pp_rejects_partial_and_finds_completed_baseline(self):
        work = self.root/"clean_detectors_v1"
        previous = work/"detectors/PP_lidar-clean.pth"
        latest = self.root/"clean_lidar_baselines_v1/PP_lidar/latest.pth"
        for path in (previous, latest):
            path.parent.mkdir(parents=True)
        config = latest.with_suffix(".yaml")
        config.write_text("test")
        state = dict(self.state, identity=dict(self.state["identity"],
                     detector="PP_lidar", config=sha(config)))
        torch.save(dict(state, epoch=1), previous)
        torch.save(state, latest)
        args = work, self.detector, self.ids, self.root, 80, config
        self.assertEqual(cd.pointpillars_state(*args)[0], latest)
        config.write_text("wrong")
        with self.assertRaises(RuntimeError):
            cd.pointpillars_state(*args)

    def test_clean_only_training_and_resume(self):
        out = self.root/"detectors"
        def config(upstream, shared, scans, name):
            (shared/"PP_lidar.yaml").write_text("settings")
            return NS(MODEL=NS(NAME="PointPillar"), OPTIMIZATION=NS(NUM_EPOCHS=80),
                      DATA_CONFIG=NS(SENSOR="LiDAR", POINT_CLOUD_RANGE=cd.EXTENT))
        det = Mock()
        det.config.side_effect = config
        det.VoD.side_effect = lambda cfg, scans, name, infos, train=False: NS(
            training=train, beta="clear", added=None)
        det.annotations.return_value = self.ids["train"]
        with patch.object(vod_a, "detectors", det, create=True):
            cd.train_pp(out, self.detector, self.ids, None, 4, 8)
            self.assertEqual(det.annotations.call_args.args[1:3], (self.ids["train"], "train"))
            self.assertEqual(det.train_clean.call_args.args[-1], 8)
            path = out/"PP_lidar-clean.pth"
            meta = dict(self.state["identity"], detector="PP_lidar", batch=4,
                        config=sha(out/"PP_lidar.yaml"))
            torch.save(dict(self.state, identity=meta, epoch=23), path)
            cd.train_pp(out, self.detector, self.ids, None, 4, 8)
            self.assertEqual(det.train_clean.call_args.args[-1], 4)
            torch.save(dict(self.state, identity=meta), path)
            cd.train_pp(out, self.detector, self.ids, None, 4, 8)
            self.assertEqual(det.train_clean.call_count, 2)

    def test_score_frozen_and_copy_matched_l4dr_only(self):
        snapshot = self.root/"snapshot"
        src = cd.dd.run_path(snapshot, 5, 5)
        write(src/"ids.json", self.ids)
        old = cd.dd.run_path(snapshot/"detection", 5, 5)
        write(old/"source.json", {"policy": 4})
        for key in ("0-raw", "4-raw", "4-repaired", "4-repaired_fixed"):
            write(old/("L4DR-"+key+".json"), {"value": key})
        torch.save(self.state, self.native)
        write(self.root/"selected_sve.json", self.discover())
        det = Mock()
        def score(name, old, shared, runs, **kwargs):
            self.assertTrue(kwargs["include_dense_fixed"])
            self.assertEqual(kwargs["raw_only_levels"], (0,))
            kwargs["frozen"](det, NS(OPTIMIZATION=NS(NUM_EPOCHS=80)), None)
        with patch.dict(cd.os.environ, VOD="unused"), patch.object(cd, "score", side_effect=score), \
                patch.object(cd.dd, "validated", return_value={"policy": 4}), \
                patch.object(cd.dd, "comparison") as check, patch.object(cd.dense_snapshot, "table"):
            cd.evaluate("SVEFusion", self.root, self.detector, self.ids, snapshot, 5, 5)
        self.assertEqual(check.call_count, 2)
        det.trainer.training_model.return_value.load_state_dict.assert_called_once()
        det.train_clean.assert_not_called()
        self.assertTrue((snapshot/"clean_detectors/detection/radar5/future5/L4DR-4-raw.json").exists())


if __name__ == "__main__":
    unittest.main()
