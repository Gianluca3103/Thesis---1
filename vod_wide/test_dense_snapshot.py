"""Exercise epoch retention, validation split and official export with CPU fixtures."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from vod_a.release import read, sha, write
from . import dense, dense_snapshot as snap


class Snapshot(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.live = snap.dd.run_path(self.root, 5, 5)
        self.out = self.root/"snapshot"
        self.path = self.live/"r2/best_fault_area.ckpt"
        self.path.parent.mkdir(parents=True)
        write(self.live/"experiment.json", {"horizon": 5})
        self.digest = sha(self.live/"experiment.json")
        self.identity = {"training": {"future_supervision": self.digest}}

    def ema(self, epoch):
        return dict(epoch=epoch, model={"w": torch.tensor(epoch)}, identity=self.identity,
                    weights="ema", score=.15263)

    def test_isolated_copy_and_reuse(self):
        torch.save(self.ema(14), self.path.with_name("saved_for_epoch14.ckpt"))
        torch.save(self.ema(15), self.path)
        before = sha(self.path)
        frozen = snap.pin(self.live, self.out, 14)
        self.assertEqual(sha(self.path), before)
        digest = sha(frozen)
        torch.save(self.ema(16), self.path)
        self.assertEqual(sha(snap.pin(self.live, self.out, 14)), digest)
        self.assertEqual(torch.load(frozen, weights_only=True)["model"]["w"].item(), 14)
        self.assertFalse((self.live/"r2/results.json").exists())

    def test_latest_ema_and_embedded_best(self):
        torch.save(dict(history=[dict(epoch=15, val=dict(fixed=dict(fault_area_iou=.14)))],
                        identity=self.identity, best=self.ema(14), model={"w": torch.tensor(-1)},
                        ema_model={"w": torch.tensor(15)}), self.path.with_name("last.ckpt"))
        for epoch in (14, 15):
            dest = snap.pin(self.live, self.out/str(epoch), epoch)
            data = torch.load(dest, weights_only=True)
            self.assertEqual(data["epoch"], epoch)
            self.assertEqual(data["model"]["w"].item(), epoch)
            self.assertNotIn("history", data)

    def test_rejects_replaced_or_unmatched(self):
        torch.save(self.ema(16), self.path)
        with self.assertRaisesRegex(FileNotFoundError, "EMA=16"):
            snap.pin(self.live, self.out, 14)
        torch.save(dict(self.ema(14), weights="raw"), self.path)
        with self.assertRaisesRegex(ValueError, "Wrong EMA"):
            snap.pin(self.live, self.out, 14)
        torch.save(self.ema(14), self.path)
        write(self.live/"experiment.json", {"horizon": 10})
        with self.assertRaisesRegex(ValueError, "Wrong EMA"):
            snap.pin(self.live, self.out, 14)
        self.assertFalse(self.out.exists())

    def test_calibrate_once_then_reuse_independent_of_live_best(self):
        torch.save(self.ema(14), self.path)
        snap.pin(self.live, self.out, 14)
        source = self.root/"original"
        write(source/"radar5/prepared/ready.json", dict(cutoff=333))
        scores = dict(best_grid=dict(threshold=.513, fault_area_iou=.155),
                      fixed=dict(fault_area_iou=.15263), wbce=.18, x0_mse=.01)
        opt = SimpleNamespace(mse_weight=1., bce_weight=1.)
        write(self.out/"official.json", [])
        with patch.dict(snap.os.environ, VOD=str(self.root), L4_SOURCE=str(source)), \
                patch.object(dense, "setup", return_value=(None, None, self.digest)), \
                patch.object(dense, "settings"), \
                patch.object(dense, "load_net", return_value=(None, None, None, None, opt, None, False)), \
                patch.object(dense.train, "loader", return_value=SimpleNamespace(dataset=[0])) as loader, \
                patch.object(dense.train, "evaluate", return_value=scores) as evaluate, \
                patch.object(dense, "evaluate") as official:
            snap.reconstruct(self.root, self.out, 5, 5, 14)
            torch.save(self.ema(16), self.path)
            snap.reconstruct(self.root, self.out, 5, 5, 14)
        loader.assert_called_once()
        self.assertEqual(loader.call_args.args[1], "val")
        self.assertTrue(evaluate.call_args.kwargs["sweep"])
        self.assertEqual(evaluate.call_count, 1)
        self.assertEqual(official.call_args.args[2], self.out)
        result = read(self.out/"r2/results.json")
        self.assertEqual(result["threshold"], .513)
        self.assertEqual(result["epoch"], 14)
        self.assertAlmostEqual(result["inner_tuning"]["total_loss"], .19)


if __name__ == "__main__":
    unittest.main()
