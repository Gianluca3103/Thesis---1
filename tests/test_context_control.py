"""Context run controls, using simulated Linux processes and no real signals."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from HDD_Model import context_handoff as transition
from HDD_Model.train import iou_stop


class ContextControls(unittest.TestCase):
    def test_strict_improvement_and_resume(self):
        best, selected = -1., 0
        for epoch, score in enumerate([.2, .2, .1, .21, .21, .19, .21, .18, .2], 1):
            if score > best:
                best, selected = score, epoch
            result = iou_stop(epoch, selected, 5)
            self.assertEqual(result["stopped"], epoch == 9)
        self.assertEqual(iou_stop(9, 4, 5), result)
        self.assertEqual(iou_stop(50, 28, 5)["stale_epochs"], 22)

    def test_only_completed_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.assertEqual(transition.completed(folder), 0)
            (folder / "history.jsonl").write_bytes(b'{"epoch": 50}\n{"epoch": 51')
            self.assertEqual(transition.completed(folder), 50)

    def test_wait_for_checkpoint_and_exclude_workers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / "work"
            models = work / "aeva20_5_5_100_x0_Context_B/models"
            folder = models / "spconv"
            folder.mkdir(parents=True)
            data = folder / "history.jsonl"
            def saved(n):
                with data.open("a") as out:
                    out.write(json.dumps({"epoch": n}) + "\n")
            saved(50)
            def process(pid, ppid, args):
                proc = root / str(pid)
                proc.mkdir()
                (proc / "cmdline").write_bytes(os.fsencode("\0".join(args) + "\0"))
                (proc / "status").write_bytes(f"Name: python\nPPid:\t{ppid}\n".encode())
                return proc
            launcher = root / "tools/aura-context-f8c3a84/HDD_Model/run_context_bc.sh"
            parent = process(10, 0, ["bash", str(launcher), "both"])
            def same_lock(path, other):
                return path == parent / "fd/9" and other == work / ".pipeline.lock"
            args = ["python", "-u", "-m", "HDD_Model.train", "spconv", "--scene-context", "B",
                    "--epochs", "60", "--output", str(models), "--cache", str(work / "cache")]
            trainer = process(11, 10, args)
            process(12, 11, args)
            def wait(_r, _w, _e, seconds):
                if seconds:
                    for name in ("last.ckpt", "best_in_gate_iou.ckpt"):
                        (folder / name).write_bytes(b"saved")
                    saved(51)
                return [], [], []
            with patch.object(transition.os, "getuid", return_value=trainer.stat().st_uid, create=True), \
                    patch.object(Path, "samefile", same_lock), \
                    patch.object(transition.os, "pidfd_open", return_value=42, create=True) as opened, \
                    patch.object(transition.os, "close"), \
                    patch.object(transition.select, "select", side_effect=wait), \
                    patch.object(transition.signal, "pidfd_send_signal", create=True) as send:
                transition.handoff(work, root)
                opened.assert_called_once_with(11)
                send.assert_called_once_with(42, transition.signal.SIGTERM)
                self.assertEqual(transition.completed(folder), 51)
                (parent / "cmdline").write_bytes(b"bash\0other.sh\0both\0")
                with self.assertRaises(SystemExit):
                    transition.handoff(work, root)
                self.assertEqual(send.call_count, 1)
