"""Context run controls, using simulated Linux processes and no real signals."""
import errno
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

    def test_unsupported_pidfd_kernel(self):
        with patch.object(transition.os, "pidfd_open", side_effect=OSError(errno.ENOSYS, "unsupported"),
                          create=True), patch.object(transition.signal, "pidfd_send_signal", create=True):
            self.assertIsNone(transition.open_pidfd(11))

    def test_wait_for_checkpoint_and_exclude_workers(self):
        self.simulate(pidfd=True)

    def test_python_without_pidfd(self):
        self.simulate(pidfd=False)

    def test_pid_reuse_during_wait(self):
        self.simulate(pidfd=False, replace_pid=True)

    def simulate(self, pidfd, replace_pid=False):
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
            stat = trainer / "stat"
            stat.write_bytes(b"11 (python (trainer) 1) S " + b"0 " * 18 + b"2345 0 0\n")
            self.assertEqual(transition.start_ticks(trainer), 2345)
            process(12, 11, args)
            def wait(_r, _w, _e, seconds):
                if seconds:
                    if replace_pid:
                        stat.write_bytes(stat.read_bytes().replace(b"2345", b"6789"))
                        return [], [], []
                    for name in ("last.ckpt", "best_in_gate_iou.ckpt"):
                        (folder / name).write_bytes(b"saved")
                    saved(51)
                return [], [], []
            with patch.object(transition.os, "getuid", return_value=trainer.stat().st_uid, create=True), \
                    patch.object(Path, "samefile", same_lock), \
                    patch.object(transition.os, "pidfd_open", return_value=42, create=True) as opened, \
                    patch.object(transition.os, "close"), \
                    patch.object(transition.select, "select", side_effect=wait), \
                    patch.object(transition.time, "sleep", side_effect=lambda n: wait([], [], [], n)), \
                    patch.object(transition.os, "kill") as kill, \
                    patch.object(transition.signal, "pidfd_send_signal", create=True) as send:
                if not pidfd:
                    transition.os.pidfd_open = None
                if replace_pid:
                    with self.assertRaises(SystemExit):
                        transition.handoff(work, root)
                    kill.assert_not_called()
                    send.assert_not_called()
                    return
                transition.handoff(work, root)
                if pidfd:
                    opened.assert_called_once_with(11)
                    send.assert_called_once_with(42, transition.signal.SIGTERM)
                    kill.assert_not_called()
                else:
                    opened.assert_not_called()
                    send.assert_not_called()
                    kill.assert_called_once_with(11, transition.signal.SIGTERM)
                self.assertEqual(transition.completed(folder), 51)
                (parent / "cmdline").write_bytes(b"bash\0other.sh\0both\0")
                with self.assertRaises(SystemExit):
                    transition.handoff(work, root)
                self.assertEqual(send.call_count + kill.call_count, 1)
