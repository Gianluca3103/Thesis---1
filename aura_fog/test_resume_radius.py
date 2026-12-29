"""Exercise the 1.6 m handoff against a synthetic /proc. No real process is signalled."""
from contextlib import ExitStack
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import resume_radius as single
from . import run_radius as paired


class TestResume(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.work = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.procs = self.work / "proc"
        self.out = self.work / "r2-xgb-radius"
        self.folder = self.out / "radius-1.6"
        self.folder.mkdir(parents=True)
        self.log = self.out / "overnight.log"
        self.log.write_bytes(b"Stage II spconv_unet_fine_grid 1.6 m train 17:  28%\rEMA val:  0%")
        self.history = self.folder / "history.json"
        self.history.write_bytes(b'[{"epoch":16}]')
        (self.folder / "last.ckpt").write_bytes(b"checkpoint")
        (self.work / ".pipeline.lock").touch()
        self.parent = self.procs / "100"
        self.parent.mkdir(parents=True)
        (self.parent / "cmdline").write_bytes(b"bash\0run_aura_radius.sh\0")
        self.trainer = self.procs / "101"
        (self.trainer / "fd").mkdir(parents=True)
        fds = {self.trainer / "fd/1": self.log, self.trainer / "fd/9": self.work / ".pipeline.lock"}
        if os.name == "nt":
            stack.enter_context(patch.object(Path, "samefile", lambda a, b: fds.get(a) == b))
        else:
            for dest, source in fds.items():
                os.link(source, dest)
        args = ["python", "-u", "-m", "aura_fog.run_radius", "--work", str(self.work),
                "--cache", str(self.out / "gates"), "--out", str(self.out), "--workers", "2"]
        (self.trainer / "cmdline").write_bytes(os.fsencode("\0".join(args)))
        (self.trainer / "comm").write_text("python3.11\n")
        (self.trainer / "status").write_text("State: R\nPPid: 100\n")
        (self.trainer / "stat").write_text("101 (python) R " + "0 " * 18 + "1234")
        stack.enter_context(patch.object(os, "getuid", return_value=self.trainer.stat().st_uid, create=True))
        stack.enter_context(patch.object(single, "open_pidfd", return_value=None))
        self.kill = stack.enter_context(patch.object(os, "kill"))
        self.sleep = stack.enter_context(patch.object(single.time, "sleep", side_effect=self.saved))

    def saved(self, _):
        self.kill.assert_not_called()
        self.history.write_bytes(b'[{"epoch":17}]')

    def test_waits_until_small_epoch_saved(self):
        single.handoff(self.work, self.procs)
        self.sleep.assert_called_once()
        self.kill.assert_called_once_with(101, single.signal.SIGTERM)

    def test_preflight_guards_the_switch(self):
        torch = paired.torch
        (self.out / "gates").mkdir()
        (self.out / "gates/ready.json").write_text("{}")
        (self.out / "initial.ckpt").write_bytes(b"init")
        train = dict(radius_m=1.6, initial_sha256=paired.sha256(self.out / "initial.ckpt"),
                     gate_plan=paired.sha256(self.out / "gates/ready.json"),
                     implementation=[paired.sha256(Path(__file__).with_name(k + ".py"))
                                     for k in ("run_radius", "radius_eval", "radius_model")])
        torch.save(dict(identity={"training": train}, history=[1], best={"epoch": 1},
                        model={"w": torch.ones(3)}, ema_model={"w": torch.ones(3)},
                        optimizer={"step": 1}), self.folder / "last.ckpt")
        with patch.object(single.shutil, "disk_usage", return_value=SimpleNamespace(free=2**31)):
            single.check_resume(self.out)
            (self.out / "gates/ready.json").write_text("changed")
            with self.assertRaises(ValueError):
                single.check_resume(self.out)
        self.kill.assert_not_called()

    def test_stops_during_wide_epoch(self):
        self.log.write_bytes(self.log.read_bytes() + b"\rStage II spconv_unet_fine_grid 3.2 m train 16:  75%")
        single.handoff(self.work, self.procs)
        self.sleep.assert_not_called()
        self.kill.assert_called_once_with(101, single.signal.SIGTERM)

    def test_unrelated_or_worker_is_ignored(self):
        for command in (b"python\0-u\0-m\0aura_fog.run_radius", b"bash"):
            (self.parent / "cmdline").write_bytes(command)
            if command == b"bash":
                (self.trainer / "cmdline").write_bytes(b"python\0-u\0-m\0unrelated")
            with self.assertRaises(SystemExit):
                single.handoff(self.work, self.procs)
        self.kill.assert_not_called()

    def test_exit_during_wait(self):
        self.sleep.side_effect = lambda _: (self.trainer / "stat").unlink()
        single.handoff(self.work, self.procs)
        self.kill.assert_not_called()

    def test_resume_only_calls_small_trial(self):
        args = SimpleNamespace(cache=self.out / "gates", out=self.out)
        args.cache.mkdir()
        for name in ("ready.json", "plan.json"):
            (args.cache / name).write_bytes(b"{}")
        with patch.object(paired, "Trial") as trial, patch.object(paired, "compare") as compare, \
                patch.object(paired.torch.cuda, "is_available", return_value=True):
            obj = trial.return_value
            obj.epoch = 16
            obj.best = {"score": .20789, "epoch": 16}
            obj.done.side_effect = [False, True]
            single.resume(args)
            trial.assert_called_once_with(args, 1.6)
            obj.step.assert_called_once()
            obj.finish.assert_called_once()
            compare.assert_called_once_with(self.folder, [obj.finish.return_value])


if __name__ == "__main__":
    unittest.main()
