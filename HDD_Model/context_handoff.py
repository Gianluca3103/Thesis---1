"""Finish the current epoch of the original SSD context launcher before changing its policy."""

import json
import os
from pathlib import Path
import select
import signal
import sys


def command(proc):
    return os.fsdecode((proc / "cmdline").read_bytes()).rstrip("\0").split("\0")


def active_run(proc, work):
    """Match only the original launcher and its direct training process, never data workers."""
    if proc.stat().st_uid != os.getuid():
        return None
    args = command(proc)
    if args[1:5] != ["-u", "-m", "HDD_Model.train", "spconv"] or "--scene-context" not in args:
        return None
    variant = args[args.index("--scene-context") + 1]
    if variant not in ("B", "C"):
        return None
    models = work / f"aeva20_5_5_100_x0_Context_{variant}" / "models"
    for flag, value in (("--output", str(models)), ("--cache", str(work / "cache")), ("--epochs", "60")):
        if flag not in args or args[args.index(flag) + 1] != value:
            return None
    ppid = (proc / "status").read_text().split("\nPPid:", 1)[1].split()[0]
    parent = proc.parent / ppid
    launcher = work.parent / "tools/aura-context-f8c3a84/HDD_Model/run_context_bc.sh"
    if command(parent)[1:] != [str(launcher), "both"]:
        return None
    if not (parent / "fd/9").samefile(work / ".pipeline.lock"):
        return None
    return variant, models / "spconv"


def completed(folder):
    # The original loop closes a JSONL row only after publishing last, best and the EMA copy.
    history = folder / "history.jsonl"
    if not history.is_file():
        return 0
    data = history.read_bytes()
    lines = data.split(b"\n")[:-1]
    return int(json.loads(lines[-1])["epoch"]) if lines else 0


def handoff(work, processes=Path("/proc")):
    candidates = []
    for proc in processes.glob("[0-9]*"):
        try:
            run = active_run(proc, work)
        except (OSError, ValueError, IndexError):
            continue
        if run:
            candidates.append((proc, run))
    if len(candidates) != 1:
        raise SystemExit("Cannot identify a unique original B/C trainer holding this lock. No process signalled.")
    proc, run = candidates[0]
    variant, folder = run
    fd = os.pidfd_open(int(proc.name))
    try:
        if active_run(proc, work) != run:
            raise SystemExit("Trainer changed during verification. No process signalled.")
        last = completed(folder)
        target = min(last + 1, 60)
        print(f"Context {variant} | PID {proc.name} | waiting for epoch {target} to finish validation and save")
        while completed(folder) < target:
            if select.select([fd], [], [], 1)[0]:
                if completed(folder) < target:
                    raise SystemExit("Original trainer exited before saving the requested epoch.")
                return
        if any((folder / f).stat().st_size == 0 for f in ("last.ckpt", "best_in_gate_iou.ckpt")):
            raise SystemExit("Empty checkpoint. Original trainer left running.")
        if select.select([fd], [], [], 0)[0]:
            return
        if active_run(proc, work) != run or completed(folder) != target:
            raise SystemExit("Run changed during handoff. No process signalled.")
        # The old launcher uses set -e and pipefail. Its failed pipeline exits before starting C.
        print(f"Context {variant} epoch {target} saved. Ending the old trainer and waiting for the lock.")
        signal.pidfd_send_signal(fd, signal.SIGTERM)
    finally:
        os.close(fd)


if __name__ == "__main__":
    handoff(Path(sys.argv[1]))
