"""Finish the current epoch of the original SSD context launcher before changing its policy."""

import errno
import json
import os
from pathlib import Path
import select
import signal
import sys
import time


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


def start_ticks(proc):
    """Linux /proc/PID/stat field 22, even for names containing spaces or parentheses."""
    try:
        fields = (proc / "stat").read_bytes().rsplit(b") ", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return None if fields[0] in (b"Z", b"X") else int(fields[19])


def open_pidfd(pid):
    if not callable(getattr(os, "pidfd_open", None)) or not callable(getattr(signal, "pidfd_send_signal", None)):
        return None
    try:
        return os.pidfd_open(pid)
    except OSError as exc:
        if exc.errno != errno.ENOSYS:
            raise
        return None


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
    pid = int(proc.name)
    started = start_ticks(proc)
    if started is None:
        raise SystemExit("Original trainer has exited. No process signalled.")
    fd = open_pidfd(pid)

    def exited(timeout):
        if fd is not None:
            return bool(select.select([fd], [], [], timeout)[0])
        if timeout:
            time.sleep(timeout)
        return start_ticks(proc) != started

    try:
        if active_run(proc, work) != run or start_ticks(proc) != started:
            raise SystemExit("Trainer changed during verification. No process signalled.")
        if fd is None:
            print("Using /proc to verify the original trainer PID and start time")
        last = completed(folder)
        target = min(last + 1, 60)
        print(f"Context {variant} | PID {proc.name} | waiting for epoch {target} to finish validation and save")
        while completed(folder) < target:
            if exited(1):
                if completed(folder) < target:
                    raise SystemExit("Original trainer exited before saving the requested epoch.")
                return
        if any((folder / f).stat().st_size == 0 for f in ("last.ckpt", "best_in_gate_iou.ckpt")):
            raise SystemExit("Empty checkpoint. Original trainer left running.")
        if exited(0):
            return
        if completed(folder) != target or active_run(proc, work) != run or start_ticks(proc) != started:
            raise SystemExit("Run changed during handoff. No process signalled.")
        # The old launcher uses set -e and pipefail. Its failed pipeline exits before starting C.
        if fd is None:
            os.kill(pid, signal.SIGTERM)
        else:
            signal.pidfd_send_signal(fd, signal.SIGTERM)
        print(f"Context {variant} epoch {target} saved. Sent SIGTERM to trainer {pid}, waiting for the lock.")
    finally:
        if fd is not None:
            os.close(fd)


if __name__ == "__main__":
    handoff(Path(sys.argv[1]))
