"""Continue the existing 1.6 m trial without changing the paired checkpoint identity."""
import argparse
import gc
import json
import os
from pathlib import Path
import re
import shutil
import signal
import time

from HDD_Model.context_handoff import command, open_pidfd, start_ticks

PAIR = ["-u", "-m", "aura_fog.run_radius"]


def paired_trainer(proc, work):
    """Match the original trainer, excluding workers and unrelated jobs."""
    out = work / "r2-xgb-radius"
    try:
        if proc.stat().st_uid != os.getuid():
            return False
        args = command(proc)
        expected = PAIR + ["--work", str(work), "--cache", str(out / "gates"), "--out", str(out)]
        if args[1:1+len(expected)] != expected:
            return False
        if not (proc / "fd/9").samefile(work / ".pipeline.lock"):
            return False
        if not (proc / "fd/1").samefile(out / "overnight.log"):
            return False
        parent = (proc / "status").read_text().split("\nPPid:", 1)[1].split()[0]
        return (command(proc.parent / parent)[1:4] != PAIR and
                (proc / "comm").read_text().strip().startswith("python"))
    except (OSError, ValueError, IndexError):
        return False


def active_epoch(log):
    # tqdm separates progress updates by carriage returns. Include the last
    # train line even if the validation progress has already filled many lines.
    with log.open("rb") as f:
        f.seek(max(0, f.seek(0, 2) - 2*1024**2))
        matches = re.findall(rb"Stage II spconv_unet_fine_grid (1\.6|3\.2) m train (\d+):", f.read())
    if not matches:
        raise SystemExit("Cannot identify the active radius. No job stopped.")
    radius, epoch = matches[-1]
    return float(radius), int(epoch)


def completed(folder):
    # Trial.step publishes history.json after both checkpoint files are safe.
    return int(json.loads((folder / "history.json").read_bytes())[-1]["epoch"])


def check_resume(out):
    """Verify the saved model before interrupting an active paired job."""
    import torch
    from .run_radius import require, sha256

    last = torch.load(out / "radius-1.6/last.ckpt", map_location="meta", weights_only=True)
    train = last["identity"]["training"]
    expected = [sha256(Path(__file__).with_name(k + ".py"))
                for k in ("run_radius", "radius_eval", "radius_model")]
    require(train["radius_m"] == 1.6 and train["implementation"] == expected
            and train["initial_sha256"] == sha256(out / "initial.ckpt")
            and train["gate_plan"] == sha256(out / "gates/ready.json")
            and all(last.get(k) for k in ("history", "model", "optimizer", "ema_model", "best")),
            "The 1.6 m checkpoint does not match the resume files. No job stopped.")
    require(shutil.disk_usage(out).free > 1024**3, "Free space on SSD2 before switching.")


def handoff(work, processes=Path("/proc")):
    matches = [p for p in processes.glob("[0-9]*") if paired_trainer(p, work)]
    if len(matches) != 1:
        raise SystemExit("GPU lock busy and no unique original paired trainer found. No job stopped.")
    proc, = matches
    pid = int(proc.name)
    started = start_ticks(proc)
    if started is None:
        return
    fd = open_pidfd(pid)
    out = work / "r2-xgb-radius"
    folder = out / "radius-1.6"
    try:
        radius, epoch = active_epoch(out / "overnight.log")
        if radius == 1.6 and completed(folder) < epoch:
            print(f"Waiting for 1.6 m epoch {epoch} to finish validation and save.")
            while completed(folder) < epoch:
                if start_ticks(proc) != started:
                    print("Original trainer exited. Using its last complete checkpoint.")
                    return
                time.sleep(2)
        if start_ticks(proc) != started:
            return
        if not paired_trainer(proc, work) or start_ticks(proc) != started:
            raise SystemExit("Trainer identity changed. No job stopped.")
        if not (folder / "last.ckpt").stat().st_size:
            raise SystemExit("Missing 1.6 m checkpoint. No job stopped.")
        print(f"1.6 m epoch {completed(folder)} saved. Stopping paired trainer {pid}.")
        if fd is None:
            os.kill(pid, signal.SIGTERM)
        else:
            signal.pidfd_send_signal(fd, signal.SIGTERM)
    finally:
        if fd is not None:
            os.close(fd)


def resume(args):
    import torch
    from .run_radius import Trial, compare, read, require

    torch.set_num_threads(1)
    require(torch.cuda.is_available(), "Use the Stage II CUDA environment")
    require(read(args.cache / "ready.json") == read(args.cache / "plan.json"), "Incomplete gate plan")
    folder = args.out / "radius-1.6"
    require((folder / "last.ckpt").is_file(), "No 1.6 m checkpoint to resume")
    trial = Trial(args, 1.6)
    require(trial.epoch > 0, "Refusing to restart from scratch")
    print(f"1.6 m only | best fault-area IoU {trial.best['score']:.3%} at epoch {trial.best['epoch']}")
    while not trial.done():
        require(shutil.disk_usage(args.out).free > 1024**3, "Low SSD2 space. Free space and resume.")
        trial.step()
        gc.collect()
        torch.cuda.empty_cache()
    trial.train = trial.val = None
    compare(folder, [trial.finish()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--handoff", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--sites", type=int, default=220000)
    args = parser.parse_args()
    args.out = args.work / "r2-xgb-radius"
    args.cache = args.out / "gates"
    if args.handoff:
        check_resume(args.out)
        handoff(args.work)
    else:
        resume(args)
