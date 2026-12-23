"""Compare equivalent AURA training paths in isolated processes and resume cosine training."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from .shards import write_json


def hardware_sweep(command, mode, folder, batch, workers, checkpoint, train_size):
    """Use one implementation and checkpoint throughout. Never launch training."""
    trials = []
    def measure(b, w, ck):
        name = f"batch{b}-workers{w}-checkpoint{int(ck)}"
        path, log = folder / f"{name}.json", folder / f"{name}.log"
        cmd = command.copy()
        cmd[cmd.index("--batch-size") + 1] = str(b)
        cmd[cmd.index("--workers") + 1] = str(w)
        if "--activation-checkpoint" in cmd:
            cmd.remove("--activation-checkpoint")
        if ck:
            cmd.append("--activation-checkpoint")
        cmd.extend(["--spconv-speed", mode, "--benchmark-resume", "--benchmark-frames", "384",
                    "--benchmark-report", str(path)])
        print(f"Testing {name}", flush=True)
        row = dict(batch=b, workers=w, activation_checkpoint=ck, name=name)
        with log.open("w") as stream:
            proc = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT)
        if proc.returncode:
            error = log.read_text(errors="replace")
            row["status"] = "OOM" if "out of memory" in error.lower() else "failed"
            print(f"  {row['status']} | {log}")
            if row["status"] == "failed":
                print(error[-500:])
        else:
            row.update(json.loads(path.read_text()))
            peak = row["peak_reserved_bytes"]
            row["status"] = "ok" if peak <= .90 * row["available_bytes"] else "low headroom"
            row["estimated_train_seconds"] = train_size / row["frames_per_second"]
            print(f"  {row['frames_per_second']:.2f} views/s | {peak / 2**30:.2f} GiB | {row['status']}")
        trials.append(row)
        write_json(folder / "hardware.json", {"implementation": mode, "trials": trials})
        return row

    def best(rows):
        return max((r for r in rows if r["status"] == "ok"),
                   key=lambda r: r["frames_per_second"], default=None)

    print(f"Benchmark only | {mode} | 96 warmup + 384 timed views per trial")
    for b in dict.fromkeys((batch, 2, 4, 6, 8, 12, 16)):
        probes = [measure(b, 4, flag) for flag in (False, True)]
        winner = best(probes)
        settings = {winner["activation_checkpoint"]} if winner else set()
        if b == batch:
            settings.add(checkpoint)
        if not settings:
            print(f"Skipping worker sweep at batch {b}: neither probe qualified")
        for flag in sorted(settings):
            for w in dict.fromkeys((workers, 1, 2, 8, 12, 16, 20, 24)):
                if w != 4:
                    measure(b, w, flag)

    same = best(r for r in trials if r["batch"] == batch and r["activation_checkpoint"] == checkpoint)
    overall = best(trials)
    write_json(folder / "hardware.json", {"implementation": mode, "trials": trials,
                                          "resume_compatible": same, "fastest_tested": overall})
    for label, item in (("Resume compatible", same), ("Fastest tested", overall)):
        if item:
            print(f"{label} | {item['name']} | {item['frames_per_second']:.2f} views/s | "
                  f"estimated {item['estimated_train_seconds']:.0f}s training only")
        else:
            print(f"{label} | no qualifying trial")
    print(f"Report: {folder / 'hardware.json'}")
    if not overall:
        raise SystemExit("No qualifying configuration")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--hardware", action="store_true", help="Benchmark batches and workers, then exit")
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    root = args.work
    old = root / "aeva20_5_5_100_x0_t999"
    run = root / "aeva20_5_5_100_x0_cosine"
    models = run / "models"
    last = models / "spconv/last.ckpt"
    if not last.is_file():
        raise SystemExit(f"No cosine checkpoint at {last}. Finish at least one epoch before restarting.")
    saved = torch.load(last, map_location="meta", weights_only=False)
    identity = saved["identity"]
    training = identity["training"]
    if training["forward_timestep"] is not None:
        raise SystemExit("Expected random forward timesteps in the cosine checkpoint")
    if saved["epoch"] >= args.epochs and not (args.check_only or args.hardware):
        raise SystemExit(f"Already completed {saved['epoch']} epochs")
    workers = json.loads((old / "benchmarks/spconv/results.json").read_text())["selected"]["workers"]
    batch = training["batch_size"]
    manifest = json.loads((root / "cache/manifest.json").read_text())
    train_size = sum(shard["count"] for shard in manifest["splits"]["train"])
    print(f"Cosine epoch {saved['epoch']} | batch {batch} | workers {workers} | {last}", flush=True)
    bench = run / "benchmarks"
    bench.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="speed-", dir=bench))
    print(f"Benchmark reports and logs in {folder}", flush=True)
    command = [sys.executable, "-u", "-m", "HDD_Model.train", "spconv",
               "--cache", str(root / "cache"), "--ssd-index", str(root / "ssd_index" / identity["dataset"]),
               "--output", str(models), "--encoders", str(old / "models/autoencoders"),
               "--batch-size", str(batch), "--workers", str(workers), "--epochs", str(args.epochs),
               "--lr", str(identity["lr"]), "--seed", str(training["seed"])]
    if training["activation_checkpoint"]:
        command.append("--activation-checkpoint")
    results = {}
    frames = max(1, 384 // batch) * batch
    for mode in ("original", "serial", "batched"):
        print(f"Timing {mode} on the same {frames} training views after warmup", flush=True)
        path = folder / f"{mode}.json"
        log = folder / f"{mode}.log"
        with log.open("w") as stream:
            trial = subprocess.run(command + ["--spconv-speed", mode, "--benchmark-resume",
                                              "--benchmark-frames", str(frames), "--benchmark-report", str(path)],
                                   stdout=stream, stderr=subprocess.STDOUT)
        if trial.returncode:
            print(log.read_text(errors="replace")[-1200:])
            if mode == "original":
                raise SystemExit(f"Reference benchmark failed. See {log}")
            print(f"Skipping failed candidate. See {log}")
            continue
        report = json.loads(path.read_text())
        fps = report["frames_per_second"]
        peak = report["peak_reserved_bytes"]
        print(f"{mode}: {fps:.2f} views/s | peak {peak/2**30:.2f} GiB | "
              f"estimated training pass {train_size/fps:.1f}s (excludes validation)", flush=True)
        if mode != "original" and peak > .90 * report["available_bytes"]:
            print("Insufficient memory headroom for this candidate")
            continue
        results[mode] = fps
    winner = max(results, key=results.get)
    if results[winner] < 1.02 * results["original"]:
        winner = "original"
    write_json(folder / "selection.json", {"epoch": saved["epoch"], "views_per_second": results,
                                           "selected": winner, "batch_size": batch, "workers": workers})
    print(f"Selected {winner} | throughput change {results[winner]/results['original']-1:+.1%}", flush=True)
    if args.hardware:
        hardware_sweep(command, winner, folder, batch, workers, training["activation_checkpoint"], train_size)
    elif not args.check_only:
        subprocess.run(command + ["--spconv-speed", winner, "--best-copy",
                                  str(root.parent / "Gianluca/cosineschedulerrun.ckpt")], check=True)


if __name__ == "__main__":
    main()
