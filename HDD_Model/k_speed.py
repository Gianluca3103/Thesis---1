"""Time real four-step K updates in disposable workers before optionally resuming."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from .shards import write_json


def flags(reuse, recompute):
    return ["--k-recompute", str(recompute)] + (["--k-reuse"] if reuse else [])


def benchmark(command, folder, train_size):
    trial = command.copy()
    trial.remove("--report-thresholds")
    i = trial.index("--best-copy")
    del trial[i:i + 2]
    latest = Path(trial[trial.index("--output") + 1]) / "spconv/last.ckpt"
    if latest.is_file():
        trial.append("--benchmark-resume")
    report = folder / "results.json"
    results = {"source": str(latest) if latest.is_file() else "fresh", "trials": []}
    print(f"K benchmark | {results['source']} | 384 timed views per trial | {report}", flush=True)

    def measure(reuse, recompute):
        name = f"{len(results['trials']) + 1}-reuse{int(reuse)}-recompute{recompute}"
        path, log = folder / f"{name}.json", folder / f"{name}.log"
        cmd = trial + flags(reuse, recompute) + [
            "--benchmark-frames", "384", "--benchmark-report", str(path)]
        print(f"Testing {name} | {log.name}", flush=True)
        row = dict(name=name, reuse=reuse, recompute=recompute)
        with log.open("w") as stream:
            proc = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT)
        if proc.returncode:
            error = log.read_text(errors="replace")
            row["status"] = "OOM" if "out of memory" in error.lower() else "failed"
            print(f"  {row['status']} | {log}", flush=True)
            if row["status"] == "failed":
                print(error[-700:], flush=True)
        else:
            row.update(json.loads(path.read_text()))
            peak = row["peak_reserved_bytes"]
            row["status"] = "ok" if peak <= .90 * row["available_bytes"] else "low headroom"
            if not row["dense_ok"]:
                row["status"] = "dense OOM"
            row["estimated_train_seconds"] = train_size / row["frames_per_second"]
            print(f"  {row['frames_per_second']:.2f} views/s | {peak / 2**30:.2f} GiB peak "
                  f"| {row['estimated_train_seconds']:.0f}s/epoch training only | {row['status']}", flush=True)
        results["trials"].append(row)
        write_json(report, results)
        return row

    baseline = measure(False, 4)
    if "frames_per_second" not in baseline:
        raise SystemExit("Standard K failed the benchmark. Check the baseline log before training.")
    if baseline["status"] != "ok":
        print("Standard K has limited memory for the largest views. Its existing microbatch "
              "retry remains available during training.", flush=True)
    selected = baseline
    for reuse, recompute in [(True, 4), (True, 0), (True, 1), (True, 2), (True, 3),
                             (False, 0), (False, 2)]:
        measure(reuse, recompute)
    winner = max((r for r in results["trials"][1:] if r["status"] == "ok"),
                 key=lambda r: r["frames_per_second"], default=None)
    # Confirm the gain in reverse order to reduce sensitivity to warmup and clock drift.
    if winner and winner["frames_per_second"] >= baseline["frames_per_second"] * 1.02:
        repeat = measure(winner["reuse"], winner["recompute"])
        control = measure(False, 4)
        if (repeat["status"] == "ok" and "frames_per_second" in control and
                repeat["frames_per_second"] >= control["frames_per_second"] * 1.02):
            selected = winner
            gains = [winner["frames_per_second"] / baseline["frames_per_second"] - 1,
                     repeat["frames_per_second"] / control["frames_per_second"] - 1]
            results["throughput_gains"] = gains
            print(f"Training throughput gains versus standard K {gains[0]:+.1%} and {gains[1]:+.1%}")
    chosen = flags(selected["reuse"], selected["recompute"])
    results.update(selected=selected["name"], flags=chosen)
    write_json(report, results)
    if selected is baseline:
        print("No candidate passed the memory checks and beat standard K by 2% twice.")
    print(f"Selected {selected['name']} | Report {report}", flush=True)
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--benchmark-k", action="store_true")
    mode.add_argument("--fast-k", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cmd = args.command[1:] if args.command[:1] == ["--"] else args.command
    if "--ablation-k" not in cmd or "--activation-checkpoint" not in cmd:
        parser.error("Use resume_aeva_spconv.sh with --benchmark-k or --fast-k")
    parent = Path(cmd[cmd.index("--output") + 1]).parent / "benchmarks"
    parent.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="k-speed-", dir=parent))
    cache = Path(cmd[cmd.index("--cache") + 1])
    shards = json.loads((cache / "manifest.json").read_text())["splits"]["train"]
    chosen = benchmark(cmd, folder, sum(shard["count"] for shard in shards))
    if args.fast_k:
        print("Starting or resuming K from the saved training state.", flush=True)
        subprocess.run(cmd + chosen, check=True)


if __name__ == "__main__":
    main()
