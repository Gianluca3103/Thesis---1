"""Prepare AURA training inputs, benchmark each stage, then train in dependency order."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

from .shards import write_json
from .ssd_cache import prepare_index


def train_command(phase, cache, index, models, epochs, batch_size, workers, activation_checkpoint):
    command = [
        sys.executable, "-u", "-m", "HDD_Model.train", phase, "--cache", str(cache),
        "--ssd-index", str(index), "--output", str(models), "--batch-size", str(batch_size),
        "--workers", str(workers),
    ]
    if phase == "spconv":
        command.extend(["--epochs", str(epochs), "--forward-timestep", "999", "--lr", "0.0002"])
        if activation_checkpoint:
            command.append("--activation-checkpoint")
    else:
        command.extend(["--encoder-epochs", str(epochs)])
    return command


def fastest(trials):
    return max((trial for trial in trials if trial["status"] == "ok"),
               key=lambda trial: trial["frames_per_second"], default=None)


def benchmark(phase, cache, index, models, epochs, folder, gpu):
    folder.mkdir(parents=True, exist_ok=True)
    report = folder / "results.json"
    frames = 192 if phase == "spconv" else 384
    identity = {"phase": phase, "cache": index.name, "gpu": gpu, "frames": frames}
    results = {"identity": identity, "trials": []}
    if report.is_file():
        results = json.loads(report.read_text())
        if results["identity"] != identity:
            raise ValueError(f"Different cache or GPU at {report}")
        if results.get("selected"):
            return results["selected"]

    def trial(batch, workers, checkpoint=False):
        name = f"batch{batch}-workers{workers}-checkpoint{int(checkpoint)}"
        for previous in results["trials"]:
            if previous["name"] == name:
                return previous
        path = folder / f"{name}.json"
        log = folder / f"{name}.log"
        settings = {"batch_size": batch, "workers": workers, "activation_checkpoint": checkpoint}
        command = train_command(phase, cache, index, models, epochs, **settings)
        command.extend(["--benchmark-frames", str(frames), "--benchmark-report", str(path)])
        print(f"Benchmark {phase} | {name}", flush=True)
        with log.open("w") as stream:
            proc = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
        result = {"name": name, **settings}
        if proc.returncode:
            output = log.read_text(errors="replace")
            failure = output.lower()
            if any(msg in failure for msg in ("too many open files", "resource temporarily unavailable",
                                              "dataloader worker (pid", "failed to create a new shared memory")):
                result["status"] = "worker resource limit"
            elif any(msg in failure for msg in ("out of memory", "cudaerrormemoryallocation",
                                              "bad_alloc", "insufficient shared memory", "bus error")):
                result["status"] = "memory limit"
            elif any(msg in failure for msg in ("floatingpointerror", "nonfinite", "non-finite")):
                result["status"] = "nonfinite update"
            else:
                print(output[-3000:], flush=True)
                raise RuntimeError(f"Benchmark failed. See {log}")
        else:
            result.update(json.loads(path.read_text()))
            peak = result["peak_reserved_bytes"]
            result["status"] = "ok" if peak <= .90 * result["available_bytes"] else "low memory headroom"
            print(f"  {result['frames_per_second']:.2f} views/s | peak {peak / 2**30:.2f} GiB")
        if result["status"] != "ok":
            print(f"  Skipped: {result['status']}")
        results["trials"].append(result)
        write_json(report, results)
        return result

    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    initial_workers = min(4, cpus)
    batches = (1, 2, 4, 8, 12, 16)
    if phase == "radar":
        batches = (1, 4, 8, 16, 32, 64)
    for batch in batches:
        regular = trial(batch, initial_workers)
        if regular["status"] == "worker resource limit" and initial_workers:
            initial_workers = 0
            regular = trial(batch, initial_workers)
        if phase == "spconv" and (batch >= 4 or regular["status"] != "ok"):
            alternate = trial(batch, initial_workers, True)
            if regular["status"] != "ok" and alternate["status"] != "ok":
                break
        elif regular["status"] == "memory limit":
            break
    candidate = fastest(results["trials"])
    if candidate is None:
        raise RuntimeError(f"No successful trial with 10% GPU memory headroom. See {report}")
    for workers in (0, 1, 2, 4, 8, 16, 24):
        if workers <= cpus:
            trial(candidate["batch_size"], workers, candidate["activation_checkpoint"])
    results["selected"] = fastest(results["trials"])
    write_json(report, results)
    return results["selected"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--gpu-name", required=True)
    parser.add_argument("--spconv-epochs", type=int, default=100)
    args = parser.parse_args()
    if args.spconv_epochs < 1:
        parser.error("SpConv epochs must be positive")
    torch.set_num_threads(1)
    cache = args.work / "cache"
    index = prepare_index(cache, args.work / "ssd_index")
    run = args.work / "aeva20_5_5_100_x0_t999"
    models = run / "models"
    schedule = [("clean", 5), ("faulty", 5), ("radar", 100), ("spconv", args.spconv_epochs)]
    for phase, epochs in schedule:
        print(f"\n{phase} | {epochs} epochs | {args.gpu_name}", flush=True)
        best = benchmark(phase, cache, index, models, epochs, run / "benchmarks" / phase, args.gpu_name)
        print(f"Selected {best['name']} at {best['frames_per_second']:.2f} views/s", flush=True)
        command = train_command(phase, cache, index, models, epochs, best["batch_size"],
                                best["workers"], best["activation_checkpoint"])
        subprocess.run(command, check=True)
    print(f"Finished. Test metrics: {models / 'spconv/test.json'}")


if __name__ == "__main__":
    main()
