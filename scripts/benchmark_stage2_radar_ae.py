"""Select radar voxel autoencoder throughput settings using real training batches."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=1536)
    parser.add_argument("trainer_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    batches = (4, 8, 12, 16, 24, 32, 48, 64, 96)
    if args.frames < 1 or any(args.frames % batch for batch in batches):
        parser.error("Measured frames must be positive and divisible by each trial batch size")
    if not args.trainer_args or args.trainer_args[0] != "--":
        parser.error("Pass the radar AE trainer arguments after --")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="radar-ae-benchmark-", dir=args.report.parent))
    print(f"Radar AE benchmark logs: {output}", flush=True)
    trials = []

    def measure(batch: int, workers: int) -> dict:
        name = f"batch{batch}-workers{workers}"
        print(f"Radar AE benchmark {name}", flush=True)
        log_path = output / f"{name}.log"
        result_path = output / f"{name}.json"
        command = [sys.executable, "-u", "-m",
                   "models.radar_lidar_crossmodal_v1.train_radar_self_autoencoder",
                   *args.trainer_args[1:], "--batch-size", str(batch), "--num-workers", str(workers),
                   "--benchmark-frames", str(args.frames), "--benchmark-report", str(result_path)]
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        if process.returncode == 0:
            result = json.loads(result_path.read_text(encoding="utf-8"))
            reserved = result["peak_reserved_bytes"]
            result["fit"] = reserved <= 0.9 * result["available_bytes"]
            print(f"  {result['frames_per_second']:.2f} frames/s | {reserved / 2**30:.2f} GiB reserved",
                  flush=True)
        else:
            log_text = log_path.read_text(encoding="utf-8", errors="replace")
            failure = log_text.lower()
            if any(reason in failure for reason in ("out of memory", "cudaerrormemoryallocation")):
                status = "CUDA out of memory"
            elif any(reason in failure for reason in ("bus error", "insufficient shared memory")):
                status = "data loader exhausted shared memory"
            elif any(reason in failure for reason in ("non-finite", "nonfinite")):
                status = "non-finite loss or gradients"
            else:
                print("\n".join(log_text.splitlines()[-12:]), flush=True)
                raise RuntimeError(f"Radar AE benchmark failed. See {log_path}")
            print(f"  {status}", flush=True)
            result = {"fit": False, "status": status}
        result.update(batch_size=batch, workers=workers)
        trials.append(result)
        return result

    cpu_slots = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    baseline_workers = min(4, cpu_slots)
    for batch in batches:
        trial = measure(batch, baseline_workers)
        if trial.get("status") == "CUDA out of memory":
            break
    eligible = [trial for trial in trials if trial["fit"]]
    if eligible:
        initial = max(eligible, key=lambda trial: trial["frames_per_second"])
        for workers in (0, 2, 8, 12, 16, 24):
            if workers <= cpu_slots and workers != baseline_workers:
                measure(initial["batch_size"], workers)
    best = max((trial for trial in trials if trial["fit"]),
               key=lambda trial: trial["frames_per_second"], default=None)
    report = {"selected": best, "trials": trials, "details": str(output)}
    if best is None:
        (output / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        raise RuntimeError(f"No finite radar AE trial left 10% GPU memory headroom. See {output}")
    temporary = output / "results.json"
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.report)
    print(f"Fastest radar AE with memory headroom: batch {best['batch_size']}, "
          f"{best['workers']} workers at {best['frames_per_second']:.2f} frames/s. {args.report}", flush=True)


if __name__ == "__main__":
    main()
