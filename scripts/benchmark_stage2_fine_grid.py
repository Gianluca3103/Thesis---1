"""Compare fine-grid SpConv throughput on the rebuilt Stage II caches."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--spconv-levels", type=int, choices=(3, 4), default=4)
    parser.add_argument("--frames", type=int, default=96,
                        help="Measured frames per trial after at least 64 warmup frames")
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=(1, 2, 4, 8),
                        help="Batch sizes to test before tuning the worker count")
    parser.add_argument("--launcher-mode", choices=("spconv", "spconv-divisor1", "spconv-divisor1-offset"),
                        help="Benchmark the selected launcher configuration and its environment settings")
    parser.add_argument("--report", type=Path, help="Also write the benchmark report at this path")
    parser.add_argument("--resume-throughput", type=Path,
                        help="Reuse completed trials from this directory with the same model and data")
    args = parser.parse_args()
    batch_sizes = sorted(set(args.batch_sizes))
    if args.frames < 8 or any(batch < 1 or args.frames % batch for batch in batch_sizes):
        parser.error("--frames must be at least 8 and divisible by every positive batch size")

    cache = args.base / "Cache"
    run = (Path(os.environ["OUT"]) if args.launcher_mode and "OUT" in os.environ
           else args.base / "sensor_fusion_outputs" / "stage2_fine_grid_256")
    autoencoders = run / "autoencoders"
    radar = cache / "radar_filtered_cache6vox_1p6m"
    vod = (args.base.parent / "View-of-Delft" / "view_of_delft_detection_PUBLIC" /
           "view_of_delft_PUBLIC")
    denoiser = "spconv_3level_mse0.5_bce1.5" if args.spconv_levels == 3 else "spconv"
    last = run / denoiser / "last.ckpt"
    resume = not args.launcher_mode and last.is_file()
    training = {
        "lr": 2e-4, "latent_scale": 4.0, "prediction_type": "x0",
        "mse_weight": 0.2, "bce_weight": 2.0, "rollout_steps": 8,
        "gradient_steps": 8, "validation_steps": 8, "seed": 3103,
    }
    if args.spconv_levels == 3:
        training.update(mse_weight=0.5, bce_weight=1.5)
    if resume:
        identity = torch.load(last, map_location="meta", weights_only=True)["identity"]
        if (identity["architecture"] != "spconv_unet_fine_grid" or
                identity.get("spconv_levels", 4) != args.spconv_levels):
            raise ValueError(f"Expected a fine-grid SpConv checkpoint at {last}")
        training.update(identity["training"])
        training.pop("batch_size")

    command = [
        sys.executable, "-u", "-m", "scripts.train_stage2_minkowski_completion",
        "--vod-root", str(vod), "--data-cache-root", str(cache / "fixed_frames"),
        "--support-cache-root", str(cache / "radar_support6vox_1p6m"),
        "--min-distinct-radar-voxels", "6",
        "--faulty-root", str(cache / "partial_loss_faults"),
        "--fault-region-root", str(cache / "fault_regions"),
        "--radar-cache-root", str(radar), "--radar-feature-root", str(radar),
        "--lidar-checkpoint", str(autoencoders / "clean_lidar" / "best.ckpt"),
        "--faulty-lidar-checkpoint", str(autoencoders / "faulty_lidar_voxel" / "best.ckpt"),
        "--radar-checkpoint", str(autoencoders / "radar_voxel" / "best.ckpt"),
        "--architecture", "spconv_unet_fine_grid", "--spconv-levels", str(args.spconv_levels),
        "--radar-encoder", "voxel", "--faulty-lidar-encoder", "voxel",
        "--benchmark-frames", str(args.frames), "--benchmark-timing",
    ]
    for key, value in training.items():
        command.extend(("--" + key.replace("_", "-"), str(value)))
    if resume:
        command.extend(("--resume", str(last)))

    benchmark_root = run / "benchmarks"
    benchmark_root.mkdir(parents=True, exist_ok=True)
    output = (args.resume_throughput.resolve() if args.resume_throughput is not None
              else Path(tempfile.mkdtemp(prefix="throughput-", dir=benchmark_root)))
    if args.resume_throughput is not None and (
            not output.is_dir() or output.parent != benchmark_root.resolve()):
        parser.error("The resume directory must be an existing throughput directory under this run's benchmarks")
    trials = []
    print(f"Reports: {output}", flush=True)
    if resume:
        print(f"Each trial starts from {last}.", flush=True)
    else:
        print("Each trial starts from the same seeded initialization.", flush=True)
    print(f"Each trial warms up on at least 64 frames, times {args.frames} frames, "
          "then checks data wait separately.", flush=True)

    def measure(batch_size: int, checkpoint: bool, workers: int) -> dict:
        mode = "on" if checkpoint else "off"
        name = f"batch{batch_size}-checkpoint-{mode}-workers{workers}"
        trial_dir = output / name
        trial_dir.mkdir(exist_ok=args.resume_throughput is not None)
        log_path = trial_dir / "trial.log"
        result_path = trial_dir / "benchmark.json"
        trial_command = [
            *command, "--output-root", str(trial_dir), "--batch-size", str(batch_size),
            "--workers", str(workers),
        ]
        env = None
        if args.launcher_mode:
            trial_command = ["bash", str(Path(__file__).with_name("run_stage2_fine_grid_ubuntu.sh")),
                             args.launcher_mode]
            env = dict(os.environ, BASE=str(args.base), OUT=str(run), BATCH_SIZE=str(batch_size),
                       WORKERS=str(workers), SPCONV_LEVELS=str(args.spconv_levels),
                       RADAR_ACTIVATION_CHECKPOINT=mode, RADAR_BENCHMARK_DIR=str(trial_dir),
                       RADAR_BENCHMARK_FRAMES=str(args.frames))
        elif checkpoint:
            trial_command.append("--activation-checkpoint")
        completed = None
        if args.resume_throughput is not None and result_path.is_file():
            result = json.loads(result_path.read_text(encoding="utf-8"))
            if (result.get("batch_size"), result.get("activation_checkpoint"),
                    result.get("measured_frames")) != (batch_size, checkpoint, args.frames):
                raise ValueError(f"Existing benchmark settings differ: {result_path}")
            print(f"Reusing {name}", flush=True)
        else:
            print(f"Running {name}", flush=True)
            if log_path.is_file():
                log_path = trial_dir / "trial-resume.log"
            with log_path.open("w", encoding="utf-8") as log:
                completed = subprocess.run(trial_command, stdout=log, stderr=subprocess.STDOUT, env=env)
        if completed is not None and completed.returncode:
            log_text = log_path.read_text(encoding="utf-8", errors="replace")
            failure = log_text.lower()
            if "out of memory" in failure:
                status = "CUDA out of memory"
            elif "bus error" in failure or "insufficient shared memory" in failure:
                status = "data-loader shared memory exhausted"
            else:
                print("\n".join(log_text.splitlines()[-16:]), flush=True)
                raise RuntimeError(f"Benchmark failed; see {log_path}")
            result = {"fit": False, "status": status}
            print(f"  {status}", flush=True)
        else:
            if completed is not None:
                result = json.loads(result_path.read_text(encoding="utf-8"))
            result["fit"] = result["peak_reserved_bytes"] <= 0.9 * result["available_bytes"]
            timing = result["timing"]
            waiting = timing["steady_data_wait_seconds_per_batch"]
            compute = timing["compute_seconds_per_batch"]
            data_wait_percent = 100 * waiting / (waiting + compute)
            result["data_wait_percent"] = data_wait_percent
            print(f"  {result['frames_per_second']:.2f} frames/s | "
                  f"{result['peak_reserved_bytes'] / 2**30:.2f} GiB reserved | "
                  f"{waiting * 1000:.1f} ms data wait / {compute * 1000:.1f} ms compute "
                  f"per batch ({data_wait_percent:.1f}% waiting)", flush=True)
        result.update(name=name, batch_size=batch_size, activation_checkpoint=checkpoint,
                      workers=workers)
        trials.append(result)
        return result

    if 1 in batch_sizes:
        measure(1, True, 4)
        measure(1, False, 4)
    for batch in batch_sizes:
        if batch == 1:
            continue
        trial = measure(batch, False, 4)
        checkpointed = measure(batch, True, 4) if args.launcher_mode or not trial["fit"] else None
        if not trial["fit"] and not checkpointed["fit"]:
            break
    fastest = max((trial for trial in trials if trial["fit"]),
                  key=lambda trial: trial["frames_per_second"], default=None)
    if fastest is not None:
        cpu_slots = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
        for workers in ((8, 16, 24) if args.launcher_mode else (8, 16)):
            if workers <= (cpu_slots or 1):
                measure(fastest["batch_size"], fastest["activation_checkpoint"], workers)
    ranked = sorted((trial for trial in trials if trial["fit"]),
                    key=lambda trial: trial["frames_per_second"], reverse=True)
    best = ranked[0] if ranked else None
    report = output / "results.json"
    results = json.dumps({"spconv_levels": args.spconv_levels, "selected": best,
                          "trials": trials}, indent=2) + "\n"
    report.write_text(results)
    if args.report:
        args.report.write_text(results)
    if best is None:
        raise RuntimeError(f"No trial left 10% GPU memory headroom. See {report}")
    print(f"Fastest with memory headroom: {best['name']} at "
          f"{best['frames_per_second']:.2f} frames/s. Results: {report}", flush=True)


if __name__ == "__main__":
    main()
