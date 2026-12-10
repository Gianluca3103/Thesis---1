"""Train the scored Stage II setup in alternating or fresh-radar mode."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch


COMMIT = "c383bce3f940afd6f735890015c3b6aabf9fd3be"
GRADIENT_STEPS = 32
SHARED_GRID_SPCONV = "spconv_unet_shared_grid"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def matching_checkpoint(paths: list[Path], digest: str, label: str) -> Path:
    for path in paths:
        if path.is_file() and sha256(path) == digest:
            return path
    raise ValueError(f"Could not find the recorded {label} checkpoint among {paths}")


def pinned_repo(base: Path, repo: Path | None) -> Path:
    if repo is not None:
        return repo
    repo = base / "sensor_fusion_outputs" / f"Thesis-1-stage2-parallel-sweep-{COMMIT[:7]}"
    if repo.is_dir():
        return repo
    with tempfile.TemporaryDirectory(dir=repo.parent) as temporary:
        work = Path(temporary)
        archive = work / "source.tar.gz"
        subprocess.run([
            "curl", "--fail", "--location", "--retry", "3", "--silent", "--show-error",
            "--output", str(archive),
            f"https://github.com/Gianluca3103/Thesis---1/archive/{COMMIT}.tar.gz",
        ], check=True)
        subprocess.run(["tar", "-xzf", str(archive), "-C", str(work)], check=True)
        source, = (path for path in work.iterdir() if path.is_dir())
        try:
            source.rename(repo)
        except FileExistsError:
            if not repo.is_dir():
                raise
    return repo


def cli_options(settings: dict) -> list[str]:
    return [word for key, value in settings.items() if value is not None
            for word in ("--" + key.replace("_", "-"), str(value))]


def record_plan(path: Path, existing: dict | None, plan: dict) -> None:
    if existing is not None:
        if existing != plan:
            raise ValueError(f"Different experiment recorded in {path}; use a fresh --out")
        return
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(plan, indent=2) + "\n")
    temporary.replace(path)


def run_logged(command: list[str], repo: Path, env: dict, log_path: Path, *, append: bool) -> None:
    with log_path.open("ab" if append else "wb", buffering=0) as log:
        with subprocess.Popen(command, cwd=repo, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT) as process:
            # Preserve carriage returns so each batch bar redraws one terminal line.
            for chunk in iter(lambda: process.stdout.read1(65536), b""):
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()
                log.write(chunk)
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, command)


def tune_radar(original: dict, options: list[str], training: dict, repo: Path,
               env: dict, out: Path, baseline_workers: int) -> dict:
    directory = out / "radar_benchmark"
    directory.mkdir(exist_ok=True)
    trials = []
    print("Radar tuning uses a disposable copy of the scored checkpoint for each trial. "
          "The full radar epoch starts after tuning.", flush=True)

    def measure(batch: int, activation_checkpoint: bool, workers: int, prefetch: int) -> dict:
        name = f"batch{batch}-checkpoint{'-on' if activation_checkpoint else '-off'}-w{workers}-p{prefetch}"
        log_path = directory / f"{name}.log"
        print(f"\nRadar benchmark: {name}", flush=True)
        with tempfile.TemporaryDirectory(dir=directory) as work:
            temporary = Path(work)
            resume = temporary / "start.ckpt"
            settings = dict(training, batch_size=batch)
            identity = dict(original["identity"], training=settings)
            torch.save(dict(original, identity=identity), resume)
            command = [sys.executable, "-u", "-m", "scripts.train_stage2_minkowski_completion",
                       *options, *cli_options(settings), "--resume", str(resume),
                       "--output-root", str(temporary), "--benchmark-frames", "192",
                       "--workers", str(workers), "--prefetch-factor", str(prefetch)]
            if activation_checkpoint:
                command.append("--activation-checkpoint")
            try:
                run_logged(command, repo, env, log_path, append=False)
            except subprocess.CalledProcessError:
                log = log_path.read_bytes().lower()
                if b"out of memory" in log:
                    outcome = "out of memory"
                elif b"insufficient shared memory" in log or (b"bus error" in log and b"dataloader worker" in log):
                    outcome = "data loader shared memory exhausted"
                else:
                    raise
                trial = {"batch_size": batch, "activation_checkpoint": activation_checkpoint,
                         "fit": False, "outcome": outcome}
            else:
                trial = json.loads((temporary / "benchmark.json").read_text())
                trial["fit"] = trial["peak_reserved_bytes"] <= 0.9 * trial["available_bytes"]
                print(f"{name}: {trial['frames_per_second']:.2f} frames/s, "
                      f"{trial['peak_reserved_bytes'] / 2**30:.1f} GiB reserved", flush=True)
            trial.update(workers=workers, prefetch_factor=prefetch)
            trials.append(trial)
            return trial

    can_skip_checkpointing = True
    for batch in (4, 8, 16, 32, 64):
        # Compare both modes at batch 4, then try larger batches until memory limits them.
        modes = (True, False) if batch == 4 else ((False, True) if can_skip_checkpointing else (True,))
        for activation_checkpoint in modes:
            trial = measure(batch, activation_checkpoint, baseline_workers, 2)
            if not activation_checkpoint and not trial["fit"]:
                can_skip_checkpointing = False
            if batch > 4 and trial["fit"]:
                break
        if not any(row["fit"] for row in trials if row["batch_size"] == batch):
            break
    selected = max((row for row in trials if row["fit"]),
                   key=lambda row: row["frames_per_second"], default=None)
    if selected is not None:
        batch, activation_checkpoint = selected["batch_size"], selected["activation_checkpoint"]
        cpu_slots = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
        worker_counts = sorted({min(count, cpu_slots) for count in (4, 8, 16, 24)} - {baseline_workers})
        for workers in worker_counts:
            trial = measure(batch, activation_checkpoint, workers, 2)
            if trial["fit"] and trial["frames_per_second"] > selected["frames_per_second"]:
                selected = trial
        workers = selected["workers"]
        if workers:
            for prefetch in (1, 4):
                trial = measure(batch, activation_checkpoint, workers, prefetch)
                if trial["fit"] and trial["frames_per_second"] > selected["frames_per_second"]:
                    selected = trial
    (directory / "results.json").write_text(json.dumps({"selected": selected, "trials": trials}, indent=2) + "\n")
    if selected is None:
        raise RuntimeError(f"No trial left sufficient GPU memory headroom. See {directory}")
    print(f"Selected radar batch {selected['batch_size']}, {selected['workers']} data workers, "
          f"prefetch {selected['prefetch_factor']}, activation checkpointing "
          f"{selected['activation_checkpoint']}, {selected['frames_per_second']:.2f} frames/s", flush=True)
    return selected


def train_one_epoch(module: str, output: Path, original: dict, identity: dict,
                    best_key: str, patience: int, options: list[str], repo: Path,
                    env: dict) -> None:
    output.mkdir(parents=True, exist_ok=True)
    last = output / "last.ckpt"
    history = output / "history.jsonl"
    start = original["epoch"]
    target = start + 1
    saved = torch.load(last, map_location="cpu", weights_only=True) if last.is_file() else None
    if saved is not None:
        if saved["identity"] != identity or saved["epoch"] not in (start, target):
            raise ValueError(f"Unexpected checkpoint in {output}")
        if saved["epoch"] == target:
            print(f"{module} already completed epoch {target}: {last}", flush=True)
            return
        if history.is_file():
            # The trainers log validation immediately before committing the epoch checkpoint.
            # An interrupted attempt without that checkpoint will rerun the epoch.
            history.replace(output / "interrupted_history.jsonl")
    else:
        if history.exists() or (output / "best_iou.ckpt").exists():
            raise ValueError(f"Training outputs already exist without a checkpoint in {output}")
        # Keep the scored model and optimizer, and start a fresh validation record for this run.
        initial = dict(original, identity=identity, **{best_key: -1.0}, early_stop={
            "patience": patience, "best_loss": None, "best_epoch": None,
            "bad_epochs": 0, "stopped": False,
        })
        temporary = output / "starting_checkpoint.tmp"
        torch.save(initial, temporary)
        temporary.replace(last)

    print(f"{module}: training epoch {target}", flush=True)
    command = [sys.executable, "-u", "-m", module, *options,
               "--output-root", str(output), "--epochs", str(target)]
    run_logged(command, repo, env, output / "train.log", append=True)
    saved = torch.load(last, map_location="cpu", weights_only=True)
    if saved["epoch"] != target or saved["identity"] != identity:
        raise RuntimeError(f"Expected a checkpoint for epoch {target} in {output}")


def run(args: argparse.Namespace, data: Path, source: Path, out: Path) -> None:
    report = json.loads((source / "parallel_completion.json").read_text())
    radar_path = matching_checkpoint([source / "radar_stage2/voxel_voxel/best_iou.ckpt"],
                                     report["radar_sha256"], "radar Stage II")
    radar = torch.load(radar_path, map_location="meta" if args.radar_from_scratch else "cpu",
                       weights_only=True)
    radar_id = radar["identity"]
    training = radar_id["training"]
    if (radar_id["architecture"] != "spconv_unet" or radar_id["radar_encoder"] != "voxel"
            or radar_id["faulty_lidar_encoder"] != "voxel" or radar_id["configuration_id"] is not None
            or radar_id["min_distinct_radar_voxels"] != 6 or training["rollout_steps"] != 64
            or training["gradient_steps"] != 4 or training["bce_weight"] <= 0):
        raise ValueError("Expected the scored 6-voxel SpConv model with 4 of 64 gradient steps")
    decoder_location = "minkowski_lidar_ae_stage2grid_20261125/model/best.ckpt"
    decoder = matching_checkpoint(
        [args.lidar_decoder] if args.lidar_decoder else [
            args.base / "sensor_fusion_outputs" / decoder_location, data / decoder_location,
        ], radar_id["lidar_checkpoint_sha256"], "frozen Minkowski decoder")
    encoder = matching_checkpoint([source / "radar_assets/best_encoder.ckpt"],
                                  radar_id["radar_checkpoint_sha256"], "frozen radar encoder")
    faulty = matching_checkpoint([source / "radar_stage2/faulty_lidar_voxel/best.ckpt"],
                                 radar_id["faulty_lidar_checkpoint_sha256"], "frozen faulty-LiDAR encoder")
    cache = args.cache or data / "e2e_pointnetpp1024_lpcr_stage2_partial_only_20261124"
    shared = cli_options({"data_cache_root": cache / "fixed_frames",
                          "faulty_root": cache / "partial_loss_faults",
                          "fault_region_root": cache / "fault_regions"})
    training = dict(training, gradient_steps=GRADIENT_STEPS,
                    batch_size=args.radar_batch_size or training["batch_size"])
    patience = radar.get("early_stop", {}).get("patience", 0)
    if args.radar_from_scratch:
        patience = 15
        training["lr_halving_patience"] = 5
        if args.radar_steps is not None:
            training.update(rollout_steps=args.radar_steps, validation_steps=args.radar_steps,
                            gradient_steps=min(GRADIENT_STEPS, args.radar_steps))
        if args.radar_mse_weight is not None:
            training["mse_weight"] = args.radar_mse_weight
        if args.radar_bce_weight is not None:
            training["bce_weight"] = args.radar_bce_weight
        if args.radar_prediction_type != "epsilon":
            training["prediction_type"] = args.radar_prediction_type
    radar_args = shared + cli_options({
        "vod_root": args.vod, "support_cache_root": cache / "radar_support6vox_1p6m",
        "radar_cache_root": cache / "radar_filtered_cache6vox_1p6m",
        "radar_feature_root": cache / "radar_features", "min_distinct_radar_voxels": 6,
        "radar_checkpoint": encoder, "lidar_checkpoint": decoder, "faulty_lidar_checkpoint": faulty,
        "architecture": args.radar_architecture, "radar_encoder": "voxel", "faulty_lidar_encoder": "voxel",
        "early_stop_patience": patience,
    })

    repo = pinned_repo(args.base, args.repo)
    deps = args.base / "stage2-architecture-deps"
    extra_python = [repo, deps / "python", deps / "D-PCC/models", deps / "D-PCC/models/pointops"]
    extra_libs = [Path(torch.__file__).parent / "lib", args.base / "stage2-openblas-runtime/lib"]
    env = os.environ.copy()
    for key, paths in (("PYTHONPATH", extra_python), ("LD_LIBRARY_PATH", extra_libs)):
        env[key] = os.pathsep.join([*map(str, paths), *filter(None, [env.get(key)])])
    temp = args.base / "rtmp"
    temp.mkdir(exist_ok=True)
    env.update(TMPDIR=str(temp), OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1",
               CROSSMODAL_GPU_NEIGHBORS="0")
    env.pop("TQDM_DISABLE", None)
    warning_filters = [
        env.get("PYTHONWARNINGS"),
        "ignore:`torch.cuda.amp.custom_fwd:FutureWarning:spconv.pytorch.functional",
        "ignore:`torch.cuda.amp.custom_bwd:FutureWarning:spconv.pytorch.functional",
    ]
    env["PYTHONWARNINGS"] = ",".join(filter(None, warning_filters))

    plan_path = out / "run_plan.json"
    existing_plan = json.loads(plan_path.read_text()) if plan_path.is_file() else None
    radar_out = out / "radar"
    if args.radar_from_scratch:
        plan = {"mode": "radar_from_scratch", "radar_config_sha256": report["radar_sha256"],
                "training": training, "workers": args.workers, "prefetch_factor": 2,
                "activation_checkpoint": True, "epochs": args.radar_epochs,
                "early_stop_patience": patience}
        if args.radar_architecture != "spconv_unet":
            plan["architecture"] = args.radar_architecture
        if args.radar_metrics_only and args.radar_prediction_type == "epsilon":
            plan["metrics_only_validation"] = True
        last = radar_out / "last.ckpt"
        report_path = radar_out / "selected_val_test.json"
        if existing_plan is None and (last.exists() or report_path.exists()):
            raise ValueError(f"Existing checkpoints without a fresh-radar run plan in {radar_out}")
        record_plan(plan_path, existing_plan, plan)
        if report_path.is_file():
            try:
                json.loads(report_path.read_text())
            except json.JSONDecodeError:
                print("Re-running incomplete final radar evaluation.", flush=True)
            else:
                print(f"Fresh radar training already completed: {radar_out}", flush=True)
                return
        radar_out.mkdir(exist_ok=True)
        resume = ["--resume", str(last)] if last.is_file() else []
        command = [sys.executable, "-u", "-m", "scripts.train_stage2_minkowski_completion",
                   *radar_args, *cli_options(training), *resume,
                   "--output-root", str(radar_out), "--epochs", str(args.radar_epochs),
                   "--workers", str(args.workers), "--prefetch-factor", "2",
                   "--activation-checkpoint", "--reconstruction-val-every", "1",
                   "--select-tuned-iou-checkpoints"]
        metrics_only = args.radar_metrics_only or args.radar_prediction_type == "x0"
        command.append("--metrics-only-validation" if metrics_only else "--validation-bce-every-epoch")
        if args.radar_microbatch_size is not None:
            command += ["--train-microbatch-size", str(args.radar_microbatch_size)]
        print(f"{'Resuming the fresh radar run' if resume else 'Training radar SpConv from scratch'}: {radar_out}",
              flush=True)
        run_logged(command, repo, env, radar_out / "train.log", append=True)
        return

    ground_path = matching_checkpoint(
        [args.ground_checkpoint] if args.ground_checkpoint else [
            source / "ground_model/best_iou.ckpt",
            data / "stage2_parallel_ground_radar/ground_model/best_iou.ckpt",
        ], report["ground_sha256"], "LiDAR ground")
    ground = torch.load(ground_path, map_location="cpu", weights_only=True)
    ground_config = ground["identity"]["configuration"]
    if any(ground_config[key] is not None for key in ("train_limit", "val_limit")):
        raise ValueError("Expected a full-split ground checkpoint")
    activation_checkpoint = True
    radar_workers, radar_prefetch = args.workers, 2
    if args.tune_radar:
        if existing_plan is None:
            selected = tune_radar(radar, radar_args, training, repo, env, out, args.workers)
            training["batch_size"] = selected["batch_size"]
            activation_checkpoint = selected["activation_checkpoint"]
            radar_workers, radar_prefetch = selected["workers"], selected["prefetch_factor"]
        else:
            training["batch_size"] = existing_plan["radar_batch_size"]
            activation_checkpoint = existing_plan["radar_activation_checkpoint"]
            radar_workers = existing_plan.get("radar_workers", args.workers)
            radar_prefetch = existing_plan.get("radar_prefetch_factor", 2)
    radar_id = dict(radar_id, training=training)
    plan = {"radar_sha256": report["radar_sha256"], "ground_sha256": report["ground_sha256"],
            "radar_epoch": radar["epoch"] + 1, "ground_epoch": ground["epoch"] + 1,
            "radar_batch_size": training["batch_size"], "radar_gradient_steps": GRADIENT_STEPS}
    if args.tune_radar:
        plan["radar_activation_checkpoint"] = activation_checkpoint
        if existing_plan is None or "radar_workers" in existing_plan:
            plan.update(radar_workers=radar_workers, radar_prefetch_factor=radar_prefetch)
    record_plan(plan_path, existing_plan, plan)

    ground_out = out / "ground"
    radar_args += ["--workers", str(radar_workers)]
    if args.tune_radar:
        radar_args += ["--prefetch-factor", str(radar_prefetch)]
    if activation_checkpoint:
        radar_args.append("--activation-checkpoint")
    train_one_epoch("scripts.train_stage2_minkowski_completion", radar_out, radar, radar_id,
                    "best_val_iou", radar.get("early_stop", {}).get("patience", 0),
                    radar_args + cli_options(training) + ["--resume", str(radar_out / "last.ckpt"),
                                                        "--skip-final-evaluation"], repo, env)
    train_one_epoch("scripts.train_ground_lidar_completion", ground_out, ground, ground["identity"],
                    "best_iou", ground_config["early_stop_patience"],
                    shared + cli_options(ground_config) + ["--workers", str(args.workers), "--resume"], repo, env)
    print(f"\nCompleted radar epoch {plan['radar_epoch']} and ground epoch {plan['ground_epoch']}. "
          f"Validation histories and checkpoints: {out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("/mnt/3D10B36523559581/Gianluca"))
    parser.add_argument("--vod", type=Path, default=Path(
        "/mnt/3D10B36523559581/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC"))
    for option in ("data", "run", "cache", "out", "repo", "ground-checkpoint", "lidar-decoder"):
        parser.add_argument(f"--{option}", type=lambda value: Path(value).expanduser().resolve())
    parser.add_argument("--workers", type=int, default=4)
    batch_mode = parser.add_mutually_exclusive_group()
    batch_mode.add_argument("--radar-batch-size", type=int, choices=(1, 2, 4, 8, 16, 32, 64))
    batch_mode.add_argument("--tune-radar", action="store_true",
                            help="Benchmark radar throughput and train with the fastest fitting settings")
    parser.add_argument("--radar-from-scratch", action="store_true",
                        help="Train a fresh radar SpConv denoiser with the frozen conditioning assets")
    parser.add_argument("--radar-epochs", type=int, default=100,
                        help="Maximum number of epochs when training radar from scratch")
    parser.add_argument("--radar-architecture", choices=("spconv_unet", SHARED_GRID_SPCONV),
                        default="spconv_unet", help="Denoiser architecture for a fresh radar run")
    parser.add_argument("--radar-steps", type=int,
                        help="Use this many denoising steps in fresh radar training and scoring")
    parser.add_argument("--radar-mse-weight", type=float,
                        help="Override the regression MSE coefficient for a fresh radar run")
    parser.add_argument("--radar-metrics-only", action="store_true",
                        help="Score full reconstruction metrics each epoch and skip validation loss passes")
    parser.add_argument("--radar-bce-weight", type=float,
                        help="Override the occupancy BCE coefficient for a fresh radar run")
    parser.add_argument("--radar-prediction-type", choices=("epsilon", "x0"), default="epsilon",
                        help="Predict noise or the normalized clean latent in a fresh radar run")
    parser.add_argument("--radar-microbatch-size", type=int,
                        help="Limit frames per training forward and backward while keeping the effective batch size")
    args = parser.parse_args()
    if args.radar_from_scratch and (args.tune_radar or args.radar_epochs < 1):
        parser.error("Fresh radar training requires a positive epoch limit and a fixed batch size")
    if args.radar_architecture != "spconv_unet" and not args.radar_from_scratch:
        parser.error("Changing the radar architecture requires --radar-from-scratch")
    if args.radar_steps is not None and (not args.radar_from_scratch or not 2 <= args.radar_steps <= 1000):
        parser.error("--radar-steps requires a fresh radar run and a step count from 2 to 1000")
    if args.radar_metrics_only and not args.radar_from_scratch:
        parser.error("--radar-metrics-only requires --radar-from-scratch")
    for weight, option in ((args.radar_mse_weight, "--radar-mse-weight"),
                           (args.radar_bce_weight, "--radar-bce-weight")):
        if weight is not None and (not args.radar_from_scratch or not math.isfinite(weight) or weight < 0):
            parser.error(f"{option} requires a fresh radar run and a finite nonnegative weight")
    if args.radar_mse_weight == args.radar_bce_weight == 0:
        parser.error("At least one radar loss weight must be positive")
    if args.radar_microbatch_size is not None and (not args.radar_from_scratch or args.radar_microbatch_size < 1):
        parser.error("--radar-microbatch-size requires radar training and a positive frame limit")
    if args.radar_prediction_type != "epsilon" and not args.radar_from_scratch:
        parser.error("--radar-prediction-type x0 requires --radar-from-scratch")
    data = args.data or args.base / "sensor_fusion_outputs/sensor_fusion_outputs"
    source = args.run or data / "stage2_parallel_ground_voxel_radar_6vox_1p6m_radar_plus50"
    if not (source / "parallel_completion.json").is_file():
        parser.error(f"Fusion report not found in {source}")
    if not torch.cuda.is_available():
        parser.error("The professor machine CUDA environment is required")
    import fcntl

    standard_out = source / "alternating_epoch_grad32"
    scratch_name = "radar_scratch_grad32"
    if args.radar_steps is not None:
        scratch_name = f"radar_scratch_steps{args.radar_steps}_grad{min(GRADIENT_STEPS, args.radar_steps)}"
    if args.radar_mse_weight not in (None, 1.0):
        scratch_name += f"_mse{args.radar_mse_weight:g}"
    if args.radar_bce_weight not in (None, 1.0):
        scratch_name += f"_bce{args.radar_bce_weight:g}"
    if args.radar_prediction_type != "epsilon":
        scratch_name += f"_{args.radar_prediction_type}"
    if args.radar_architecture == SHARED_GRID_SPCONV:
        scratch_name += "_shared_grid"
    out = args.out or (source / scratch_name if args.radar_from_scratch else
                       source / "alternating_epoch_grad32_tuned" if args.tune_radar else standard_out)
    out.mkdir(parents=True, exist_ok=True)
    use_shared_lock = args.tune_radar or args.radar_from_scratch
    if use_shared_lock and args.repo is None:
        args.repo = Path(__file__).resolve().parents[1]
    with ExitStack() as locks:
        for directory in dict.fromkeys((standard_out, out) if use_shared_lock else (out,)):
            directory.mkdir(exist_ok=True)
            lock = locks.enter_context((directory / ".training.lock").open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.error(f"Another training process is using {directory}")
        run(args, data, source, out)


if __name__ == "__main__":
    main()
