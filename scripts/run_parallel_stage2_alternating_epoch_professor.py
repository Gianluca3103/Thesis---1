"""Extend the scored fusion checkpoints by one radar epoch and one ground epoch."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
from tqdm import tqdm


COMMIT = "c383bce3f940afd6f735890015c3b6aabf9fd3be"
GRADIENT_STEPS = 32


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
            tqdm.write(f"{module} already completed epoch {target}: {last}")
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

    tqdm.write(f"{module}: training epoch {target}")
    with (output / "train.log").open("a", encoding="utf-8") as log:
        command = [sys.executable, "-u", "-m", module, *options,
                   "--output-root", str(output), "--epochs", str(target)]
        with subprocess.Popen(command, cwd=repo, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
            for line in process.stdout:
                tqdm.write(line, end="")
                log.write(line)
                log.flush()
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, command)
    saved = torch.load(last, map_location="cpu", weights_only=True)
    if saved["epoch"] != target or saved["identity"] != identity:
        raise RuntimeError(f"Expected a checkpoint for epoch {target} in {output}")


def run(args: argparse.Namespace, data: Path, source: Path, out: Path) -> None:
    report = json.loads((source / "parallel_completion.json").read_text())
    radar_path = matching_checkpoint([source / "radar_stage2/voxel_voxel/best_iou.ckpt"],
                                     report["radar_sha256"], "radar Stage II")
    ground_path = matching_checkpoint(
        [args.ground_checkpoint] if args.ground_checkpoint else [
            source / "ground_model/best_iou.ckpt",
            data / "stage2_parallel_ground_radar/ground_model/best_iou.ckpt",
        ], report["ground_sha256"], "LiDAR ground")
    radar = torch.load(radar_path, map_location="cpu", weights_only=True)
    ground = torch.load(ground_path, map_location="cpu", weights_only=True)
    radar_id = radar["identity"]
    training = radar_id["training"]
    if (radar_id["architecture"] != "spconv_unet" or radar_id["radar_encoder"] != "voxel"
            or radar_id["faulty_lidar_encoder"] != "voxel" or radar_id["configuration_id"] is not None
            or radar_id["min_distinct_radar_voxels"] != 6 or training["rollout_steps"] != 64
            or training["gradient_steps"] != 4 or training["bce_weight"] <= 0):
        raise ValueError("Expected the scored 6-voxel SpConv model with 4 of 64 gradient steps")
    ground_config = ground["identity"]["configuration"]
    if any(ground_config[key] is not None for key in ("train_limit", "val_limit")):
        raise ValueError("Expected a full-split ground checkpoint")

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
                          "fault_region_root": cache / "fault_regions", "workers": args.workers})
    training = dict(training, gradient_steps=GRADIENT_STEPS,
                    batch_size=args.radar_batch_size or training["batch_size"])
    radar_id = dict(radar_id, training=training)
    radar_args = shared + cli_options({
        "vod_root": args.vod, "support_cache_root": cache / "radar_support6vox_1p6m",
        "radar_cache_root": cache / "radar_filtered_cache6vox_1p6m",
        "radar_feature_root": cache / "radar_features", "min_distinct_radar_voxels": 6,
        "radar_checkpoint": encoder, "lidar_checkpoint": decoder, "faulty_lidar_checkpoint": faulty,
        "architecture": "spconv_unet", "radar_encoder": "voxel", "faulty_lidar_encoder": "voxel",
        "early_stop_patience": radar.get("early_stop", {}).get("patience", 0), **training,
    })

    plan = {"radar_sha256": report["radar_sha256"], "ground_sha256": report["ground_sha256"],
            "radar_epoch": radar["epoch"] + 1, "ground_epoch": ground["epoch"] + 1,
            "radar_batch_size": training["batch_size"], "radar_gradient_steps": GRADIENT_STEPS}
    plan_path = out / "run_plan.json"
    if plan_path.is_file():
        if json.loads(plan_path.read_text()) != plan:
            raise ValueError(f"Different experiment recorded in {plan_path}; use a fresh --out")
    else:
        temporary_plan = out / "run_plan.tmp"
        temporary_plan.write_text(json.dumps(plan, indent=2) + "\n")
        temporary_plan.replace(plan_path)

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
               CROSSMODAL_GPU_NEIGHBORS="0", TQDM_DISABLE="1")

    radar_out, ground_out = out / "radar", out / "ground"
    with tqdm(total=2, desc="Stage II", unit="epoch", mininterval=0, disable=False) as progress:
        train_one_epoch("scripts.train_stage2_minkowski_completion", radar_out, radar, radar_id,
                        "best_val_iou", radar.get("early_stop", {}).get("patience", 0),
                        radar_args + ["--resume", str(radar_out / "last.ckpt"),
                                      "--activation-checkpoint", "--skip-final-evaluation"], repo, env)
        progress.update()
        train_one_epoch("scripts.train_ground_lidar_completion", ground_out, ground, ground["identity"],
                        "best_iou", ground_config["early_stop_patience"],
                        shared + cli_options(ground_config) + ["--resume"], repo, env)
        progress.update()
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
    parser.add_argument("--radar-batch-size", type=int, choices=(1, 2, 4))
    args = parser.parse_args()
    data = args.data or args.base / "sensor_fusion_outputs/sensor_fusion_outputs"
    source = args.run or data / "stage2_parallel_ground_voxel_radar_6vox_1p6m_radar_plus50"
    if not (source / "parallel_completion.json").is_file():
        parser.error(f"Fusion report not found in {source}")
    if not torch.cuda.is_available():
        parser.error("The professor machine CUDA environment is required")
    import fcntl

    out = args.out or source / "alternating_epoch_grad32"
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".training.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Another training process is using {out}")
        run(args, data, source, out)


if __name__ == "__main__":
    main()
