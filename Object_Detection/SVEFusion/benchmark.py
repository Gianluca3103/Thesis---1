"""Measure SVEFusion training throughput on matched VoD input frames."""

import argparse
import gc
import itertools
from pathlib import Path
import tempfile
import time

import torch
from tqdm import tqdm

from common import MODES, json_file, sha256
from experiment import backward_batch, load_experiment, loader, startup, training_model
from pcdet.models import model_fn_decorator
from pcdet.utils.common_utils import set_random_seed
from train_utils.optimization import build_optimizer, build_scheduler


def trial(args, batch, workers, precision):
    set_random_seed(args.seed)
    amp = precision == "amp"
    compute_precision = "fp16" if amp else precision
    cfg, training = load_experiment(args, args.mode, "val", training=True)
    if args.warmup_frames + args.frames > len(training):
        raise ValueError("Benchmark frames exceed the available training split")
    batches = loader(training, batch, workers, shuffle=True, seed=args.seed)
    settings = cfg.OPTIMIZATION
    model = training_model(cfg, training, compute_precision).train()
    optimizer = build_optimizer(model, settings)
    scheduler, _ = build_scheduler(optimizer, len(batches), settings.NUM_EPOCHS, -1, settings)
    scaler = torch.cuda.amp.GradScaler(enabled=amp, init_scale=settings.get("LOSS_SCALE_FP16", 2**16))
    forward = model_fn_decorator()
    source = iter(batches)
    warmup = args.warmup_frames // batch
    measured = args.frames // batch
    data_wait = 0.0
    skipped = 0
    for step in tqdm(range(warmup + measured), desc=f"batch {batch} · workers {workers} · {precision}",
                     unit="batch"):
        if step == warmup:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
        before_load = time.perf_counter()
        sample = next(source)
        if step >= warmup:
            data_wait += time.perf_counter() - before_load
        scheduler.step(step, 0)
        optimizer.lr = float(optimizer.lr)
        optimizer.mom = float(optimizer.mom)
        loss, _, finite_gradients = backward_batch(
            forward, model, sample, optimizer, scaler, compute_precision, settings.GRAD_NORM_CLIP)
        if not finite_gradients:
            if not amp:
                raise FloatingPointError(f"Nonfinite gradients at sample {sample['frame_id']}")
            if step >= warmup:
                skipped += 1
        scaler.step(optimizer)
        scaler.update()
        float(loss.detach())  # Match the synchronization when training logs the loss.
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return {
        "frames": args.frames, "frames_s": args.frames / elapsed,
        "data_wait_ms_batch": 1000 * data_wait / measured, "data_wait_pct": 100 * data_wait / elapsed,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
        "amp_skipped_batches": skipped,
    }


def benchmark(args):
    report = {"environment": startup(), "dataset_sha256": sha256(args.data / "dataset.json"),
              "mode": args.mode, "seed": args.seed, "warmup_frames": args.warmup_frames, "trials": []}
    root = args.output / "benchmarks"
    root.mkdir(parents=True, exist_ok=True)
    result = Path(tempfile.mkdtemp(prefix="svefusion-throughput-", dir=root)) / "results.json"
    print(f"Benchmark report will be saved to {result}", flush=True)
    for batch, workers, precision in itertools.product(args.batch_sizes, args.workers, args.precision):
        row = dict(batch_size=batch, workers=workers, precision=precision)
        try:
            row.update(trial(args, batch, workers, precision))
        except FloatingPointError as error:
            row["error"] = str(error)
        except RuntimeError as error:
            if "out of memory" not in str(error).lower():
                raise
            row["error"] = "Out of memory"
        report["trials"].append(row)
        json_file(result, report)
        print(f"Batch {batch}, workers {workers}, {precision}", flush=True)
        if "error" in row:
            print(f"  {row['error']}", flush=True)
        else:
            print(f"  {row['frames_s']:.2f} frames/s | {row['peak_reserved_gib']:.2f} GiB reserved | "
                  f"{row['data_wait_ms_batch']:.1f} ms/batch waiting ({row['data_wait_pct']:.1f}%) | "
                  f"{row['amp_skipped_batches']} AMP skips", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    stable = [row for row in report["trials"] if "error" not in row and not row["amp_skipped_batches"]]
    if not stable:
        raise SystemExit(f"No trial completed with finite updates. See {result}")
    best = max(stable, key=lambda row: row["frames_s"])
    report["fastest_stable_trial"] = best
    json_file(result, report)
    print(f"Fastest completed trial with finite updates: batch {best['batch_size']}, "
          f"workers {best['workers']}, {best['precision']} at {best['frames_s']:.2f} frames/s.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, default="clean")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--workers", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--precision", choices=("amp", "bf16", "fp32"), nargs="+", default=["amp", "fp32"])
    parser.add_argument("--warmup-frames", type=int, default=32)
    parser.add_argument("--frames", type=int, default=128)
    parser.add_argument("--seed", type=int, default=666)
    args = parser.parse_args()
    if min(args.workers) < 0 or min(args.batch_sizes) < 1:
        parser.error("Provide positive batch sizes and nonnegative worker counts")
    if any(n <= 0 or any(n % batch for batch in args.batch_sizes)
           for n in (args.warmup_frames, args.frames)):
        parser.error("Warmup and measured frame counts must be positive multiples of all batch sizes")
    benchmark(args)
