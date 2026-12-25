"""Time real optimizer steps in a disposable process for each configuration."""

import math
import time
from itertools import islice

import torch

from .shards import write_json


def measure(args, loader, model, optimizer, run):
    batch = args.batch_size
    # 96 is divisible by every batch size in the cosine hardware sweep.
    warmup = math.ceil((96 if getattr(args, "benchmark_resume", False) else 64) / batch)
    timed = args.benchmark_frames // batch
    if len(loader.dataset) < (warmup + timed) * batch:
        raise ValueError("Too few training examples for the benchmark")
    loader.dataset.set_epoch(1)
    torch.manual_seed(args.seed + 1)
    initial = max((int(state["step"]) for state in optimizer.state.values()), default=0)
    free, _ = torch.cuda.mem_get_info()
    available = free + torch.cuda.memory_reserved()
    batches = iter(loader)
    run(islice(batches, warmup), optimizer, "Warmup")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = run(islice(batches, timed), optimizer, "Timed training")
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    if result["frames"] != args.benchmark_frames:
        raise RuntimeError("Incomplete benchmark")
    peak = torch.cuda.max_memory_reserved()

    # Sparse scenes vary in cost. Exercise the largest training views together
    # outside the timing interval before approving a batch for unattended use.
    costs = loader.dataset.costs
    largest = sorted(range(len(costs)), key=costs.__getitem__, reverse=True)[:batch]
    dense = loader.collate_fn([loader.dataset[i] for i in largest])
    torch.cuda.empty_cache()
    dense_ok = True
    try:
        run([dense], optimizer, "Dense batch")
        torch.cuda.synchronize()
    except RuntimeError as error:
        # A synthetic worst case can exceed even the reference K configuration.
        # Preserve its timed control measurement, but never qualify a failed candidate.
        message = str(error).lower()
        if not (getattr(args, "ablation_k", False) and
                (isinstance(error, torch.cuda.OutOfMemoryError) or
                 ("cuda" in message and "out of memory" in message))):
            raise
        dense_ok = False
        optimizer.zero_grad(set_to_none=True)
        print("Dense batch exceeded available CUDA memory")
    steps = max((int(state["step"]) for state in optimizer.state.values()), default=0) - initial
    if steps != warmup + timed + int(dense_ok) or not all(torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError("Incomplete or nonfinite optimizer updates")
    write_json(args.benchmark_report, {
        "gpu": torch.cuda.get_device_name(), "measured_frames": result["frames"],
        "seconds": seconds, "frames_per_second": result["frames"] / seconds,
        "available_bytes": available, "timed_peak_bytes": peak,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "optimizer_steps": steps,
        "dense_ok": dense_ok,
    })
