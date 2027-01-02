"""Benchmark the unified VoD train path on the real fit split. One CUDA context per trial."""
from collections import Counter
import csv
from itertools import islice
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from vod_a.release import SEED, read, sha, write, fixed

WARMUP = 8
TIMED = 64  # Longer than the largest loader's entire prefetch queue.
# Active sites per forward, DDIM passes recomputed in backward. Always 4 views/update.
MEMORY = ((90000,4), (60000,4), (150000,4), (240000,4),
          (90000,2), (150000,2), (90000,0), (60000,0))
if os.getenv("VOD_LOSS_TRIAL"):
    # Include the 5090 winner but stress-test it against the actual Ubuntu VRAM.
    MEMORY += ((150000,0), (240000,0), (320000,0), (480000,0),
               (240000,2), (320000,2), (480000,2), (480000,4))


def config(workers, sites, recompute):
    return dict(workers=workers, sites=sites, recompute=recompute)


def fastest(rows):
    eligible = [r for r in rows if r.get("ok") and math.isfinite(r["fps"]) and r["fps"] > 0]
    if not eligible:
        raise RuntimeError("No complete R2 benchmark with 7% memory headroom. See benchmark/*.log.")
    return max(eligible, key=lambda r:r["fps"])


def workload():
    import torch
    from vod_wide import unified as u
    torch.set_num_threads(1)
    vod, root, out = (Path(os.environ[k]) for k in ("VOD", "ROOT", "OUT"))
    source = root/"experiment_A_l4dr_L4_only_v1/radar5"
    return u, (vod, source, out, *u.setup(vod, source, out))


def stress_indices(dataset):
    from heapq import nlargest
    from tqdm import tqdm
    # Only training data is touched. Test a deliberately dense batch separately.
    sizes = ((len(dataset[i]["fine_zyx"]), i) for i in
             tqdm(range(len(dataset)), desc="Finding dense fit examples"))
    return [i for _,i in nlargest(4, sizes)]


def trial(spec, report, stress):
    import torch
    from vod_a.train import core, batches
    u, args = workload()

    def measure(loader, opt, decoder, net, optimizer, alpha, device, conditioner):
        def run(rows, count, label):
            stream = batches(rows, opt, spec["sites"])
            def collect():
                for group in stream:
                    micro[opt.train_microbatch_size] += 1
                    yield group
            try:
                result = core._epoch(collect(), decoder, net, optimizer, alpha, device, opt, 1,
                    label=label, conditioner=conditioner, batch_total=count, timing_limit=0)
            finally:
                stream.close()
            torch.cuda.synchronize()
            if result["frames"] != count*4 or not math.isfinite(result["total_loss"]):
                raise RuntimeError("Incomplete or nonfinite "+label)
            return result
        torch.manual_seed(SEED+1)
        loader.sampler.generator.manual_seed(SEED+1)
        micro = Counter()
        free, _ = torch.cuda.mem_get_info()
        budget = free + torch.cuda.memory_reserved()
        iterator = iter(loader)
        run(islice(iterator, WARMUP), WARMUP, "warmup")
        micro.clear()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        stats = run(islice(iterator, TIMED), TIMED, "timed fit")
        elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_reserved()
        timed_micro = dict(micro)
        dense = loader.collate_fn([loader.dataset[i] for i in stress])
        run([dense], 1, "dense fit")
        worst = torch.cuda.max_memory_reserved()
        updates = max(int(s["step"]) for s in optimizer.state.values())
        if updates != WARMUP+TIMED+1 or not all(torch.isfinite(p).all() for p in net.parameters()):
            raise RuntimeError("Incomplete or nonfinite updates")
        reason = "fallback" if not net.k_reuse else "memory" if worst > .93*budget else ""
        write(report, dict(**spec, ok=not reason, reason=reason, fps=TIMED*4/elapsed,
              seconds=elapsed, train_frames=len(loader.dataset), updates=updates,
              loss=stats["total_loss"], microbatches=timed_micro,
              peak_gib=peak/2**30, stress_gib=worst/2**30, available_gib=budget/2**30))

    u.fit(*args, **spec, speed_probe=measure)


def sweep():
    import torch
    from aura_fog.localization import Fusion
    u, args = workload()
    vod, source, out, ready, split, digest = args
    if Fusion.load(source/"prepared")[1].booster is None:
        raise RuntimeError("Missing fitted fault localizer")
    if not (out/"inner_coverage.json").exists():
        u.preflight(source, out, split, ready)
    folder = out/"benchmark"
    folder.mkdir(exist_ok=True)
    choice = folder/"winner.json"
    if choice.exists():
        print("Reusing benchmark", read(choice))
        return
    if (out/"r2/last.ckpt").exists():
        raise RuntimeError("Restore the benchmark winner for this run before resuming.")
    cap = min(32,len(os.sched_getaffinity(0)))
    if os.getenv("VOD_LOSS_TRIAL") and not os.getenv("VOD_POD_R1"):
        cap = min(cap, 24)
    fixed(folder/"hardware.json",dict(gpu=torch.cuda.get_device_name(0),
          vram=torch.cuda.get_device_properties(0).total_memory, workers=cap, torch=str(torch.__version__),
          experiment=digest, benchmark=sha(__file__), warmup=WARMUP, timed=TIMED))
    stress = folder/"stress.json"
    if not stress.exists():
        labels = None
        if os.getenv("VOD_LOSS_TRIAL") == "wbce_offset":
            from vod_wide.loss_trials import OffsetLabels
            labels = OffsetLabels(vod, out/"centroid_labels")
        write(stress,stress_indices(u.train.FogRows(source/"prepared", "train",
                                                   include_ground=True, offset_labels=labels)))
    print(f"Benchmark | 4 views/update | {WARMUP} warmup + {TIMED} timed + dense stress | worker limit",cap)
    results = []

    def test(spec):
        key = "w{workers}-sites{sites}-recompute{recompute}".format(**spec)
        report, log = folder/(key+".json"), folder/(key+".log")
        print("Testing", key, flush=True)
        if not report.exists():
            with log.open("w") as stream:
                status = subprocess.run([sys.executable,"-u","-m","vod_pod.benchmark","trial",
                    json.dumps(spec),str(report),str(stress)],stdout=stream,stderr=subprocess.STDOUT)
            if status.returncode or not report.exists():
                tail = log.read_text(errors="replace")[-1400:]
                print("Failed", key, tail, flush=True)
                if status.returncode and report.exists():
                    raise RuntimeError(f"Trial exited after recording a result. Check {log}")
                if not results and not any(x in tail.lower() for x in
                        ("out of memory", "cudaerrormemoryallocation", "bus error", "shared memory")):
                    raise RuntimeError("First R2 training probe failed. Check "+str(log))
                return
        row = read(report)
        results.append(row)
        print(f"{key} | {row['fps']:.2f} views/s | peak {row['peak_gib']:.1f} GiB | "
              f"stress {row['stress_gib']:.1f} GiB | {row['reason'] or 'qualified'}",flush=True)

    for sites, recompute in MEMORY:
        test(config(min(4,cap), sites, recompute))
    initial = fastest(results)
    for n in sorted({min(cap, n) for n in (1,2,4,8,16,24,32)}):
        if n != initial["workers"]:
            test(config(n,initial["sites"],initial["recompute"]))
    best = fastest(results)
    with (folder/"throughput.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=sorted(best))
        writer.writeheader()
        writer.writerows(results)
    selected = {k:best[k] for k in ("workers","sites","recompute")}
    selected["val_workers"] = min(2,cap-selected["workers"])
    write(choice, selected)
    print(f"Fastest qualified {selected} | {best['fps']:.2f} views/s | "
          f"estimated {best['train_frames']/best['fps']:.0f}s/epoch excluding validation")


if __name__=="__main__":
    if sys.argv[1]=="trial":
        trial(json.loads(sys.argv[2]), Path(sys.argv[3]), read(Path(sys.argv[4])))
    elif sys.argv[1]=="benchmark":
        sweep()
    elif sys.argv[1]=="train":
        module, job = workload()
        selected = read(job[2]/"benchmark/winner.json")
        print("Training WBCE R1 with" if os.getenv("VOD_POD_R1") else "Training unified R2 with",selected)
        module.fit(*job,**selected)
    else:
        raise ValueError("Expected benchmark or train")
