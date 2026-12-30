"""Score completed single-frame VoD L4 repairs without entering the R2 environment."""
import csv
import os
from pathlib import Path
import subprocess
import sys
import time

from vod_a.release import CLASSES, EVAL, fixed, read, sha, splits
from vod_a.scores import NAMES
from .score import score

RUNS = tuple((n, h) for n in (5, 20) for h in (5, 10))
ARMS = (("clean", 0, "raw"), ("faulty", 4, "raw"), ("reconstructed", 4, "repaired"))
RETRY_IDLE = 75


def run_path(root, n, h):
    return root / f"radar{n}" / f"future{h}"


def validated(out, n, h, vod):
    ids = splits(vod)
    if read(out/"ids.json") != ids:
        raise ValueError(f"Different official VoD split in {out}")
    plan = read(out/"experiment.json")
    if (plan["radar_frames"], plan["horizon"], plan["validation"], plan["support"]) != (
            n, h, "single", [6, 1.6]):
        raise ValueError(f"Unexpected R2 experiment in {out}")
    summary = read(out/"r2/results.json")
    policy = dict(r2=sha(out/"r2/best_fault_area.ckpt"), experiment=sha(out/"experiment.json"),
                  frames=sha(out/"ids.json"), level=4, threshold=summary["threshold"],
                  epoch=summary["epoch"])
    if read(out/"repairs/policy.json") != policy:
        raise ValueError(f"Changed R2 checkpoint, repair policy or split in {out}")
    row, = [r for r in read(out/"official.json")
            if r["policy"] == "calibrated" and r["region"] == "scene"]
    if (row["views"], row["radar_sweeps"], row["training_future"], row["selected_epoch"],
            row["threshold"]) != (len(ids["val"]), n, h, policy["epoch"], policy["threshold"]):
        raise ValueError(f"Unmatched official evaluation in {out}")
    chunks = [out/"repairs"/f"{i:05d}.npz" for i in range(0, len(ids["val"]), 48)]
    return dict(policy=sha(out/"repairs/policy.json"), release=sha(out/"release.json"),
                chunks={p.name: sha(p) for p in chunks}, epoch=policy["epoch"],
                threshold=policy["threshold"])


def comparison(folder, n, h, detector, *, use_fixed=False):
    source = read(folder/"source.json")
    records = {}
    for label, level, arm in ARMS:
        if use_fixed and label == "reconstructed":
            arm = "repaired_fixed"
        rec = read(folder/f"{detector}-{level}-{arm}.json")
        if (rec["detector"], rec["frames"], rec["beta"], rec["arm"], rec["repairs"]) != (
                detector, 1296, EVAL[level], arm, source["policy"] if arm != "raw" else None):
            raise ValueError(f"Unpaired {label} result for {detector}")
        records[label] = rec
    for field in ("checkpoint", "config", "code", "scoring", "ids"):
        if len({r[field] for r in records.values()}) != 1:
            raise ValueError(f"Cannot compare different {field} for {detector}")
    row = dict(radar_sweeps=n, training_future=h, epoch=source["epoch"],
               threshold=0.5 if use_fixed else source["threshold"], detector=detector, frames=1296,
               detector_radar_sweeps=0 if detector == "PP_lidar" else 5,
               detector_weights="released" if detector == "L4DR" else "clean")
    for metric in ("mAP", *CLASSES):
        for label, rec in records.items():
            row[label+"_"+metric] = rec["AP_3d"]["R40_moderate"][metric]
        row["gain_"+metric+"_pp"] = row["reconstructed_"+metric] - row["faulty_"+metric]
    return row


def report(dest, completed):
    rows = [comparison(run_path(dest, n, h), n, h, name)
            for n, h in RUNS for name in NAMES if (n, h, name) in completed]
    if not rows:
        return
    path = dest/"comparison.csv"
    with path.with_suffix(".tmp").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".tmp").replace(path)
    print("\nVoD validation | KITTI 3D mAP_R40 Moderate (%) | gain over L4 fog")
    print("Radar Future  Detector      Clean   Faulty   Reconstructed   Gain (pp)")
    for r in rows:
        print(f"{r['radar_sweeps']:5d}   +{r['training_future']:<4d} {r['detector']:12s}"
              f" {r['clean_mAP']:6.2f}   {r['faulty_mAP']:6.2f}"
              f"           {r['reconstructed_mAP']:6.2f}   {r['gain_mAP_pp']:+8.2f}")
    print("Full per-class results", path, flush=True)


def worker(root, n, h, name, overlap, *, include_fixed=False):
    if (n, h) not in RUNS or name not in NAMES:
        raise ValueError("Invalid detection job")
    out = run_path(root, n, h)
    dest = root/"detection"
    folder = run_path(dest, n, h)
    fixed(folder/"source.json", validated(out, n, h, Path(os.environ["VOD"])))
    import torch
    if overlap:
        # Only the detector process is capped. CUDA libraries can allocate outside PyTorch.
        torch.cuda.set_per_process_memory_fraction(0.22, 0)
    # A non-null reuse directory makes the clean checkpoint loader inference-only.
    # Dense exports contain calibrated L4 additions in *_4 and no clear-scan additions.
    score(name, Path(os.environ["OLD"]), dest/"detectors", [out],
          reuse=Path(os.environ["MILD_RUN"]), levels=(0, 4), raw_only_levels=(0,),
          score_dirs={out: folder}, include_dense_fixed=include_fixed)
    comparison(folder, n, h, name)
    if include_fixed:
        comparison(folder, n, h, name, use_fixed=True)


def training(root):
    import fcntl
    with (root/"run.lock").open("rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def free_mib():
    return int(subprocess.check_output([
        "nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"],
        "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True, timeout=20).strip())


def watch(root, serial=False):
    pending = [(n, h, name) for n, h in RUNS for name in NAMES]
    completed, deferred, failed = set(), set(), []
    wait = None
    while pending:
        busy = training(root)
        ready = [job for job in pending if not (busy and (serial or job in deferred))
                 and (run_path(root, *job[:2])/"official.json").is_file()]
        if not ready and not busy:
            break
        if not ready:
            reason = "Waiting for R2 training to end" if serial else "Waiting for completed R2 exports"
        else:
            minimum = 12288 if busy else 8192
            reason = f"Waiting for {minimum} MiB of free GPU memory"
            if free_mib() >= minimum:
                job = ready[0]
                n, h, name = job
                print(f"\nScoring radar{n} +{h} | {name} | concurrent training={busy}", flush=True)
                rc = subprocess.call([sys.executable, "-u", "-m", "vod_wide.dense_detection",
                                      "worker", str(n), str(h), name, str(int(busy))])
                if rc == RETRY_IDLE and busy:
                    print("Detector ran out of memory. Retrying once after R2 finishes.")
                    deferred.add(job)
                else:
                    pending.remove(job)
                    if rc:
                        print("Failed", job, "exit", rc, flush=True)
                        failed.append(job)
                    else:
                        completed.add(job)
                        report(root/"detection", completed)
                wait = None
                continue
        if reason != wait:
            print(reason, "| polling every 30 seconds", flush=True)
            wait = reason
        time.sleep(30)
    if pending:
        print("No active dense launcher. Missing completed exports for",
              sorted({job[:2] for job in pending}))
    if failed:
        print("Failed evaluations", failed)
    if failed or pending:
        raise SystemExit("Incomplete. Rerun after fixing the reported issue. Saved scores are reused.")
    print("All 12 comparisons complete.")


if __name__ == "__main__":
    root = Path(os.environ["DENSE"])
    if sys.argv[1:] in (["watch"], ["serial"]):
        watch(root, sys.argv[1] == "serial")
    elif len(sys.argv) == 6 and sys.argv[1] == "worker":
        try:
            worker(root, int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], bool(int(sys.argv[5])))
        except RuntimeError as err:
            if "out of memory" not in str(err).lower():
                raise
            print(err, file=sys.stderr)
            raise SystemExit(RETRY_IDLE)
    else:
        raise SystemExit("Expected watch or serial")
