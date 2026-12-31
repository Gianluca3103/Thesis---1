"""Frozen released L4DR on completed VoD L4 runs and retained dense EMA epochs."""
import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

from vod_a.release import EVAL, fixed, read, sha, splits, write
from . import dense_detection as dd
from . import dense_snapshot as snapshot


def single_meta(out, n, vod):
    ids = splits(vod)
    run = read(out/"run.json")
    ready = read(out/"prepared/ready.json")
    plan = ready["plan"]
    if (read(out/"ids.json") != ids or run["sweeps"] != n or run["beta"] != [EVAL[4]]
            or run["release"] != sha(out/"release.json") or plan["radar_frames"] != n
            or plan["support"] != [6, 1.6] or plan["train_beta"] != [EVAL[4]]):
        raise ValueError(f"Different L4 single-scan experiment in {out}")
    summary = read(out/"r2/results.json")
    path = out/"repairs/policy.json"
    policy = read(path)
    expected = dict(r2=sha(out/"r2/best_fault_area.ckpt"), ready=sha(out/"prepared/ready.json"),
                    xgb=sha(out/"prepared/xgboost.json"), cutoff=ready["cutoff"],
                    threshold=summary["threshold"], frames=sha(out/"ids.json"))
    if any(policy.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Unmatched single-scan checkpoint or repair policy in {out}")
    parts = [out/"repairs"/f"{i:05d}.npz" for i in range(0, len(ids["val"]), 48)]
    return dict(policy=sha(path), release=sha(out/"release.json"),
                chunks={p.name: sha(p) for p in parts}, epoch=summary["epoch"],
                threshold=summary["threshold"])


def retained(root, n, h, best):
    """Use actual saved states. A history entry by itself cannot restore weights."""
    import torch

    live = dd.run_path(root, n, h)
    digest = sha(live/"experiment.json")
    found = {}
    paths = []
    for group in ("snapshots", "previews", "l4dr_all/exports"):
        for parent in sorted((root/group).glob("epoch*")):
            folder = dd.run_path(parent, n, h)
            for name in ("r2/best_fault_area.ckpt", "captured.ckpt"):
                if (folder/name).is_file():
                    paths.append(folder/name)
                    break
    paths.extend(sorted((live/"r2").glob("*.ckpt")))
    for path in paths:
        if path == live/"r2/best_fault_area.ckpt":
            continue
        data = torch.load(path, map_location="cpu", weights_only=True)
        if path.name == "last.ckpt":
            epoch = data["history"][-1]["epoch"]
            valid = bool(data.get("ema_model"))
        else:
            epoch = data.get("epoch")
            valid = data.get("weights") == "ema" and bool(data.get("model"))
        if not valid or data.get("identity", {}).get("training", {}).get("future_supervision") != digest:
            raise ValueError(f"Unrecognized dense EMA or changed run in {path}")
        if not isinstance(epoch, int) or epoch < 1:
            raise ValueError(f"Invalid epoch in {path}")
        if epoch != best:
            found.setdefault(epoch, path)
        del data
    return sorted(found.items())


def output(dest, n, h, epoch):
    return dd.run_path(dest/"exports"/f"epoch{epoch}", n, h)


def plan(root, single, extras):
    jobs, failures = [], []
    dest = root/"l4dr_all"
    runs = list(dd.RUNS) + [(5, 0), (20, 0)]
    for n, h in runs:
        out = dd.run_path(root, n, h) if h else single/f"radar{n}"
        try:
            epoch = read(out/"r2/results.json")["epoch"]
            jobs.append(dict(n=n, h=h, epoch=epoch, role="selected", out=str(out)))
        except Exception as exc:
            failures.append(f"radar{n} +{h} selected: {exc}")
    if extras:
        for n, h in dd.RUNS:
            try:
                best = next((j["epoch"] for j in jobs if (j["n"], j["h"]) == (n, h)), None)
                for epoch, path in retained(root, n, h, best):
                    out = output(dest, n, h, epoch)
                    if path.name == "best_fault_area.ckpt" and (path.parents[1]/"official.json").exists():
                        out = path.parents[1]
                    jobs.append(dict(n=n, h=h, epoch=epoch, role="exploratory",
                                     out=str(out), checkpoint=str(path)))
            except Exception as exc:
                failures.append(f"radar{n} +{h} inventory: {exc}")
    return jobs, failures


def prepare(root, job):
    n, h, epoch = job["n"], job["h"], job["epoch"]
    live = dd.run_path(root, n, h)
    out = Path(job["out"])
    path = Path(job["checkpoint"])
    if out == output(root/"l4dr_all", n, h, epoch):
        if not (out/"r2/best_fault_area.ckpt").exists() and path.name != "last.ckpt":
            out.mkdir(parents=True, exist_ok=True)
            captured = out/"captured.ckpt"
            if path != captured:
                tmp = captured.with_suffix(".tmp")
                shutil.copyfile(path, tmp)
                tmp.replace(captured)
    snapshot.pin(live, out, epoch)
    if not (out/"official.json").is_file():
        snapshot.reconstruct(root, out, n, h, epoch)


def folder_for(dest, job):
    return dd.run_path(dest/"scores"/f"epoch{job['epoch']}", job["n"], job["h"])


def score_one(dest, job):
    n, h, out = job["n"], job["h"], Path(job["out"])
    vod = Path(os.environ["VOD"])
    meta = dd.validated(out, n, h, vod) if h else single_meta(out, n, vod)
    if meta["epoch"] != job["epoch"]:
        raise ValueError("Selected R2 epoch changed after inventory")
    folder = folder_for(dest, job)
    fixed(folder/"source.json", meta)
    dd.score("L4DR", Path(os.environ["OLD"]), dest/"detectors", [out],
             reuse=Path(os.environ["MILD_RUN"]), levels=(0, 4), raw_only_levels=(0,),
             score_dirs={out: folder}, include_dense_fixed=bool(h))


def comparisons(dest, job):
    folder = folder_for(dest, job)
    rows = []
    for use_fixed in ((False, True) if job["h"] else (False,)):
        row = dd.comparison(folder, job["n"], job["h"], "L4DR", use_fixed=use_fixed)
        if row["epoch"] != job["epoch"]:
            raise ValueError("Wrong detector result epoch")
        policy = ("fixed" if use_fixed else "calibrated") if job["h"] else "single_calibrated"
        rows.append(dict(role=job["role"], policy=policy, **row))
    return rows


def report(dest, rows):
    if not rows:
        raise ValueError("No complete L4DR comparisons")
    rows = sorted(rows, key=lambda r: (r["role"] != "selected", -r["reconstructed_mAP"]))
    target = dest/"comparison.csv"
    tmp = target.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(target)
    print("\nL4DR | 1,296 official VoD validation frames | KITTI 3D mAP_R40 Moderate (%)")
    print("Role          Radar Future Epoch Policy             Cut    Clean    Fog  Repaired  Gain (pp)")
    for r in rows:
        print(f"{r['role']:13} {r['radar_sweeps']:4d}   +{r['training_future']:<4d} {r['epoch']:4d}"
              f"  {r['policy']:18} {r['threshold']:.3f}  {r['clean_mAP']:6.2f}"
              f" {r['faulty_mAP']:6.2f}  {r['reconstructed_mAP']:7.2f}   {r['gain_mAP_pp']:+8.2f}")
    print("Per-class results", target, flush=True)


def main():
    root = Path(os.environ["DENSE"])
    dest = root/"l4dr_all"
    if len(sys.argv) > 1:
        job = read(dest/"inventory.json")["jobs"][int(sys.argv[2])]
        if sys.argv[1] == "prepare":
            prepare(root, job)
        elif sys.argv[1] == "score":
            score_one(dest, job)
        else:
            raise ValueError(sys.argv[1])
        return
    print("Inventorying selected runs and retained EMA files", flush=True)
    jobs, failures = plan(root, Path(os.environ["L4_SOURCE"]), os.getenv("EXTRA_EPOCHS", "1") != "0")
    write(dest/"inventory.json", dict(jobs=jobs, failures=failures))
    print(len(jobs), "distinct checkpoints,", sum(1 + bool(j["h"]) for j in jobs), "repair comparisons")
    for problem in failures:
        print("Inventory issue", problem)
    rows = []
    for i, job in enumerate(jobs):
        label = f"{job['role']} radar{job['n']} +{job['h']} epoch {job['epoch']}"
        print(f"\n[{i+1}/{len(jobs)}] {label} | {job['out']}", flush=True)
        args = ["-u", "-m", "vod_wide.l4dr_all"]
        try:
            if job["role"] == "exploratory":
                subprocess.run([sys.executable, *args, "prepare", str(i)], check=True)
            env = dict(os.environ, PYTHONPATH=os.environ["DET_PATH"])
            env["PATH"] = env["L4DR_ORIGINAL_PATH"]
            if env["L4DR_ORIGINAL_LD"]:
                env["LD_LIBRARY_PATH"] = env["L4DR_ORIGINAL_LD"]
            else:
                env.pop("LD_LIBRARY_PATH", None)
            subprocess.run([env["DET_PY"], *args, "score", str(i)], check=True,
                           cwd=env["DET_TOOLS"], env=env)
            rows.extend(comparisons(dest, job))
            report(dest, rows)
        except Exception as exc:
            traceback.print_exc()
            failures.append(f"{label}: {exc}")
        write(dest/"status.json", dict(comparisons=len(rows), processed=i+1,
                                      total=len(jobs), failures=failures))
    if failures or not rows:
        for problem in failures:
            print("Incomplete", problem)
        raise SystemExit("Incomplete. Correct the errors and rerun. Matching scores are reused.")
    print("Finished", len(jobs), "checkpoints.", len(rows), "comparisons. See", dest/"comparison.csv")


if __name__ == "__main__":
    main()
