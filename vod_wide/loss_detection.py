"""Evaluate the three existing ground-inclusive exports with frozen VoD detectors."""
import csv
import os
from pathlib import Path
import subprocess
import sys

from vod_a.release import fixed, read, sha, splits
from . import dense_detection as dd
from . import rel_detection as rel

TRIALS = {"wbce": ("A", [3.5, 0.]), "bce": ("B", [1., 0.]), "wbce_offset": ("C", [3.5, .2])}
DETECTORS = ("L4DR", "SVEFusion", "PP_lidar")


def validate(out, ids):
    plan = read(out/"experiment.json")
    expected = dict(loss_variant=out.name, loss_weights=TRIALS[out.name][1],
                    support=[6, 1.6], radar_frames=5, supervision="full_clean_single_scan")
    if any(plan.get(k) != v for k, v in expected.items()) or read(out/"ids.json") != ids:
        raise ValueError(f"Unexpected loss trial or VoD split in {out}")
    summary = read(out/"r2/results.json")
    policy = dict(r2=sha(out/"r2/best_fault_area.ckpt"), experiment=sha(out/"experiment.json"),
                  frames=sha(out/"ids.json"), level=4, epoch=summary["epoch"],
                  threshold=summary["threshold"])
    path = out/"repairs/policy.json"
    if read(path) != policy or not 0 <= policy["threshold"] <= 1:
        raise ValueError(f"Stale reconstruction export in {out}")
    parts = [path.parent/f"{i:05d}.npz" for i in range(0, len(ids["val"]), 48)]
    return dict(policy=sha(path), release=sha(out/"release.json"), epoch=policy["epoch"],
                threshold=policy["threshold"], chunks={p.name: sha(p) for p in parts})


def worker(suite, name, policy):
    if name not in DETECTORS + rel.NAMES:
        raise ValueError(name)
    ids = splits(Path(os.environ["VOD"]))
    dest = suite/"detection"
    runs = [suite/k for k in TRIALS]
    folders = {out: dest/out.name for out in runs}
    for out, folder in folders.items():
        meta = validate(out, ids)
        fixed(folder/"source.json", meta)
        cutoff = .5 if policy == "fixed" else meta["threshold"]
        print(f"{out.name} | EMA {meta['epoch']} | {policy} {cutoff:.3f}")
    loader = None
    if name in rel.NAMES:
        path = rel.checkpoints(Path(os.environ["ROOT"]))[name]
        loader = rel.frozen_loader(name, path, runs[0], dest/"shared")
    elif name != "L4DR":
        from .clean_detectors import frozen_loader
        work = Path(os.environ["ROOT"])/"clean_detectors_v1"
        loader = frozen_loader(name, work, Path(os.environ["DETECTOR"]), ids, runs[0],
                               dest/"shared"/(name+".yaml"))
    # The first export supplies the original release manifest. No training or downloading.
    dd.score(name, runs[0], dest/"shared", runs, levels=(0, 4), raw_only_levels=(0,),
             score_dirs=folders, fixed_only=policy == "fixed", frozen=loader,
             config_name="L4DR" if name in rel.NAMES else None)


def report(dest, completed, policy):
    rows = []
    print("\nOfficial VoD L4 | KITTI 3D AP_R40 Moderate (%) | gain over fog in pp")
    print("Detector     Run Epoch Policy       Cut   Clean    Fog Repaired    Gain     Car     Ped     Cyc")
    for detector in completed:
        for arm, (letter, _) in TRIALS.items():
            r = dd.comparison(dest/arm, 5, 0, detector, use_fixed=policy == "fixed")
            if detector in rel.NAMES:
                r["detector_weights"] = "independent_" + detector[4:]
            rows.append(dict(run=letter, loss=arm, policy=policy, **r))
            print(f"{detector:12} {letter:>3} {r['epoch']:5} {policy:10} {r['threshold']:5.3f}"
                  f" {r['clean_mAP']:7.2f} {r['faulty_mAP']:6.2f} {r['reconstructed_mAP']:8.2f}"
                  f" {r['gain_mAP_pp']:+7.2f} {r['reconstructed_Car']:7.2f}"
                  f" {r['reconstructed_Pedestrian']:7.2f} {r['reconstructed_Cyclist']:7.2f}")
    path = dest/"comparison_single.csv"
    with path.with_suffix(".tmp").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".tmp").replace(path)
    print("Per-class metrics and gains", path)


def scored(dest, name, policy):
    repair = "4-repaired_fixed" if policy == "fixed" else "4-repaired"
    return all((dest/arm/f"{name}-{suffix}.json").is_file() for arm in TRIALS
               for suffix in ("0-raw", "4-raw", repair))


def choose(dest):
    """Use one policy across all trials. Prior official scores are exploratory."""
    deltas = []
    for name in DETECTORS + rel.NAMES:
        if not all(scored(dest, name, p) for p in ("fixed", "calibrated")):
            continue
        for arm in TRIALS:
            a, b = [dd.comparison(dest/arm, 5, 0, name, use_fixed=f)["reconstructed_mAP"]
                    for f in (True, False)]
            deltas.append(b-a)
    if deltas:
        n = len(deltas)
        plus = sum(v > 0 for v in deltas)
        minus = sum(v < 0 for v in deltas)
        avg = sum(deltas)/n
        print(f"Prior official validation scores | calibrated wins {plus}/{n}, fixed wins {minus}/{n}"
              f" | mean calibrated minus fixed {avg:+.3f} pp. Exploratory selection.")
        if n >= 2*len(TRIALS):
            if minus > n/2 and avg < 0:
                return "fixed"
            if plus > n/2 and avg > 0:
                return "calibrated"
    print("No clear multi-detector winner. Using inner-validation calibrated occupancy.")
    return "calibrated"


def main():
    suite = Path(os.environ["SUITE"])
    dest = suite/"detection"
    args = sys.argv[1:]
    if len(args) == 2 and args[0] in DETECTORS + rel.NAMES and args[1] in ("fixed", "calibrated"):
        worker(suite, *args)
        return
    if args not in ([], ["--with-rel"], ["--rel-only"], ["--report-only"]):
        raise SystemExit("Expected --with-rel, --rel-only or --report-only")
    policy = choose(dest)
    print("Single reconstruction policy:", policy)
    if args == ["--report-only"]:
        available = [name for name in DETECTORS + rel.NAMES if scored(dest, name, policy)]
        if not available:
            raise SystemExit("No complete A/B/C scores yet.")
        report(dest, available, policy)
        return
    completed, failed = [], []
    jobs = list(DETECTORS)
    if args:
        if args == ["--rel-only"]:
            jobs = []
            completed = [name for name in DETECTORS if scored(dest, name, policy)]
        for name, path in rel.checkpoints(Path(os.environ["ROOT"])).items():
            if path.is_file():
                jobs.append(name)
            else:
                print("Unavailable", name, path)
        if not any(name in rel.NAMES for name in jobs):
            failed.append("no independent REL checkpoints found")
    for name in jobs:
        print("Evaluating", name, flush=True)
        if subprocess.call([sys.executable, "-u", "-m", "vod_wide.loss_detection", name, policy]):
            failed.append(name)
            print("Failed", name, "Continuing with remaining detectors.")
        else:
            completed.append(name)
            report(dest, completed, policy)
    if failed:
        raise SystemExit(f"Incomplete detectors {failed}. Fix and rerun to reuse completed scores.")
    print(f"Finished {3*len(completed)} reconstructed comparisons plus clean and fog baselines.")


if __name__ == "__main__":
    main()
