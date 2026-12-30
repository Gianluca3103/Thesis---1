"""Combine matched local results. No paper values or oracle test tuning."""
import csv
import math
import os
from pathlib import Path

from vod_a.release import CLASSES, EVAL, FILES, read, sha
from .protocol import best_epoch


def require(path, row, expected):
    for k, v in expected.items():
        if row.get(k) != v:
            raise ValueError(f"{path} has incompatible {k}")


def collect(base, source, seed):
    if read(base/"split.json")["official"] != read(source/"ids.json")["val"]:
        raise ValueError("Held-out frame order changed")
    common = dict(frames=1296, ids=sha(source/"ids.json"),
                  scoring=sha(Path(__file__).parents[1]/"vod_a/scores.py"))
    runs = []
    config = None
    settings = None
    for arm in ("rel", "l4dr"):
        folder = base/arm/("seed%d" % seed)
        if not (folder/"experiment.json").is_file():
            continue
        identity = read(folder/"experiment.json")
        require(folder, identity, dict(split=sha(base/"split.json"), source=sha(source/"run.json"),
                release=sha(source/"release.json"), training_beta="0.200", sweeps=5,
                arm=arm, seed=seed, scoring=common["scoring"]))
        if config is not None and config != identity["config"]:
            raise ValueError("Different base detector configurations")
        schedule = {k:identity[k] for k in ("batch","epochs","workers","code","detector")}
        if settings is not None and schedule != settings:
            raise ValueError("Different training settings across Experiment B arms")
        settings = schedule
        config = identity["config"]
        if not (folder/"history.json").is_file():
            continue
        history = read(folder/"history.json")
        if len(history) != identity["epochs"]:
            continue
        selected = best_epoch(history)
        runs.append((folder, dict(arm=arm, seed=seed, epoch=selected,
                                  checkpoint=sha(folder/"best.pth"), config=config)))
    if not runs:
        raise ValueError("No completed detector training found")
    rows = []
    for level, beta in enumerate(EVAL):
        expected = dict(**common, beta=beta, config=config)
        scores = {}

        def add(model, path, checks):
            if not path.is_file():
                print("Missing score, omitting", path)
                return
            row = read(path)
            require(path, row, {**expected, **checks})
            values = row["AP_3d"]["R40_moderate"]
            if (not all(0 <= values[k] <= 100.00001 for k in (*CLASSES, "mAP")) or
                    not math.isclose(sum(values[c] for c in CLASSES)/3, values["mAP"], abs_tol=1e-6)):
                raise ValueError("Invalid AP values in "+str(path))
            scores[model] = dict(level="L"+str(level), beta=beta, model=model,
                                 seed=row.get("seed", ""), epoch=row.get("epoch", ""),
                                 **{k: values[k] for k in (*CLASSES, "mAP")})

        for mode, name in (("raw", "frozen_L4DR"), ("repaired", "R2_5_frozen_L4DR")):
            path = source/"scores"/f"L4DR-{level}-{mode}.json"
            if mode=="repaired" and path.exists() and not (source/"repairs/policy.json").exists():
                print("Missing R2 policy, omitting", path)
                continue
            add(name, path, dict(arm=mode, detector="L4DR", checkpoint=FILES["VoD_KITTI.pth"][1],
                repairs=sha(source/"repairs/policy.json") if mode=="repaired" and path.exists() else None))
        for folder, checks in runs:
            name = "REL_independent" if checks["arm"]=="rel" else "L4DR_retrained"
            add(name, folder/f"L{level}.json", checks)
        for row in scores.values():
            for control in ("frozen_L4DR", "R2_5_frozen_L4DR", "L4DR_retrained"):
                row["minus_"+control+"_pp"] = (row["mAP"]-scores[control]["mAP"]
                                               if control in scores else "")
            rows.append(row)
    if not rows:
        raise ValueError("No scored levels")
    return rows


def main():
    base = Path(os.environ["B_WORK"])
    seed = int(os.getenv("SEED", "3103"))
    rows = collect(base, Path(os.environ["L4_SOURCE"])/"radar5", seed)
    out = base/("comparison-seed%d.csv" % seed)
    tmp = out.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(out)
    print("VoD official validation | KITTI 3D AP_R40 Moderate | %")
    print("Fog   Method               Car      Ped  Cyclist      mAP    vs R2 pp")
    for row in rows:
        delta = row["minus_R2_5_frozen_L4DR_pp"]
        diff = f"{delta:+.2f}" if delta != "" else "n/a"
        print("{level}    {model:18} {Car:6.2f} {Pedestrian:8.2f} {Cyclist:8.2f} "
              "{mAP:8.2f} {diff:11}".format(diff=diff.rjust(10), **row))
    print("Results", out)


if __name__ == "__main__":
    main()
