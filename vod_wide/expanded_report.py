"""Frozen L4DR comparison under detector Python. Rank reconstructions by fault-area gain."""
import csv
import os
from pathlib import Path
import sys

from .score import score
from vod_a.release import read


def report(parent, baseline, histories):
    folders, inputs = {}, []
    for n in histories:
        out = parent/f"radar{n}"
        for run, label in ((baseline/out.name,"baseline"),(out,"expanded")):
            inputs.append(run)
            folders[run] = out/"scores"/label
    score("L4DR",inputs[0],parent/"detectors",inputs,reuse=baseline,levels=(4,),score_dirs=folders)
    rows = []
    for i,n in enumerate(histories):
        with (parent/f"radar{n}"/"reconstruction.csv").open(newline="") as src:
            results = list(csv.DictReader(src))
        if [r["arm"] for r in results]!=["saved_1.6","fixed_3.2","calibrated_3.2"]:
            raise ValueError("Missing comparisons")
        for r,run in zip((results[0],results[2]),inputs[2*i:2*i+2]):
            raw,repaired = [read(folders[run]/f"L4DR-4-{k}.json")["AP_3d"]["R40_moderate"]
                            for k in ("raw","repaired")]
            r.update(raw_mAP=raw["mAP"], **repaired)
            rows.append(r)
    rows.sort(key=lambda r:float(r["fault_gain_pp"]), reverse=True)
    print("VoD L4 | frozen L4DR AP_R40 Moderate | detector always uses five radar sweeps")
    print("Stack  Gate              Input   Fault   Gain pp   Scene   Outside FP   Raw mAP   R2 mAP")
    for r in rows:
        print(f"{r['sweeps']:>5}  {r['arm']:16} {float(r['input_fault_area_iou']):6.2%} "
              f"{float(r['fault_area_iou']):7.2%} {float(r['fault_gain_pp']):+8.3f} "
              f"{float(r['scene_iou']):7.2%} {int(r['outside_fp']):12,} {r['raw_mAP']:9.2f} {r['mAP']:8.2f}")
    name = "comparison.csv" if histories==[5,20] else f"comparison_radar{histories[0]}.csv"
    path = parent/name
    with path.with_suffix(".part").open("w",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".part").replace(path)
    print("Comparison",path)


if __name__=="__main__":
    report(Path(os.environ["WIDE"]),Path(os.environ["L4_SOURCE"]),list(map(int,sys.argv[1:])))
