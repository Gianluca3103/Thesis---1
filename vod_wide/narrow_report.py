"""L4-only detector comparison, in the detector's separate Python 3.8 environment."""
import csv
import os
from pathlib import Path
import sys

from .score import score
from vod_a.release import read


def report(parent, baseline, histories):
    inputs, folders = [], {}
    for n in histories:
        out = parent/f"radar{n}"
        runs = [baseline/out.name, out/"clipped", out]
        inputs.extend(runs)
        for run, label in zip(runs, ("baseline","clipped","new")):
            folders[run] = out/"scores"/label
    score("L4DR", inputs[0], parent/"detectors", inputs, reuse=baseline,
          levels=(4,), score_dirs=folders)
    rows = []
    print("VoD L4 | frozen L4DR AP_R40 Moderate | detector radar fixed at five sweeps")
    print("Stack  Arm               NG IoU  NG on 1.6m  Add IoU   Scene   Fault  Raw mAP  R2 mAP")
    for i, n in enumerate(histories):
        with (parent/f"radar{n}"/"reconstruction.csv").open(newline="") as src:
            results = list(csv.DictReader(src))
        if len(results)!=3:
            raise ValueError("Missing comparisons")
        for r, run in zip(results,inputs[3*i:3*i+3]):
            raw, repaired = [read(folders[run]/f"L4DR-4-{k}.json")["AP_3d"]["R40_moderate"]
                             for k in ("raw","repaired")]
            r.update(raw_mAP=raw["mAP"], **repaired)
            rows.append(r)
            metrics = [r[k] for k in ("in_gate_ng_iou","reference_1p6_ng_iou","additions_iou",
                                      "scene_iou","fault_area_iou")]
            print(f"{n:5}  {r['arm']:16}", " ".join(f"{float(v):7.2%}" if v else "    n/a" for v in metrics),
                  f"{r['raw_mAP']:8.2f} {r['mAP']:7.2f}")
    name = "comparison.csv" if histories==[5,20] else f"comparison_radar{histories[0]}.csv"
    with (parent/name).open("w",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("IoUs in fractions and AP in percent:",parent/name)


if __name__=="__main__":
    report(Path(os.environ["WIDE"]),Path(os.environ["L4_SOURCE"]),list(map(int,sys.argv[1:])))
