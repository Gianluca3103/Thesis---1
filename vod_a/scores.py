"""Report KITTI 3D AP_R40 Moderate and preserve per-class AP for all difficulties."""
import csv
import numpy as np
from .release import CLASSES, EVAL, read

NAMES = ("PP_lidar", "SVEFusion", "L4DR")


# L4DR Table 2, Moderate APs by class, rounded to one decimal in the paper.
# https://arxiv.org/pdf/2408.03677 (paper does not label the AP interpolation variant)
PUBLISHED = ((76.6,72.3,90.4), (73.2,72.1,91.0), (56.4,59.9,70.8),
             (41.4,50.6,67.7), (26.2,30.7,29.7))


def ap(gt, detections):
    from pcdet.datasets.vod.kitti_object_eval_python import eval as kitti
    if len(gt)!=len(detections) or not gt:
        raise ValueError("Missing validation predictions")
    overlaps = np.array([[[.7,.5,.5],[.5,.25,.25],[.5,.25,.25]]])
    result = kitti.eval_class(gt,detections,[0,1,2],[0,1,2],2,overlaps,
                              num_parts=min(len(gt),100))
    reports = {}
    for method, fn in (("R40",kitti.get_mAP_R40),("R11",kitti.get_mAP)):
        scores = fn(result["precision"])[:,:,0]
        if scores.shape!=(3,3) or not np.isfinite(scores).all():
            raise ValueError("Invalid 3D AP")
        for i, diff in enumerate(("easy","moderate","hard")):
            reports[method+"_"+diff] = dict(zip(CLASSES,scores[:,i].tolist()),mAP=float(scores[:,i].mean()))
    return reports


def rows(summary):
    output = []
    for level,beta in enumerate(EVAL):
        ref = summary["L4DR",level,"raw"]["AP_3d"]["R40_moderate"]["mAP"]
        for name in NAMES:
            raw, fixed = (summary[name,level,arm] for arm in ("raw","repaired"))
            if raw["checkpoint"]!=fixed["checkpoint"] or raw["frames"]!=1296 or fixed["frames"]!=1296:
                raise ValueError(f"Unpaired results for {name} {beta}")
            line = dict(detector=name, training="mixed" if name=="L4DR" else "clean",
                        level=level,beta=beta, frames=1296)
            a,b = (d["AP_3d"]["R40_moderate"] for d in (raw, fixed))
            for k in (*CLASSES,"mAP"):
                line["raw_"+k] = a[k]
                line["repaired_"+k] = b[k]
                line["gain_"+k+"_pp"] = b[k]-a[k]
            line["paper_L4DR_rounded_mean"] = sum(PUBLISHED[level])/3
            line["raw_L4DR"] = ref
            line["repaired_minus_raw_L4DR_pp"] = b["mAP"]-ref
            output.append(line)
    return output


def report(out):
    scores = {(name,i,arm):read(out/"scores"/f"{name}-{i}-{arm}.json")
              for name in NAMES for i in range(len(EVAL)) for arm in ("raw","repaired")}
    data = rows(scores)
    path = out/"comparison.csv"
    with path.open("w",newline="") as file:
        writer = csv.DictWriter(file,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    print("KITTI Moderate 3D AP_R40 | Car .50, Pedestrian .25, Cyclist .25")
    print("Detector       beta      raw   repaired  gain pp   vs raw L4DR pp")
    for x in data:
        print(f"{x['detector']:13} {x['beta']:6} {x['raw_mAP']:7.2f} {x['repaired_mAP']:8.2f} "
              f"{x['gain_mAP_pp']:+8.2f} {x['repaired_minus_raw_L4DR_pp']:+12.2f}")
    print("Complete results",path)
