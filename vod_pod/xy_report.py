"""Paired R1 evaluation at the same fixed and individually calibrated occupancy cuts."""
import os
import sys
import csv
from pathlib import Path
import numpy as np
from vod_a import detectors as det
from vod_a.release import SEED, read, fixed, sha, splits, write
from vod_wide.r1_detection import DetectorScans, additions
from vod_wide import ap_detection as ap


def geometry(old,out):
    rows = []
    for arm,path in (("R1",old),("XY512",out)):
        with (path/"comparison.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row["policy"].startswith("unified_"):
                    rows.append(dict(model=arm,**row))
    with (out/"paired_geometry.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Fault area | model policy IoU F@0.2 F@0.4 Chamfer(m)")
    for r in rows:
        if r["region"]=="fault":
            print(r["model"],r["policy"],*["%.2f%%"%(100*float(r[k])) for k in
                  ("iou","fscore_0p2","fscore_0p4")],r["chamfer_m"])


def main(name):
    root, out, vod, detector = (Path(os.environ[k]) for k in ("ROOT","OUT","VOD","DETECTOR"))
    suite = root/"unified_L4_radar5_losses_v1"
    old = root/"unified_L4_radar5_intensity_v1/r1_wbce"
    if name=="L4DR" and (old/"comparison.csv").is_file():
        geometry(old,out)
    ids = splits(vod)
    frames = ids["val"]
    scans = DetectorScans(vod,read(out/"release.json"))
    folder = out/"detection"/name
    model,cfg,empty,cls,_ = ap.load(root,suite,name,detector,ids,scans,folder)
    infos = det.annotations(empty,frames,"official",folder,2)
    data = cls(cfg,scans,name,infos)
    if len(frames)!=1296 or data.training or data.scans is not scans or any("annos" in v for v in data.vod_infos):
        raise ValueError("Unexpected validation inputs")
    gt = [v["annos"] for v in infos]
    rows = []
    for arm,path in (("R1",old),("XY512",out)):
        pol = read(path/"repairs/policy.json")
        if (pol["r2"]!=sha(path/"r2/best_fault_area.ckpt") or pol["level"]!=4 or
            read(path/"ids.json")!=ids or read(path/"release.json")!=scans.files or
            pol["experiment"]!=sha(path/"experiment.json") or pol["frames"]!=sha(path/"ids.json")):
            raise ValueError("Different split, checkpoint or release")
        fixed(folder/(arm+"_policy.json"),pol)
        for tag in ("fixed","calibrated"):
            target = folder/(arm+"_"+tag+".json")
            if not target.is_file():
                if tag=="calibrated" and arm=="R1":
                    scans.extras = additions(path,frames)
                else:
                    scans.extras = {}
                    for i in range(0,len(frames),48):
                        with np.load(path/"repairs"/f"{i:05d}.npz") as archive:
                            for fid in frames[i:i+48]:
                                xyz = archive[fid+("_fixed" if tag=="fixed" else "_4")]
                                scans.extras[fid] = np.pad(xyz,((0,0),(0,1)))
                data.beta = "0.200"
                det.trainer.set_random_seed(SEED)
                pred,_ = det.trainer.predict(model,data,2,1)
                write(target,det.ap(gt,pred)["R40_moderate"])
            row = dict(detector=name,model=arm,epoch=pol["epoch"],policy=tag,
                       cut=.5 if tag=="fixed" else pol["threshold"], **read(target))
            print(row)
            rows.append(row)
    file = out/"detection.csv"
    if file.exists():
        with file.open(newline="") as stream:
            rows = [r for r in csv.DictReader(stream) if r["detector"]!=name]+rows
    with file.open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main(sys.argv[1])
