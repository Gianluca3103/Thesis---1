"""Paired frozen-detector evaluation of the two R1 intensity-suite exports."""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from vod_a.release import Scans, read, fixed, write, sha, splits, SEED, CLASSES
from . import ap_detection as ap
from .intensity_pp import merge

ARMS = ("r1_wbce", "r1_intensity")


class DetectorScans(Scans):
    """Supply XYZI before detector-specific transforms. Radar follows the original loader."""
    extras = None

    def scan(self, fid, beta):
        measured = super().scan(fid, beta)
        if self.extras is None:
            return measured
        if beta != "0.200":
            raise ValueError("Only official L4 may receive predicted points")
        return merge(measured, self.extras[fid], False)


def additions(source, frames):
    output = {}
    for start in range(0,len(frames),48):
        with np.load(source/"repairs"/f"{start:05d}.npz",allow_pickle=False) as archive:
            for fid in frames[start:start+48]:
                xyz = archive[fid+"_4"]
                if xyz.ndim != 2 or xyz.shape[1]!=3 or xyz.dtype != np.float32:
                    raise ValueError(f"Bad repair XYZ {source.name} {fid}")
                xyzi = (np.pad(xyz,((0,0),(0,1))) if source.name==ARMS[0]
                        else archive[fid+"_4_xyzi"])
                if (xyzi.shape!=(len(xyz),4) or xyzi.dtype!=np.float32 or
                        not np.isfinite(xyzi).all() or not np.array_equal(xyzi[:,:3],xyz)):
                    raise ValueError(f"Missing or misaligned intensities {source.name} {fid}")
                output[fid] = xyzi
    return output


def verify(run, ids, files):
    metadata = {}
    for arm in ARMS:
        src = run/arm
        plan = read(src/"experiment.json")
        summary = read(src/"r2/results.json")
        expected = dict(r2=sha(src/"r2/best_fault_area.ckpt"),experiment=sha(src/"experiment.json"),
                        frames=sha(src/"ids.json"),level=4,epoch=summary["epoch"],threshold=summary["threshold"])
        if (read(src/"ids.json")!=ids or read(src/"release.json")!=files or
                read(src/"repairs/policy.json")!=expected or not 0<=expected["threshold"]<=1 or
                plan.get("direct_radar") is not False or plan.get("input_channels")!=148 or
                plan.get("loss_variant")!="wbce" or plan.get("radar_frames")!=5 or
                plan.get("support")!=[6,1.6] or plan.get("supervision")!="full_clean_single_scan" or
                (arm==ARMS[1] and (plan.get("arm")!=arm or plan.get("intensity_weight",0)<=0)) or
                (arm==ARMS[0] and plan.get("intensity_weight",0)!=0)):
            raise ValueError(f"Check R1 export, split or checkpoint in {src}")
        metadata[arm] = dict(expected, gate=plan["gate"],
            chunks=[sha(src/"repairs"/f"{i:05d}.npz") for i in range(0,len(ids["val"]),48)])
        print(f"{arm} | EMA epoch {summary['epoch']} | calibrated cut {summary['threshold']:.3f}")
    if metadata[ARMS[0]]["gate"]!=metadata[ARMS[1]]["gate"]:
        raise ValueError("Different R1 gates")
    return metadata


def worker(name, root, suite, run, dest, vod):
    from vod_a import detectors as det
    detector = Path(os.environ["DETECTOR"])
    folder = dest/name
    ids = splits(vod)
    frames = ids["val"]
    scans = DetectorScans(vod,read(suite/"wbce/release.json"))
    model,cfg,empty,cls,identity = ap.load(root,suite,name,detector,ids,scans,folder)
    workers = int(os.getenv("DETECTOR_WORKERS","2"))
    infos = det.annotations(empty,frames,"official",folder,workers)
    gt = [v["annos"] for v in infos]
    data = cls(cfg,scans,name,infos)
    if (data.training or data.scans is not scans or data.added is not None or len(infos)!=len(frames)
            or any("annos" in v for v in data.vod_infos)):
        raise ValueError("Unexpected detector inference data")
    if name=="SVEFusion" and cls is not det.VoD:
        print("Legacy SVEFusion uses XYZ centroids and discards input intensity.")
    for key in ("clean","fog",*ARMS):
        path = folder/(key+".json")
        if not path.is_file():
            scans.extras = None
            if key in ARMS:
                scans.extras = additions(run/key,frames)
            data.beta = "clear" if key=="clean" else "0.200"
            print(f"{name} | {key} | {len(frames)} frames")
            det.trainer.set_random_seed(SEED)
            predictions,_ = det.trainer.predict(model,data,workers,1)
            write(path,det.ap(gt,predictions))
        print(f"{name} {key} mAP {read(path)['R40_moderate']['mAP']:.3f}")


def report(dest, names, meta):
    rows = []
    print("VoD official L4 | KITTI 3D AP_R40 Moderate (%) | gains in percentage points")
    print("Detector       Clean     Fog   R1 WBCE    R1 + I   Delta")
    for name in names:
        scores = {k:read(dest/name/(k+".json"))["R40_moderate"] for k in ("clean","fog",*ARMS)}
        m = [scores[k]["mAP"] for k in ("clean","fog",*ARMS)]
        print(f"{name:12} {m[0]:7.2f} {m[1]:7.2f} {m[2]:9.2f} {m[3]:9.2f} {m[3]-m[2]:+7.2f}")
        for arm in ARMS:
            row = dict(detector=name,arm=arm,epoch=meta[arm]["epoch"],cut=meta[arm]["threshold"])
            for key in ("mAP",*CLASSES):
                score = scores[arm][key]
                row.update({key:score,"clean_"+key:scores["clean"][key],"fog_"+key:scores["fog"][key],
                            "gain_"+key+"_pp":score-scores["fog"][key],
                            "vs_r1_wbce_"+key+"_pp":score-scores[ARMS[0]][key]})
            rows.append(row)
    ap.table(dest/"comparison.csv",rows)
    print("Results",dest/"comparison.csv")


def main():
    root,suite,vod = (Path(os.environ[k]) for k in ("ROOT","SUITE","VOD"))
    run = root/"unified_L4_radar5_intensity_v1"
    dest = run/"r1_detection_v1"
    if len(sys.argv)>1:
        worker(sys.argv[1],root,suite,run,dest,vod)
        return
    ids = splits(vod)
    if ids!=read(suite/"wbce/ids.json"):
        raise ValueError("Detector and reconstruction splits differ")
    meta = verify(run,ids,read(suite/"wbce/release.json"))
    fixed(dest/"inputs.json",dict(arms=meta,release=sha(suite/"wbce/release.json"),
                                  code=sha(__file__),merge=sha(Path(__file__).with_name("intensity_pp.py"))))
    jobs = list(ap.DETECTORS)+["REL_clean"]
    if ap.rel.checkpoints(root)["REL_L4"].is_file():
        jobs.append("REL_L4")
    else:
        print("Optional REL_L4 checkpoint absent")
    done, failed = [], []
    for name in jobs:
        if subprocess.call([sys.executable,"-u","-m","vod_wide.r1_detection",name]):
            failed.append(name)
            print("Failed",name,"Continuing with other detectors")
        else:
            done.append(name)
            report(dest,done,meta)
    if failed:
        raise SystemExit(f"Incomplete detectors {failed}. Rerun to reuse finished scores.")
    print("Finished",done)


if __name__=="__main__":
    main()
