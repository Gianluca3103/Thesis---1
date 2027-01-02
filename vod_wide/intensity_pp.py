"""Pair identical reconstructed coordinates with zero or predicted intensity."""
import os
from pathlib import Path
import tempfile

import numpy as np
from . import ap_detection as ap


def merge(scan, extra, zero):
    if (extra.dtype != np.float32 or extra.ndim!=2 or extra.shape[1]!=4 or
            not np.isfinite(extra).all()):
        raise ValueError("Invalid XYZI additions")
    result = np.concatenate((scan,extra))
    if zero:
        result[len(scan):,3] = 0
    return result


def main():
    from vod_a import detectors as det
    root,suite,detector,vod = (Path(os.environ[k]) for k in ("ROOT","SUITE","DETECTOR","VOD"))
    run = root/"unified_L4_radar5_intensity_v1"
    out = Path(tempfile.mkdtemp(prefix="pp-",dir=run))
    ids = ap.splits(vod)
    frames = ids["val"]
    scans = ap.Scans(vod,ap.read(suite/"wbce/release.json"))
    name = "PP_lidar"
    model,cfg,empty,cls,identity = ap.load(root,suite,name,detector,ids,scans,out)
    if (cls is not det.VoD or identity != ap.read(suite/"detection_ap"/name/"identity.json")
            or ids!=ap.read(suite/"wbce/ids.json") or len(frames)!=1296):
        raise ValueError("Wrong detector or split")
    workers = int(os.getenv("DETECTOR_WORKERS","2"))
    infos = det.annotations(empty,frames,"official",out,workers)
    gt = [v["annos"] for v in infos]

    class Dataset(cls):
        def get_pc(self,idx):
            return merge(self.scans.scan(idx,"0.200"),self.extra[idx],self.zero)

    data = Dataset(cfg,scans,name,infos)
    results = []
    for arm in ("r1_wbce","r1_intensity","r2_intensity"):
        src = run/arm
        policy = ap.read(src/"repairs/policy.json")
        if (ap.read(src/"ids.json")!=ids or policy["r2"]!=ap.sha(src/"r2/best_fault_area.ckpt")
                or policy["threshold"]!=ap.read(src/"r2/results.json")["threshold"]):
            raise ValueError("Different repair policy or checkpoint")
        data.extra = {}
        for start in range(0,len(frames),48):
            with np.load(src/"repairs"/f"{start:05d}.npz",allow_pickle=False) as z:
                for fid in frames[start:start+48]:
                    xyz = z[fid+"_4"]
                    xyzi = (np.pad(xyz,((0,0),(0,1))) if arm=="r1_wbce" else z[fid+"_4_xyzi"])
                    if not np.array_equal(xyzi[:,:3],xyz):
                        raise ValueError("Different geometry")
                    data.extra[fid] = xyzi
        for zero in ([True] if arm=="r1_wbce" else [True,False]):
            data.zero = zero
            det.trainer.set_random_seed(ap.SEED)
            pred,_ = det.trainer.predict(model,data,workers,1)
            metrics = det.ap(gt,pred)["R40_moderate"]
            results.append(dict(arm=arm,epoch=policy["epoch"],threshold=policy["threshold"],
                intensity="zero" if zero else "predicted",**metrics))
            print(results[-1])
            ap.table(out/"comparison.csv",results)
    print(out/"comparison.csv")


if __name__=="__main__":
    main()
