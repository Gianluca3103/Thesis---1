"""Frozen PointPillars controls on official L4. Clean XYZ is an oracle filter only."""
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy.spatial import cKDTree


def matched(clean, fog):
    # Keep measured XYZ/intensity, never substitute a clean observation.
    tree = cKDTree(clean[:, :3])
    return tree.query(fog[:, :3], k=1, distance_upper_bound=.001)[0] < .001


class Control:
    def __init__(self, source):
        self.source = source
        self.zero = False
        self.keep = None

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "source"), name)

    def scan(self, idx, beta):
        raw = self.source.scan(idx, beta)
        if self.zero:
            assert beta == "clear"
            raw = raw.copy()
            raw[:, 3] = 0
        if self.keep is not None:
            assert beta == "0.200"
            raw = raw[self.keep[idx]]
        return raw


def main():
    from tqdm import tqdm
    from vod_a import detectors as det
    from . import ap_detection as ap
    root, suite, detector, vod = (Path(os.environ[k]) for k in ("ROOT","SUITE","DETECTOR","VOD"))
    dest = suite/"detection_ap"
    out = Path(tempfile.mkdtemp(prefix="pp-control-", dir=dest))
    print("Results",out)
    ids = ap.splits(vod)
    frames = ids["val"]
    if len(frames)!=1296 or ids != ap.read(suite/"wbce/ids.json"):
        raise ValueError("Unexpected VoD split")
    scans = ap.Scans(vod, ap.read(suite/"wbce/release.json"))
    name = "PP_lidar"
    model,cfg,empty,cls,identity = ap.load(root,suite,name,detector,ids,scans,out)
    if cls is not det.VoD or identity != ap.read(dest/name/"identity.json"):
        raise ValueError("PointPillars preprocessing or weights changed")
    workers = int(os.getenv("DETECTOR_WORKERS","2"))
    infos = det.annotations(empty,frames,"official",out,workers)
    control = Control(scans)
    data = cls(cfg,control,name,infos)
    gt = [v["annos"] for v in infos]
    results = []

    def score(label, beta, additions=None, zero=False, keep=None, cut=None):
        data.beta, data.added = beta, additions
        control.zero, control.keep = zero, keep
        det.trainer.set_random_seed(ap.SEED)
        pred,_ = det.trainer.predict(model,data,workers,1)
        metrics = det.ap(gt,pred)["R40_moderate"]
        results.append(dict(condition=label,cut=cut,**metrics))
        ap.table(out/"comparison.csv",results)
        print(label,metrics,flush=True)
        return metrics["mAP"]

    clean_map = score("clean","clear")
    zero_map = score("clean_zero_intensity","clear",zero=True)
    print(f"Zero intensity change {zero_map-clean_map:+.4f} pp")
    masks, counts = {}, []
    for fid in tqdm(frames,desc="Clean XYZ oracle, 1 mm"):
        mask = matched(scans.scan(fid,"clear"),scans.scan(fid,"0.200"))
        masks[fid] = mask
        counts.append(dict(frame=fid,total=len(mask),kept=int(mask.sum()),removed=int((~mask).sum())))
    ap.table(out/"filter_counts.csv",counts)
    print("Removed",sum(c["removed"] for c in counts),"of",sum(c["total"] for c in counts))
    if any(not m.any() for m in masks.values()):
        raise ValueError("Empty matched scan. Check alignment in filter_counts.csv before scoring.")
    score("fog","0.200")
    score("fog_filtered","0.200",keep=masks)
    trials = ap.read(dest/"selection.json")["trials"]
    prior = ap.read(dest/name/"official/inputs.json")
    for arm,(letter,_) in ap.TRIALS.items():
        folder = dest/arm/"official"
        manifest = ap.read(folder/"manifest.json")
        if manifest != prior[arm] or manifest["frames"] != frames:
            raise ValueError("Changed repair inputs")
        cut = trials[arm]["shared"]
        added = {}
        for i in range(0,len(frames),48):
            with np.load(folder/f"{i:05d}.npz",allow_pickle=False) as archive:
                for fid in frames[i:i+48]:
                    added[fid] = ap.ap_points.threshold(archive[fid],cut)
        before = score(letter,"0.200",added,cut=cut/1000)
        after = score(letter+"_filtered","0.200",added,keep=masks,cut=cut/1000)
        print(f"{letter} shared {cut/1000:.3f} | filter change {after-before:+.4f} pp")
    print((out/"comparison.csv").read_text(),out)


if __name__ == "__main__":
    main()
