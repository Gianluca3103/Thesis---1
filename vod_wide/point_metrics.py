"""Single-scan geometry. All NN searches stay within one frame and one region."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from aura_fog.localization import centers, keys
from aura_fog.r2_metrics import GRID, require, write_csv
from vod_a import inputs
from vod_a.release import EVAL

REGIONS = ("fault", "scene", "far30")
FIELDS = ("fscore_0p2","fscore_0p4","accuracy_0p2","completeness_0p2","chamfer_m")


def distances(tree, xyz):
    return tree.query(xyz, k=1)[0] if len(xyz) else np.empty(0)


def counts(pred_to_clean, clean_to_pred):
    # Precision and recall pool all point counts. In a one-sided empty frame the
    # nonempty direction is all misses. There is no finite Chamfer for that frame.
    a,b = pred_to_clean, clean_to_pred
    valid = len(a)>0 and len(b)>0
    return Counter(views=1, predicted=len(a), reference=len(b),
                   correct2=int((a<=.2).sum()), correct4=int((a<=.4).sum()),
                   covered2=int((b<=.2).sum()), covered4=int((b<=.4).sum()),
                   no_chamfer=int(not valid), sum_a=float(a.sum()) if valid else 0.,
                   sum_b=float(b.sum()) if valid else 0., na=len(a) if valid else 0,
                   nb=len(b) if valid else 0)


def summarize(c):
    def div(x,y):
        return x/y if y else 0.
    def at(k):
        a = div(c["correct"+k], c["predicted"])
        b = div(c["covered"+k], c["reference"])
        return a,b,div(2*a*b,a+b)
    a,b,f = at("2")
    cd = (c["sum_a"]/c["na"]+c["sum_b"]/c["nb"])/2 if c["na"] and c["nb"] else None
    return dict(views=c["views"],fscore_0p2=f, fscore_0p4=at("4")[2],
                accuracy_0p2=a, completeness_0p2=b, chamfer_m=cd,
                predicted=c["predicted"], reference=c["reference"],
                no_chamfer=c["no_chamfer"])


def compare(clean, measured, variants):
    """Reuse the two searches for measured points across all thresholds."""
    target = cKDTree(clean)
    forward = distances(target,measured)
    reverse = distances(cKDTree(measured),clean)
    results = {"measured":counts(forward,reverse)}
    for name,extra in variants.items():
        a = np.concatenate((forward,distances(target,extra)))
        b = np.minimum(reverse,distances(cKDTree(extra),clean)) if len(extra) else reverse
        results[name] = counts(a,b)
    return results


def regions(clean, measured, variants):
    # Same 2 m XY columns as the fault-area IoU. Never filter to predicted gates.
    clean_k,measured_k = keys(clean),keys(measured)
    missing = np.setdiff1d(clean_k,measured_k)
    area = GRID.count(missing)>0
    groups = {}
    for region in REGIONS:
        def crop(a):
            if region=="scene":
                return a
            if region=="fault":
                return a[area[GRID.tile(keys(a))]]
            return a[np.hypot(a[:,0],a[:,1])>=30.]
        groups[region] = compare(crop(clean),crop(measured),{k:crop(v) for k,v in variants.items()})
    return groups


def line(m):
    cd = "n/a" if m["chamfer_m"] is None else f"{m['chamfer_m']:.4f} m"
    return (f"F@0.2 {m['fscore_0p2']:.2%} | F@0.4 {m['fscore_0p4']:.2%} | "
            f"accuracy@0.2 {m['accuracy_0p2']:.2%} | completeness@0.2 {m['completeness_0p2']:.2%}"
            f" | Chamfer {cd}")


class Report:
    def __init__(self,path):
        self.path = Path(path)
        self.totals = defaultdict(Counter)
        self.ids = set()

    def add(self, fid, clean, measured, variants):
        require(fid not in self.ids,"Repeated scoring frame "+fid)
        self.ids.add(fid)
        for region,results in regions(clean,measured,variants).items():
            for policy,c in results.items():
                self.totals[policy,region].update(c)

    def finish(self, expected):
        require(len(self.ids)==expected>0,"Incomplete point metrics")
        rows = []
        for (policy,region),c in self.totals.items():
            require(c["views"]==expected,"Incomplete point metrics for "+policy)
            m = summarize(c)
            rows.append(dict(policy=policy,region=region,**m))
            print(f"{self.path.stem} | {policy} {region} | {line(m)}")
        self.path.parent.mkdir(parents=True,exist_ok=True)
        write_csv(self.path,rows)
        return rows


class Validation(Report):
    def __init__(self, path, scans, allowed):
        super().__init__(path)
        self.scans,self.allowed = scans,allowed

    def observe(self,frame_id,added,positions=None):
        require(int(frame_id)%2==0,"Invalid VoD view")
        fid = f"{int(frame_id)//2:05d}"
        require(fid in self.allowed,"Expected an inner validation frame")
        inv = np.linalg.inv(inputs.geometry(self.scans,fid))
        clean = inputs.region(self.scans.scan(fid,"clear"),inv)[:,:3]
        measured = inputs.region(self.scans.scan(fid,EVAL[4]),inv)[:,:3]
        require(not np.isin(added, keys(measured)).any(),"Prediction on a measured cell")
        self.add(fid,clean,measured,{"fixed":centers(added).astype("f4") if positions is None else positions})
