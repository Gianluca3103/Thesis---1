"""Label-free metric placement plus pooled evaluation on the unchanged VoD regions."""
from collections import Counter, defaultdict
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from aura_fog.localization import centers, keys
from aura_fog.r2_metrics import GRID
from vod_wide import point_metrics as pm
from vod_wide.stage import EXTENT
from .cache import reband


def merge(xyz, confidence, measured, radius):
    """Complete-link bound: no pair in a cluster is farther than radius."""
    points, scores = xyz.copy(), confidence.copy()
    if not len(points) or radius <= 0:
        return points, scores, 0
    pairs = cKDTree(points).query_pairs(radius, output_type="ndarray")
    if len(pairs):
        # Only visit colliding neighbours. A-X-B cannot become one cluster if A-B is too far.
        adjacency = defaultdict(set)
        for i,j in pairs:
            adjacency[i].add(j)
            adjacency[j].add(i)
        alive = np.ones(len(points), bool)
        for i in sorted(adjacency):
            if not alive[i]:
                continue
            group = [i]
            compatible = adjacency[i].copy()
            for j in sorted(adjacency[i]):
                if alive[j] and j in compatible:
                    group.append(j)
                    alive[j] = False
                    compatible.intersection_update(adjacency[j])
            if len(group) > 1:
                points[i] = xyz[group].mean(0, dtype=np.float64)
                scores[i] = confidence[group].max()
        points, scores = points[alive], scores[alive]
    near = cKDTree(measured[:, :3]).query(points, distance_upper_bound=radius+1e-10)[0] <= radius
    return points[~near], scores[~near], int(near.sum())


def place(ids, delta, confidence, measured, cfg):
    if not np.isfinite(delta).all() or not np.isfinite(confidence).all():
        raise ValueError("Nonfinite prediction")
    take = confidence >= cfg.threshold
    before = centers(ids[take]).astype("f4")
    moved = (centers(ids[take]) + delta[take]).astype("f4")
    ok = np.all((moved >= EXTENT[:3]) & (moved < EXTENT[3:]), 1)
    moved = moved[ok]
    start = perf_counter()
    # Legacy subvoxel arm retains all points, including near adjacent faces.
    final, prob, removed = merge(moved, confidence[take][ok], measured,
                                 cfg.merge_radius_m if cfg.radius_m else 0.)
    return (dict(before=before, moved=moved, merged=final), prob, take, ok, removed,
            perf_counter()-start)


def fuse(measured, generated):
    """XYZ cloud. Keep any original measured channels intact in the upstream scan."""
    return np.concatenate([measured[:, :3], generated], 0)


def ratio(a, b):
    return float(a/b) if b else 0.


def regions(x, area):
    return {"scene":x, "fault":x[area[GRID.tile(keys(x))]],
            "far30":x[np.hypot(x[:,0], x[:,1]) >= 30]}


class Report:
    def __init__(self):
        self.stats = Counter()
        self.regions = defaultdict(Counter)
        self.bands = defaultdict(Counter)
        self.hist = np.zeros(10001, dtype="i8")
        self.max_m = 0.

    def add(self, clean, measured, gate, ids, delta, result, cfg, labels=None, ground=None,
            full=True, radar_gate=None):
        variants, _, take, ok, removed, seconds = result
        true, seen = np.unique(keys(clean)), np.unique(keys(measured))
        missing = np.setdiff1d(true, seen)
        area = GRID.count(missing)>0
        src, dst = ids[take][ok], keys(variants["moved"])
        src_hit, dst_hit = np.isin(src, missing), np.isin(dst, missing)
        generated = keys(variants["merged"])
        unique = np.unique(generated)
        old = np.intersect1d(ids[take], missing)
        fresh = np.setdiff1d(np.intersect1d(unique, missing), old)
        length = np.linalg.norm(delta, axis=1)
        self.hist += np.bincount(np.minimum(np.rint(length*10000).astype(int),10000),
                                 minlength=len(self.hist))
        self.max_m = max(self.max_m, float(length.max(initial=0)))
        self.stats.update(views=1, eligible=len(ids), empty_gates=int(not len(ids)),
            missing=len(missing), covered=int(np.isin(missing, gate).sum()),
            selected=int(take.sum()), before_merge=len(dst), after_merge=len(generated),
            merged=len(dst)-len(generated)-removed, removed_near_measured=removed,
            unique_destinations=len(unique), oob=int((~ok).sum()), crossing=int((src!=dst).sum()),
            outside_gate=int((~np.isin(dst, gate)).sum()), fp_to_tp=int((~src_hit & dst_hit).sum()),
            tp_to_fp=int((src_hit & ~np.isin(dst, true)).sum()), newly_recovered=len(fresh),
            displacement_sum=float(length.sum()), merge_s=seconds)
        if radar_gate is not None:
            self.stats["outside_radar"] += int((~np.isin(dst,radar_gate)).sum())
        if labels is not None:
            band = reband(labels, cfg)
            err = np.linalg.norm(delta-labels["delta"], axis=1)
            for i in range(-1,len(cfg.weights)):
                mask = band == i
                self.bands[i].update(count=int(mask.sum()), distance=float(length[mask].sum()),
                                     error=float(err[mask].sum()))
        ref = regions(clean, area)
        fog = regions(measured, area)
        ng = np.unique(keys(clean[~ground])) if ground is not None else None
        for name,extra in dict(measured=np.empty((0,3)), **variants).items():
            add = np.setdiff1d(keys(extra), seen)
            c = self.regions[name,"additions"]
            correct = np.intersect1d(add, missing)
            c.update(tp=len(correct), pred=len(add), gt=len(missing),
                     inside_fp=int(area[GRID.tile(np.setdiff1d(add, missing))].sum()),
                     outside_fp=int((~area[GRID.tile(add)]).sum()),
                     gate_tp=int(np.isin(correct, gate).sum()), gate_pred=int(np.isin(add, gate).sum()))
            if ng is not None:
                c["valid_planes"] += 1
                for group, subset in (("ground", np.setdiff1d(missing,ng)),
                                      ("non_ground", np.intersect1d(missing,ng))):
                    covered = np.intersect1d(subset,gate)
                    c.update({group+"_hit":int(np.isin(subset, add).sum()), group+"_missing":len(subset),
                              group+"_covered":len(covered), group+"_gate_hit":int(np.isin(covered,add).sum())})
            for region,extra_r in regions(extra, area).items():
                target = ref[region]
                cloud = fuse(fog[region], extra_r)
                c = self.regions[name,region]
                t, p = np.unique(keys(target)), np.unique(keys(cloud))
                c.update(tp=int(np.isin(p,t,assume_unique=True).sum()), gt=len(t), pred=len(p))
                if full:
                    a = pm.distances(cKDTree(target),cloud)
                    b = pm.distances(cKDTree(cloud),target)
                    c.update(pm.counts(a,b))
                    for cm in (5,10):
                        c["p"+str(cm)] += int((a<=cm/100).sum())
                        c["r"+str(cm)] += int((b<=cm/100).sum())

    def summary(self):
        c = self.stats
        result = dict(counts=dict(c), max_m=self.max_m, mean_m=ratio(c["displacement_sum"],c["eligible"]),
            crossing_rate=ratio(c["crossing"], c["before_merge"]),
            outside_gate_rate=ratio(c["outside_gate"], c["before_merge"]),
            oob_rate=ratio(c["oob"], c["selected"]), merge_rate=ratio(c["merged"], c["before_merge"]),
            points_per_destination=ratio(c["after_merge"],c["unique_destinations"]),
            gate_recall=ratio(c["covered"],c["missing"]))
        for q in (10,25,50,75,90,95,99):
            result[f"p{q}_m"] = float(np.searchsorted(self.hist.cumsum(), q*c["eligible"]/100)/10000)
        if "outside_radar" in c:
            result["outside_radar_rate"] = ratio(c["outside_radar"],c["before_merge"])
        result["bands"] = {str(i):dict(count=v["count"], mean_m=ratio(v["distance"],v["count"]),
            error_m=ratio(v["error"],v["count"]) if i>=0 else None) for i,v in self.bands.items()}
        for (name,region),v in self.regions.items():
            row = dict(iou=ratio(v["tp"],v["gt"]+v["pred"]-v["tp"]),
                       precision=ratio(v["tp"],v["pred"]), recall=ratio(v["tp"],v["gt"]), counts=dict(v))
            if region=="additions":
                row["in_gate_iou"] = ratio(v["gate_tp"], c["covered"]+v["gate_pred"]-v["gate_tp"])
                for group in ("ground","non_ground"):
                    if group+"_missing" in v:
                        row[group+"_recall"] = ratio(v[group+"_hit"], v[group+"_missing"])
                        row[group+"_gate_coverage"] = ratio(v[group+"_covered"],v[group+"_missing"])
                        row[group+"_in_gate_recall"] = ratio(v[group+"_gate_hit"],v[group+"_covered"])
                if v["valid_planes"]==c["views"]:
                    row["in_gate_ng_iou"] = ratio(v["non_ground_gate_hit"],
                        v["non_ground_covered"]+v["gate_pred"]-v["non_ground_gate_hit"])
            if v["views"]:
                row.update(pm.summarize(v))
                for cm in (5,10):
                    a,b = ratio(v["p"+str(cm)], v["predicted"]), ratio(v["r"+str(cm)], v["reference"])
                    row["fscore_"+("0p05" if cm==5 else "0p1")] = ratio(2*a*b, a+b)
            result.setdefault(name,{})[region] = row
        return result
