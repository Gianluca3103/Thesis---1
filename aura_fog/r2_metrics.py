"""Paired exact voxel scores. No scoring function contributes to model inputs.

Scene IoU compares observed union additions to all clean voxels. Area IoU
uses the same comparison restricted to 2 m columns containing any missing
clean voxel. Area adds compares only additions inside those columns to ALL
missing voxels. All adds also penalizes additions outside the damaged columns.
Common gate compares predictions to missing non-ground voxels in the baseline
radar gate, keeping the Stage II target fixed even where XGBoost abstained.
Outside FP counts new voxels outside true damaged columns, excluding existing
fog echoes. Counts pool across views before division. Undefined ratios are null.
"""
from collections import defaultdict
import csv
import io

import numpy as np

from .localization import Grid, SHAPE
from vod_fog.cache import _atomic, _json


GRID = Grid(2.)
TOTAL = int(np.prod(SHAPE))
ARMS = ("fog_input", "R2", "R2_xgb_1pct", "R2_xgb_iou")
RATIOS = {
    "scene_iou": ("scene_hit", "scene_union"),
    "fault_area_iou": ("area_hit", "area_union"),
    "fault_additions_iou": ("recovered", "area_add_union"),
    "all_additions_iou": ("recovered", "add_union"),
    "shared_gate_iou": ("recovered_non_ground", "shared_gate_union"),
    "recall": ("recovered", "missing"),
    "precision": ("recovered", "added"),
    "non_ground_recall": ("recovered_non_ground", "missing_non_ground"),
    "gate_recall": ("eligible_missing", "missing"),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def mask(keys):
    keys = np.asarray(keys)
    require(keys.ndim == 1 and np.issubdtype(keys.dtype, np.integer)
            and (not len(keys) or (keys.min() >= 0 and keys.max() < TOTAL)), "Invalid occupancy keys")
    result = np.zeros(TOTAL, bool)
    result[keys] = True
    require(result.sum() == len(keys), "Duplicate occupancy keys")
    return result


def score(observed, clean, missing, missing_ng, predictions):
    """predictions maps each arm to its eligible (unobserved) keys and its added keys."""
    before, target, lost, ng = map(mask, (observed, clean, missing, missing_ng))
    require(np.array_equal(target & ~before, lost) and not (ng & ~lost).any(),
            "Clear/observed occupancy differs from the fog labels")
    area = GRID.count(missing) > 0
    common = np.intersect1d(observed, clean, assume_unique=True)
    in_area = lambda x: int(area[GRID.tile(x)].sum())
    a_hit = in_area(common)
    a_union = in_area(observed) + len(missing)
    scene_union = len(observed) + len(missing)
    intact = ~area & (GRID.count(clean) > 0)
    require(set(predictions) == set(ARMS), "Expected all four inputs to the paired comparison")
    full_gate = mask(predictions["R2"][0])
    gated_ng = int((full_gate & ng).sum())
    out = {}
    for name, (eligible, added) in predictions.items():
        valid, new = mask(eligible), mask(added)
        require(not (before & valid).any() and not (new & ~valid).any(),
                "Measured occupancy or a site outside the gate would be edited")
        require(full_gate[eligible].all(), "XGBoost expanded the radar gate")
        added_tp = int(lost[added].sum())
        ng_tp = int(ng[added].sum())
        added_fp = len(added) - added_tp
        inside_fp = in_area(added) - added_tp
        intact_fp = int(intact[GRID.tile(added)].sum())
        out[name] = dict(
            views=1, eligible=len(eligible), eligible_missing=int(lost[eligible].sum()),
            missing=len(missing), missing_non_ground=len(missing_ng),
            added=len(added), recovered=added_tp, recovered_non_ground=ng_tp,
            shared_gate_target=gated_ng, shared_gate_union=gated_ng+len(added)-ng_tp,
            false_additions=added_fp, outside_fault_fp=added_fp-inside_fp,
            intact_tile_fp=intact_fp, empty_tile_fp=added_fp-inside_fp-intact_fp,
            scene_hit=len(common)+added_tp, scene_union=scene_union+added_fp,
            area_hit=a_hit+added_tp, area_union=a_union+inside_fp,
            area_add_union=len(missing)+inside_fp, add_union=len(missing)+added_fp)
    require(not out["fog_input"]["eligible"], "Invalid no-repair control")
    return out


def pooled(counts):
    return {**counts, **{k: counts[a]/counts[b] if counts[b] else None
                         for k, (a, b) in RATIOS.items()}}


def combine(records):
    totals = defaultdict(lambda: defaultdict(int))
    for row in records:
        for name, counts in row["arms"].items():
            for side in ("all", row["side"]):
                for level in (("all", "fog", "L"+str(row["level"])) if row["level"] else ("all","L0")):
                    bucket = totals[(side, level, name)]
                    for field, value in counts.items():
                        bucket[field] += value
    return [dict(side=s, level=l, arm=a, **pooled(d)) for (s,l,a),d in totals.items()]


def paired(records):
    """Resample scenes as blocks, keeping all views, levels and arms paired."""
    scenes = defaultdict(list)
    for row in records:
        scenes[row["scene"]].append(row)
    weights = np.random.default_rng(42).multinomial(
        len(scenes), np.full(len(scenes), 1 / len(scenes)), size=2000)
    intervals = []
    for level in ("all", "fog", "L0", "L1", "L2", "L3", "L4"):
        rows = [[r for r in group if level == "all" or level == f"L{r['level']}"
                 or (level == "fog" and r["level"] > 0)]
                for group in scenes.values()]
        for metric in ("scene_iou", "fault_area_iou", "fault_additions_iou", "all_additions_iou",
                       "shared_gate_iou"):
            num, den = RATIOS[metric]
            values = {}
            for arm in ARMS[1:]:
                stats = np.asarray([[sum(r["arms"][arm][k] for r in group) for k in (num, den)]
                                    for group in rows], dtype=float)
                a,b = (weights @ stats).T
                values[arm] = (stats[:,0].sum()/stats[:,1].sum() if stats[:,1].sum() else None,
                               np.divide(a,b,where=b>0,out=np.full_like(b,np.nan)))
            ref, boot = values["R2"]
            for arm in ARMS[2:]:
                val, draws = values[arm]
                if ref is None or val is None:
                    continue
                diff = 100*(draws-boot)
                ci = (np.nanpercentile(diff, [2.5,97.5]).tolist()
                      if len(scenes) > 1 and np.isfinite(diff).any() else None)
                intervals.append(dict(level=level, metric=metric, arm=arm, delta_pp=100*(val-ref),
                                      ci95_pp=ci))
    return intervals


def write_csv(path, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    _atomic(path, stream.getvalue().encode())


def finish(folder, identity, records):
    rows = combine(records)
    comparison = paired(records)
    flat = [{**{k:v for k,v in r.items() if k != "arms"}, "arm":name, **pooled(d)}
            for r in records for name,d in r["arms"].items()]
    write_csv(folder/"per_view.csv", flat)
    write_csv(folder/"summary.csv", rows)
    _atomic(folder/"results.json", _json(dict(settings=identity, summary=rows,
                                              paired_vs_R2=comparison)))
    print("Exact 3D voxel IoU | all = L0-L4, fog = L1-L4 | true damaged tiles shared across arms")
    print("Level  Arm            Scene      Area   Area adds  All adds Common gate   Outside FP")
    def fmt(x):
        return f"{x:9.2%}" if x is not None else "        -"
    for r in sorted(rows, key=lambda x: (x['level']!='all', x['level'], ARMS.index(x['arm']))):
        if r["side"] != "all":
            continue
        print(f"{r['level']:6} {r['arm']:13}"+' '.join(fmt(r[k]) for k in list(RATIOS)[:5])
              + f" {r['outside_fault_fp']:13,}")
    print("Paired changes from R2 alone, fog only (L1-L4)")
    for r in comparison:
        if r['level'] == 'fog':
            ci = r["ci95_pp"]
            interval = f" | scene bootstrap 95% CI [{ci[0]:+.3f},{ci[1]:+.3f}] pp" if ci else ""
            print(f"{r['arm']:13} {r['metric']:23} {r['delta_pp']:+.3f} pp{interval}")
    print(f"Results | {folder}")
