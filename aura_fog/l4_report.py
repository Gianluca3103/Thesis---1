"""Compare paired L4 views with fixed and validation-selected occupancy cutoffs."""
from collections import Counter, defaultdict
import csv
from pathlib import Path
import sys

import numpy as np
from tqdm import tqdm

from vod_fog.cache import _atomic, _json
from .experiment_b_eval import ratios
from .l4_pairs import HISTORIES, SEED
from .l4_train import L4Rows
from .r2_compare import read
from .r2_metrics import require, write_csv

POLICIES = ("fixed", "validation_selected")
BASE = ("missing","missing_ng","common_ng","scene_hit","scene_union","area_hit","area_union")


def validation_gates(root, fog):
    """Measure post-XGBoost geometric limits before either R2 sees a training batch."""
    path = root/"validation_gates.csv"
    if path.exists():
        print("Reusing validation gate report", path)
        return
    table = []
    for n in HISTORIES:
        rows = L4Rows(fog, root/f"radar{n}/prepared", "val")
        totals = Counter()
        for i in tqdm(range(len(rows)), desc=f"Check L4 radar{n} validation support", unit="view"):
            totals.update(rows[i]["labels"][0])
        require(totals["missing"] and totals["missing_ng"], "Expected L4 missing targets")
        for radius, prefix in ((1.6,"wide_"),(.8,"")):
            eligible = totals[prefix+"eligible"]
            hit = totals[prefix+"covered"]
            ng = totals[prefix+"covered_ng"]
            density = ng / eligible if eligible else 0.
            recall = hit / totals["missing"]
            print(f"Validation {n} sweeps {radius} m | eligible {eligible:,} | "
                  f"gate recall {recall:.2%} | non-ground density {density:.3%}")
            table.append(dict(sweeps=n, radius_m=radius, views=totals["views"], eligible=eligible,
                missing=totals["missing"], covered=hit, gate_recall=recall, ng_density=density,
                missing_ng=totals["missing_ng"], covered_ng=ng, ng_gate_recall=ng/totals["missing_ng"]))
        require(totals["eligible"]>0, f"All {n}-sweep validation gates closed")
    write_csv(path,table)
    print("Validation gate report", path)


def metrics(c):
    def div(x,y):
        return x/y if y else None
    d = ratios(c)
    fp = d["false_additions"]
    d.pop("counts")
    d.update(in_gate_iou=div(c["hit"], c["covered"]+fp),
             common_ng_iou=div(c["ng_hit"], c["common_ng"]+c["hit"]+fp-c["ng_hit"]),
             ng_density=div(c["covered_ng"],c["eligible"]),
             ng_gate_recall=div(c["covered_ng"],c["missing_ng"]),
             ng_recall_inside=div(c["ng_hit"],c["covered_ng"]),
             wide_gate_recall=div(c["wide_covered"],c["missing"]),
             wide_ng_gate_recall=div(c["wide_covered_ng"],c["missing_ng"]),
             wide_ng_density=div(c["wide_covered_ng"],c["wide_eligible"]))
    return d


def bootstrap(paired, draws=5000):
    """Resample whole test scenes. Each draw uses identical multiplicities in both arms."""
    scenes = sorted(paired[5])
    require(scenes == sorted(paired[20]) and len(scenes)>1, "Unpaired test scenes")
    rng = np.random.default_rng(SEED)
    sample = rng.multinomial(len(scenes), np.full(len(scenes),1/len(scenes)), size=draws)
    report = {}
    for key, num, den in (
        ("fault_area_iou", ("area_hit","hit"), ("area_union","inside_fp")),
        ("scene_iou", ("scene_hit","hit"), ("scene_union","inside_fp","outside_fp")),
        ("additions_iou", ("hit",), ("missing","inside_fp","outside_fp")),
        ("common_ng_iou", ("ng_hit",), ("common_ng","hit","inside_fp","outside_fp"))):
        values = []
        for n in HISTORIES:
            def totals(keys):
                return np.array([sum(paired[n][s][k] for k in keys) for s in scenes], dtype=float)
            hits, union = totals(num), totals(den)
            if key=="common_ng_iou":
                union -= hits
            top, bottom = sample@hits, sample@union
            values.append(np.divide(top,bottom,out=np.full(draws,np.nan),where=bottom>0))
        diff = 100*(values[1]-values[0])
        diff = diff[np.isfinite(diff)]
        report[key] = dict(valid_draws=len(diff), ci95_pp=np.quantile(diff,[.025,.975]).tolist()
                           if len(diff) else None)
    return report


def compare(root):
    views = read(root/"radar5/prepared/views.json")["test"]
    require(views==read(root/"radar20/prepared/views.json")["test"], "Unpaired cohort")
    scenes = {fid:scene for split,fid,scene,level in views if split=="test" and level==4}
    require(len(scenes)==len(views), "Invalid test cohort")
    rows, differences = [], {}
    records = {}
    for n in HISTORIES:
        out = root/f"radar{n}/models/spconv"
        result = read(out/"results.json")
        with (out/"test_views.csv").open(newline="", encoding="utf-8") as f:
            data = list(csv.DictReader(f))
        for policy in POLICIES:
            cut = .5 if policy=="fixed" else result["validation"]["best_grid"]["threshold"]
            cohort = {}
            totals = defaultdict(Counter)
            for record in data:
                if record["policy"] != policy:
                    continue
                fid, side = record["frame"], record["side"]
                require(record["level"]=="L4" and fid not in cohort and float(record["cutoff"])==cut
                        and side==("front","rear")[int(fid)%2], "Invalid paired evaluation")
                c = Counter({k:int(v) for k,v in record.items()
                             if k not in ("frame","side","level","policy","cutoff")})
                require(c["hit"]<=c["covered"]<=c["wide_covered"] and
                        c["ng_hit"]<=c["covered_ng"]<=c["common_ng"] and
                        c["eligible"]<=c["wide_eligible"], "Invalid gate counts")
                cohort[fid] = c
                totals["all"].update(c)
                totals[side].update(c)
            require(cohort.keys()==scenes.keys(), "Missing L4 test views")
            records[n,policy] = cohort
            for group in ("all","front","rear"):
                c = totals[group]
                rows.append(dict(sweeps=n, epoch=result["epoch"], policy=policy, threshold=cut,
                    xgb=result["xgb_cutoff"], group=group, **metrics(c), **dict(c)))
    for policy in POLICIES:
        paired = {n:defaultdict(Counter) for n in HISTORIES}
        for fid, scene in scenes.items():
            a,b = (records[n,policy][fid] for n in HISTORIES)
            require(all(a[k]==b[k] for k in BASE), f"Different targets at {fid}")
            paired[5][scene].update(a)
            paired[20][scene].update(b)
        intervals = bootstrap(paired)
        a,b = [r for r in rows if r["policy"]==policy and r["group"]=="all"]
        for key, d in intervals.items():
            d["delta_pp"] = 100*(b[key]-a[key]) if None not in (a[key],b[key]) else None
        differences[policy] = intervals
    write_csv(root/"comparison.csv", rows)
    _atomic(root/"comparison.json", _json(dict(test_scenes=len(set(scenes.values())),
        test_views=len(views), rows=rows, delta_20_minus_5=differences)))
    print("L4 test | 0.8 m gate | 1.6 m columns are geometry controls only")
    print("Stack  Group   Policy                Cut   Scene   Fault    Adds  GateNG CommonNG  Gate recall   NG density 0.8 / 1.6")
    for r in rows:
        def pct(k):
            return f"{r[k]:6.2%}" if r[k] is not None else "   n/a"
        print(f"{r['sweeps']:>5}  {r['group']:5}  {r['policy']:19} {r['threshold']:.3f}   " +
              "  ".join(pct(k) for k in ("scene_iou","fault_area_iou","additions_iou",
                    "in_gate_ng_iou","common_ng_iou","gate_recall","ng_density","wide_ng_density")))
    for name,d in differences.items():
        print(f"20 minus 5 | {name} | fault area IoU pp, paired scene bootstrap",d["fault_area_iou"])
    print("Report", root/"comparison.csv")


if __name__ == "__main__":
    if len(sys.argv)==3:
        validation_gates(Path(sys.argv[1]),Path(sys.argv[2]))
    else:
        compare(Path(sys.argv[1]))
