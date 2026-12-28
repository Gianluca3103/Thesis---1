"""Exact 3D scores on a fixed, injector-defined evaluation region."""
from collections import Counter, defaultdict

import numpy as np
import torch

from models.radar_lidar_stage2.fault_region import footprint_mask
from .r2_metrics import GRID, TOTAL, RATIOS, mask, require, write_csv
from vod_fog.cache import _atomic, _json

INPUT, KNOWN = "faulty_input", "R2_known_FOV"
LEARNED = ("R2_XGB_iou", "R2_XGB_healthy_1pct")
ARMS = (INPUT, KNOWN, *LEARNED)
XY = torch.arange(160 * 160)
ZERO = torch.zeros_like(XY)
COLUMNS = torch.stack([ZERO, ZERO, XY % 160, XY // 160], dim=1)
VOXEL_TILE = GRID.tile(np.arange(TOTAL, dtype=np.int32))
METRICS = dict(RATIOS, shared_gate_iou=("shared_gate_hit", "shared_gate_union"),
               tile_iou=("tile_tp", "tile_union"), tile_recall=("tile_tp", "damaged_tiles"),
               healthy_activation=("healthy_fp", "intact_tiles"),
               voxel_coverage=("localized", "missing"))


def area_mask(region):
    # Same conservative voxel intersection rule as the synthetic injector.
    return footprint_mask(COLUMNS, region).numpy()


def score(observed, clean, missing, non_ground, columns, full_gate, predictions, flags):
    """The same damaged sector, lost voxels and oracle gate score every arm."""
    before, target, lost, ng, support = map(mask, (observed, clean, missing, non_ground, full_gate))
    require(np.array_equal(before | lost, target) and not (before & lost).any()
            and not (ng & ~target).any(), "Inconsistent FOV targets")
    require(set(predictions) == set(ARMS) and set(flags) == set(LEARNED), "Incomplete FOV comparison")
    require(not len(predictions[INPUT][0]), "Input control cannot reconstruct")
    area = np.repeat(columns, 16)
    # A ray on a rounding boundary can land in the adjacent cell. Count every lost voxel.
    area[missing] = True
    in_area = int(area[observed].sum())
    common = mask(predictions[KNOWN][0])
    common_target = common & ng & lost
    n_common = int(common_target.sum())
    damaged = GRID.count(missing) > 0
    intact = ~damaged & (GRID.count(clean) > 0)
    out = {}
    for arm in ARMS:
        eligible, added = predictions[arm]
        valid, new = mask(eligible), mask(added)
        require(not (before & valid).any() and not (new & ~valid).any() and support[eligible].all(),
                "Cannot edit a measurement or add outside radar support")
        tp = int(lost[added].sum())
        fp = len(added) - tp
        outside = int((~area[added]).sum())
        inside_fp = fp - outside
        shared_hit = int(common_target[added].sum())
        out[arm] = dict(
            views=1, eligible=len(eligible), eligible_missing=int(lost[eligible].sum()),
            missing=len(missing), missing_non_ground=int(ng[missing].sum()),
            added=len(added), recovered=tp, recovered_non_ground=int(ng[added].sum()),
            false_additions=fp, outside_fault_fp=outside, views_with_outside_fp=int(outside > 0),
            shared_gate_hit=shared_hit, shared_gate_union=n_common+int(common[added].sum())-shared_hit,
            scene_hit=len(observed)+tp, scene_union=len(clean)+fp,
            area_hit=in_area+tp, area_union=in_area+len(missing)+inside_fp,
            area_add_union=len(missing)+inside_fp, add_union=len(missing)+fp)
        if arm in flags:
            chosen = flags[arm]
            require(np.array_equal(valid, support & ~before & chosen[VOXEL_TILE]),
                    "Expected the predicted tile mask intersected with radar support")
            out[arm].update(tile_tp=int((chosen & damaged).sum()), tile_union=int((chosen | damaged).sum()),
                            damaged_tiles=int(damaged.sum()), healthy_fp=int((chosen & intact).sum()),
                            intact_tiles=int(intact.sum()), localized=int(chosen[GRID.tile(missing)].sum()))
    return out


def pooled(counts):
    return {**counts, **{k: counts[a]/counts[b] if a in counts and counts.get(b) else None
                         for k, (a, b) in METRICS.items()}}


def aggregate(records):
    totals = defaultdict(Counter)
    for r in records:
        for arm, counts in r["arms"].items():
            for side in ("all", r["side"]):
                for fault in ("all", r["fault"]):
                    totals[side, fault, arm].update(counts)
    return [dict(side=s, fault=f, arm=a, **pooled(c)) for (s, f, a), c in totals.items()]


def paired(records):
    groups = defaultdict(lambda: defaultdict(Counter))
    for row in records:
        for arm, counts in row["arms"].items():
            groups[row["scene"]][arm].update(counts)
    n = len(groups)
    draws = np.random.default_rng(42).multinomial(n, np.full(n, 1/n), size=2000)
    results = []
    for metric in ("scene_iou", "fault_area_iou", "all_additions_iou", "shared_gate_iou"):
        num, den = METRICS[metric]
        scores = {}
        for arm in (KNOWN, *LEARNED):
            stats = np.asarray([[s[arm][num], s[arm][den]] for s in groups.values()], float)
            a, b = (draws @ stats).T
            scores[arm] = (stats[:, 0].sum()/stats[:, 1].sum() if stats[:, 1].sum() else None,
                           np.divide(a, b, where=b > 0, out=np.full_like(b, np.nan)))
        ref, base = scores[KNOWN]
        for arm in LEARNED:
            point, samples = scores[arm]
            if ref is None or point is None:
                continue
            delta = 100*(samples-base)
            ci = np.nanpercentile(delta, [2.5, 97.5]).tolist() if n > 1 and np.isfinite(delta).any() else None
            results.append(dict(metric=metric, arm=arm, delta_pp=100*float(point-ref), ci95_pp=ci))
    return results


def finish(out, identity, records):
    rows = aggregate(records)
    deltas = paired(records)
    flat = [{**{k:v for k,v in r.items() if k != "arms"}, "arm":arm, **pooled(counts)}
            for r in records for arm, counts in r["arms"].items()]
    for path, data in (("summary.csv", rows), ("per_view.csv", flat)):
        fields = list(dict.fromkeys(k for r in data for k in r))
        write_csv(out/path, [{key: r.get(key) for key in fields} for r in data])
    report = dict(settings=identity, summary=rows, paired_vs_known=deltas,
                  definitions=dict(
                      scene_iou="Measured union additions vs full clean occupancy on the cached view",
                      fault_area_iou="Same score in original injector sector including boundary cells and all losses",
                      fault_additions_iou="Additions inside that sector vs all missing voxels",
                      all_additions_iou="All additions vs all missing voxels, including outside false positives",
                      shared_gate_iou="Missing non-ground target and additions within the fixed known R2 gate",
                      outside_fault_fp="New erroneous voxels outside the true sector",
                      healthy_activation="Fraction of intact nonempty tiles flagged before radar gating",
                      voxel_coverage="Fraction of lost voxels in flagged tiles before radar gating",
                      gate_recall="Fraction of lost voxels in the selected radar gate",
                      tile_iou="2 m BEV tiles with at least one lost voxel vs predicted tiles",
                      paired_vs_known="XGB minus known FOV in percentage points, 2000 paired scene resamples"))
    _atomic(out/"results.json", _json(report))
    def pct(x):
        return f"{x:.2%}" if x is not None else "n/a"
    print("Exact 3D voxel IoU | all views pooled")
    print("Arm                     Scene     Fault  All adds  Known gate  Outside FP")
    overall = {r["arm"]:r for r in rows if r["side"] == r["fault"] == "all"}
    for name in ARMS:
        r = overall[name]
        print(f"{name:22} {pct(r['scene_iou']):>7} {pct(r['fault_area_iou']):>9} "
              f"{pct(r['all_additions_iou']):>9} {pct(r['shared_gate_iou']):>11} {r['outside_fault_fp']:>11,}")
    for arm in LEARNED:
        r = overall[arm]
        print(f"{arm} | tile IoU {pct(r['tile_iou'])} | intact tiles flagged {pct(r['healthy_activation'])} "
              f"| missing voxels covered before/after radar {pct(r['voxel_coverage'])}/{pct(r['gate_recall'])}")
    for d in deltas:
        if d["metric"] in ("scene_iou", "fault_area_iou"):
            ci = d["ci95_pp"]
            interval = f" [95% CI {ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else ""
            print(f"{d['arm']} minus known | {d['metric']} {d['delta_pp']:+.3f} pp{interval}")
    print(f"Results including front/rear and 30/40/50% breakdown in {out}")
