"""Exact pooled fog metrics. The evaluation mask is never passed to R2."""
from collections import Counter, defaultdict

import numpy as np
import torch
from tqdm import tqdm

from .r2_compare import gate_keys
from .r2_metrics import GRID, mask, require, write_csv
from .radius_eval import CUT_GRID, safe_inference


def describe(observed, clean, non_ground, sites):
    """Retain measured echoes in both the input and reconstruction unions."""
    before, target, ng = map(mask, (observed, clean, non_ground))
    lost = target & ~before
    missing = np.flatnonzero(lost)
    area = GRID.count(missing) > 0
    common = observed[target[observed]]
    selected = gate_keys(sites)
    allowed = ~before[selected]
    eligible = selected[allowed]
    hit = lost[eligible]
    inside = area[GRID.tile(eligible)]
    fixed = dict(views=1, missing=len(missing), eligible=len(eligible), covered=int(hit.sum()),
                 missing_ng=int(ng[missing].sum()), covered_ng=int((hit & ng[eligible]).sum()),
                 empty_gate=int(not len(eligible)),
                 scene_hit=len(common), scene_union=len(observed)+len(missing),
                 area_hit=int(area[GRID.tile(common)].sum()),
                 area_union=int(area[GRID.tile(observed)].sum())+len(missing))
    flags = np.stack((hit, inside & ~hit, ~inside, hit & ng[eligible]))
    return fixed, torch.from_numpy(allowed), torch.from_numpy(flags)


NAMES = ("hit", "inside_fp", "outside_fp", "ng_hit")


def ratios(c):
    def div(x, y):
        return x/y if y else None
    tp = c["hit"]
    fp = c["inside_fp"] + c["outside_fp"]
    return dict(input_scene_iou=div(c["scene_hit"], c["scene_union"]),
                scene_iou=div(c["scene_hit"]+tp, c["scene_union"]+fp),
                input_fault_area_iou=div(c["area_hit"], c["area_union"]),
                fault_area_iou=div(c["area_hit"]+tp, c["area_union"]+c["inside_fp"]),
                additions_iou=div(tp, c["missing"]+fp), precision=div(tp, tp+fp),
                in_gate_ng_iou=div(c["ng_hit"], c.get("covered_ng",0)+tp+fp-c["ng_hit"]),
                recall=div(tp, c["missing"]), non_ground_recall=div(c["ng_hit"], c["missing_ng"]),
                gate_recall=div(c["covered"], c["missing"]), false_additions=fp, counts=dict(c))


def calibrate(hist, totals):
    require(totals["area_union"] > 0, "Validation contains no damaged columns")
    cumulative = np.cumsum(hist[:, ::-1], axis=1)[:, ::-1]
    iou = (totals["area_hit"]+cumulative[0])/(totals["area_union"]+cumulative[1])
    best = np.flatnonzero(iou[1:] == iou[1:].max())+1
    return int(best[np.argmin(abs(best-500))])


def evaluate(loader, net, decoder, fast, alpha, opt, device, *, sweep=False, selected=None, out=None,
             point_metrics=None):
    split = loader.dataset.split
    require(not sweep or split == "val", "Calibration is validation only")
    cuts = {"fixed":500}
    if selected is not None:
        cuts["validation_selected"] = selected
    net.eval()
    totals = {k:defaultdict(Counter) for k in cuts}
    details = []
    loss = np.zeros(4)
    offset_sum, offset_n = 0., 0
    intensity_sum, intensity_abs, intensity_n = 0., 0., 0
    hist = np.zeros((len(NAMES), 1001), np.int64)
    for rows in tqdm(loader, desc=getattr(loader.dataset,"label","Fog B")+" EMA "+split, unit="batch"):
        # A five-sweep view can have no radar at all. Score it as unchanged
        # without sending an empty cloud to the radar encoder.
        active = [r for r in rows if "fine_zyx" not in r or len(r["fine_zyx"])]
        if active:
            pred, batch_loss = safe_inference(active, net, decoder, fast, alpha, opt, device, split=="val")
        else:
            pred, batch_loss = [], (0.,0.,0,0)
        by_frame = {r["frame_id"]:v for r,v in zip(active,pred,strict=True)}
        predictions = [by_frame.get(r["frame_id"], (np.empty(0,"f4"),np.empty(0,bool))) for r in rows]
        loss += batch_loss
        for row, (p, allowed) in zip(rows, predictions):
            value, count = row.get("offset_stats", (0., 0))
            offset_sum += value
            offset_n += count
            smooth, absolute, n = row.get("intensity_stats", (0.,0.,0))
            intensity_sum += smooth
            intensity_abs += absolute
            intensity_n += n
            fixed, valid, flags = row["labels"]
            require(np.array_equal(allowed, valid.numpy()), "Measured-site mask differs from cache")
            flags = flags.numpy()
            bins = np.searchsorted(CUT_GRID, p[allowed], side="right")-1
            if point_metrics is not None:
                # This observer receives the final predictions, never the network or optimizer.
                idx = row["fine_zyx"].numpy()[allowed][bins >= cuts["fixed"]]
                ids = gate_keys(idx)
                if "predicted_offsets" in row:
                    from vod_wide.loss_trials import place
                    delta = row["predicted_offsets"][allowed][bins >= cuts["fixed"]]
                    point_metrics.observe(row["frame_id"], ids, place(ids, delta))
                else:
                    point_metrics.observe(row["frame_id"], ids)
            if sweep:
                for i, a in enumerate(flags):
                    hist[i] += np.bincount(bins[a], minlength=1001)
            level = "L"+str(row["level"])
            side = ("front","rear")[int(row["frame_id"])%2]
            for name, cut in cuts.items():
                chosen = bins >= cut
                counts = {**fixed, **{k:int(a[chosen].sum()) for k,a in zip(NAMES, flags)}}
                for key in ("all", level, side):
                    totals[name][key].update(counts)
                if out is not None:
                    details.append(dict(frame=row["frame_id"], side=side, level=level,
                                        policy=name, cutoff=cut/1000, **counts))
    summary = {}
    for name, cut in cuts.items():
        pooled = totals[name].pop("all")
        require(pooled["views"] == len(loader.dataset), "Incomplete evaluation split")
        summary[name] = dict(threshold=cut/1000, **ratios(pooled),
                             groups={k:ratios(c) for k,c in sorted(totals[name].items())})
    if loss[2]:
        summary.update(x0_mse=float(loss[0]/loss[2]), wbce=float(loss[1]/max(loss[3], 1)))
    if isinstance(getattr(net, "intensity_head", None), torch.nn.Module) and split == "val":
        require(intensity_n > 0, "No positive intensity labels on validation")
        summary.update(intensity_loss=intensity_sum/intensity_n,
                       intensity_mae=intensity_abs/intensity_n, intensity_voxels=intensity_n)
    if isinstance(getattr(net, "point_offset_head", None), torch.nn.Module) and split == "val":
        require(offset_n > 0, "No positive centroid labels on validation")
        summary.update(point_offset_loss=offset_sum/offset_n, offset_voxels=offset_n//3)
    if sweep:
        stats = summary["fixed"]["counts"].copy()
        idx = calibrate(hist, stats)
        stats.update({k:int(a[idx:].sum()) for k,a in zip(NAMES, hist)})
        summary["best_grid"] = dict(threshold=idx/1000, **ratios(stats))
    if out is not None:
        write_csv(out/(split+"_views.csv"), details)
    if point_metrics is not None:
        summary["point_metrics_at_0p5"] = point_metrics.finish(len(loader.dataset))
    return summary


def report(split, policy, result):
    def fmt(x):
        return "n/a" if x is None else f"{x:.3%}"
    print(f"{split} {policy} @{result['threshold']:.3f} | scene and fault area before -> after")
    for group, r in [("all",result), *result["groups"].items()]:
        print(f"  {group:5s} {r['counts']['views']:5d} | scene {fmt(r['input_scene_iou'])} -> "
              f"{fmt(r['scene_iou'])} | fault {fmt(r['input_fault_area_iou'])} -> "
              f"{fmt(r['fault_area_iou'])} | false additions {r['false_additions']:,}")
