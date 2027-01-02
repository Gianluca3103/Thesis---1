"""Evaluate the original, clipped and refitted predictions on identical official VoD L4 frames."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from HDD_Model.train import build_spconv
from aura_fog.experiment_b_eval import describe, ratios, NAMES
from aura_fog.radius_eval import safe_inference
from aura_fog.radius_model import FaultInputs, ProbabilityR2
from aura_fog.r2_metrics import require, write_csv
from vod_a import inputs
from vod_a.release import SEED, EVAL, fixed, read, sha, write
from vod_a.repair import additions
from .review import Arm, raw_radar, repaired_keys
from .narrow import RADIUS, narrow_mask, restrict

ARMS = ("original_1.6", "clipped_0.8", "retrained_0.8")


def compare(obs, target, ng, wide, keep, original, new):
    # Score the additions against the same missing set, as well as each own gate.
    base, allowed, flags = describe(obs, target, ng, wide)
    valid = allowed.numpy()
    eligible = inputs.gate_keys(wide)[valid]
    narrow = keep[valid]
    flags = flags.numpy()
    before = np.isin(eligible, original, assume_unique=True)
    after = np.isin(eligible, new, assume_unique=True)
    require(before.sum()==len(original) and after.sum()==len(new) and not (after & ~narrow).any(),
            "Addition outside its gate or on measured occupancy")
    counts = {}
    for i, selected in enumerate((before, before & narrow, after)):
        c = dict(base, reference_ng=base["covered_ng"])
        if i:
            c.update(eligible=int(narrow.sum()), covered=int(flags[0,narrow].sum()),
                     covered_ng=int(flags[3,narrow].sum()), empty_gate=int(not narrow.any()))
        c.update({name:int(values[selected].sum()) for name,values in zip(NAMES,flags)})
        counts[ARMS[i]] = c
    return counts


def metrics(c):
    def div(x,y):
        return x/y if y else None
    r = ratios(c)
    num = c["ng_hit"]
    added = c["hit"] + r["false_additions"]
    r.update(positive_density=div(c["covered_ng"],c["eligible"]),
             ng_gate_coverage=div(c["covered_ng"],c["missing_ng"]),
             precision_ng=div(num,added), recall_in_gate_ng=div(num,c["covered_ng"]),
             reference_1p6_ng_iou=div(num,c["reference_ng"]+added-num),
             in_gate_iou=div(c["hit"],c["covered"]+r["false_additions"]))
    return r


def load_net(path, settings, summary, digest, cache, device, *, radius=RADIUS,
             digest_key="restriction"):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    spec = saved["identity"]["training"]
    require(saved["epoch"]==summary["epoch"] and saved["weights"]=="ema"
            and spec["radius_m"]==radius and spec[digest_key]==digest
            and spec["gate_plan"]==sha(cache/"ready.json"), "Wrong R2 or gate")
    decoder,cond,base,opt,alpha,identity = build_spconv(settings,device)
    for k in ("lidar_checkpoint_sha256","faulty_lidar_checkpoint_sha256","radar_checkpoint_sha256"):
        require(identity[k]==saved["identity"][k],"Different encoder "+k)
    require(identity["training"]["scene_sha256"]==spec["scene_sha256"], "Different scene encoder")
    net = ProbabilityR2(base)
    if "intensity" in spec:
        from .intensity import attach
        attach(net, spec["intensity"], device)
    if spec.get("point_offset_weight", 0):
        from .loss_trials import attach
        attach(net, device)
    net.load_state_dict(saved["model"],strict=True)
    return net.eval(), decoder.eval(), FaultInputs(cond.eval(),batched=True), alpha, opt, device, False


def infer(arm, fid, model, threshold):
    scans, n = arm.scans, arm.sweeps
    t = inputs.geometry(scans, fid)
    inv = np.linalg.inv(t)
    radar, sites = inputs.support(scans, fid, t, n)
    obs, features = inputs.measurement(scans.scan(fid, EVAL[4]), inv, radar, n)
    p = inputs.predict(*arm.localizer, [features])[0]
    require(np.isfinite(p).all(),"Nonfinite XGBoost probabilities")
    row = inputs.select_sites(obs, sites, p, arm.cutoff)
    wide = row["fine_zyx"].numpy()
    keep = narrow_mask(raw_radar(scans,fid,n,t),wide)
    restrict(row, keep)
    row.update(frame_id=str(2*int(fid)), filtered_radar=torch.from_numpy(radar))
    pred, _ = safe_inference([row], *model)
    points = additions(row, obs, *pred[0], threshold)
    return points, obs, wide, keep, inv


@torch.no_grad()
def evaluate(vod, source, out, n, settings, digest):
    torch.manual_seed(SEED)
    arm = Arm(source,n,vod)
    root = out/"repairs"
    summary = read(out/"r2/results.json")
    path = out/"r2/best_fault_area.ckpt"
    model = load_net(path, settings, summary, digest, source/"prepared", torch.device("cuda"))
    parts = [f"{i:05d}.npz" for i in range(0,len(arm.ids),48)]
    fixed(root/"policy.json",dict(r2=sha(path), experiment=digest, level=4, frames=sha(out/"ids.json"),
          threshold=summary["threshold"], original=sha(source/"repairs/policy.json"),
          original_parts=[sha(source/"repairs"/p) for p in parts], code=sha(__file__)))
    control = out/"clipped"
    for file in ("ids.json","release.json"):
        fixed(control/file,read(out/file))
    fixed(control/"repairs/policy.json",dict(parent=sha(root/"policy.json"), control="clip only"))
    totals = {k:Counter() for k in ARMS}
    with tqdm(total=len(arm.ids), desc=f"VoD L4 | radar {n}", unit="frame") as bar:
        for i, name in enumerate(parts):
            dest = root/name
            ids = arm.ids[48*i:48*i+48]
            clip = control/"repairs"/name
            if dest.exists() and clip.exists():
                with np.load(dest, allow_pickle=False) as data:
                    details = json.loads(data["details"].item())
                    require(all(f+"_4" in data.files for f in ids),"Incomplete predictions")
                bar.update(len(ids))
            else:
                details, points, clipped = {}, {}, {}
                with np.load(source/"repairs"/name,allow_pickle=False) as original:
                    for fid in ids:
                        pred, obs, wide, keep, inv = infer(arm, fid, model, summary["threshold"])
                        # Clean targets and previous predictions are used only after inference.
                        target, ng = inputs.labels(arm.scans.scan(fid,"clear"),inv,fid)
                        key = fid+"_4"
                        old_points = original[key]
                        old_keys = repaired_keys(old_points)
                        details[fid] = compare(obs,target,ng,wide,keep,old_keys,repaired_keys(pred))
                        clipped[key] = old_points[np.isin(old_keys,inputs.gate_keys(wide[keep]),assume_unique=True)]
                        points[key] = pred
                        bar.update()
                inputs.save_npz(clip, **clipped)
                inputs.save_npz(dest, details=json.dumps(details), **points)
            require(list(details)==ids, "Wrong validation frames")
            for c in details.values():
                for label in ARMS:
                    totals[label].update(c[label])
    report, rows = {}, []
    for label,c in totals.items():
        require(c["views"]==len(arm.ids), "Missing validation rows")
        r = metrics(c)
        report[label] = r
        row = dict(sweeps=n, arm=label, threshold=arm.info["threshold"] if label!=ARMS[2]
                   else summary["threshold"], **{k:v for k,v in r.items() if k!="counts"}, **c)
        rows.append(row)
        print(label, "|", " | ".join(f"{key} {r[key]:.2%}" if r[key] is not None else f"{key} n/a"
              for key in ("positive_density","ng_gate_coverage","in_gate_ng_iou",
                          "reference_1p6_ng_iou","additions_iou","fault_area_iou","scene_iou")))
    write(out/"reconstruction.json",report)
    write_csv(out/"reconstruction.csv",rows)
