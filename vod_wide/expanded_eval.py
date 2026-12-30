"""Official VoD L4 comparison on the same fault columns, independent of the active radius."""
from collections import Counter
import json

import numpy as np
import torch
from tqdm import tqdm

from aura_fog.experiment_b_eval import describe, ratios, NAMES
from aura_fog.radius_eval import safe_inference
from aura_fog.r2_metrics import require, write_csv
from vod_a import inputs
from vod_a.release import SEED, EVAL, fixed, read, sha, write
from vod_a.repair import additions
from .review import Arm, raw_radar, repaired_keys
from .expanded import RADIUS, MINIMUM, expand
from .narrow_eval import load_net

ARMS = ("saved_1.6","fixed_3.2","calibrated_3.2")


def compare(obs, target, ng, sites, reference, predictions):
    base, allowed, flags = describe(obs,target,ng,sites)
    eligible = inputs.gate_keys(sites)[allowed.numpy()]
    old = reference[allowed.numpy()]
    flags = flags.numpy()
    counts = {}
    for name,pred in zip(ARMS,predictions,strict=True):
        chosen = np.isin(eligible,pred,assume_unique=True)
        require(chosen.sum()==len(pred), "Duplicate, measured or off-gate prediction")
        c = dict(base)
        if name==ARMS[0]:
            require(not (chosen & ~old).any(), "Baseline outside original support")
            c.update(eligible=int(old.sum()), covered=int(flags[0,old].sum()),
                     covered_ng=int(flags[3,old].sum()), empty_gate=int(not old.any()))
        c.update({k:int(a[chosen].sum()) for k,a in zip(NAMES,flags)})
        c["extra_hit"] = int((chosen & ~old & flags[0]).sum())
        c["extra_fp"] = int((chosen & ~old & ~flags[0]).sum())
        counts[name] = c
    return counts


def metrics(c):
    r = ratios(c)
    require(r["input_fault_area_iou"] is not None, "No missing LiDAR in evaluation")
    r.update(fault_gain_pp=100*(r["fault_area_iou"]-r["input_fault_area_iou"]),
             scene_gain_pp=100*(r["scene_iou"]-r["input_scene_iou"]),
             positive_density=c["covered_ng"]/c["eligible"] if c["eligible"] else None,
             ng_gate_coverage=c["covered_ng"]/c["missing_ng"] if c["missing_ng"] else None)
    return r


def infer(arm, fid, model, threshold):
    scans, n = arm.scans, arm.sweeps
    transform = inputs.geometry(scans,fid)
    inv = np.linalg.inv(transform)
    radar = raw_radar(scans,fid,n,transform)
    require(np.isin(radar[:,6],np.arange(1-n,1)).all(), "Bad radar history "+fid)
    filtered = (inputs.raw.filter_and_crop(torch.from_numpy(radar),min_radar_voxels=MINIMUM).numpy()
                if len(radar)>=MINIMUM else radar[:0])
    obs, features = inputs.measurement(scans.scan(fid,EVAL[4]),inv,filtered,n)
    prob = inputs.predict(*arm.localizer,[features])[0]
    require(np.isfinite(prob).all(),"Nonfinite XGBoost output")
    sites,reference = expand(radar,inv,obs,prob,arm.cutoff,filtered_count=len(filtered),with_reference=True)
    row = inputs.select_sites(obs,sites,prob,arm.cutoff)
    row.update(frame_id=str(2*int(fid)),filtered_radar=torch.from_numpy(filtered))
    pred,_ = safe_inference([row],*model)
    fixed_keys = inputs.gate_keys(sites)[pred[0][1] & (pred[0][0]>=np.float32(.5))]
    points = additions(row,obs,*pred[0],threshold)
    return points, fixed_keys, obs, sites, reference, inv


@torch.no_grad()
def evaluate(vod, source, out, n, settings, digest):
    torch.manual_seed(SEED)
    arm = Arm(source,n,vod)
    root = out/"repairs"
    summary = read(out/"r2/results.json")
    path = out/"r2/best_fault_area.ckpt"
    model = load_net(path,settings,summary,digest,source/"prepared",torch.device("cuda"),radius=RADIUS)
    parts = [f"{i:05d}.npz" for i in range(0,len(arm.ids),48)]
    fixed(root/"policy.json",dict(r2=sha(path),experiment=digest,level=4,frames=sha(out/"ids.json"),
          threshold=summary["threshold"],original=sha(source/"repairs/policy.json"),
          original_parts=[sha(source/"repairs"/p) for p in parts],code=sha(__file__)))
    totals = {k:Counter() for k in ARMS}
    with tqdm(total=len(arm.ids),desc=f"VoD L4 3.2 m | radar {n}",unit="frame") as bar:
        for i,name in enumerate(parts):
            dest = root/name
            ids = arm.ids[48*i:48*i+48]
            if dest.exists():
                with np.load(dest,allow_pickle=False) as data:
                    details = json.loads(data["details"].item())
                    require(all(f+"_4" in data.files for f in ids),"Incomplete predictions")
                bar.update(len(ids))
            else:
                details,points = {},{}
                with np.load(source/"repairs"/name,allow_pickle=False) as original:
                    for fid in ids:
                        pred, fixed_keys, obs, sites, reference, inv = infer(arm,fid,model,summary["threshold"])
                        # Ground truth and earlier repairs are accessed only after inference.
                        target,ng = inputs.labels(arm.scans.scan(fid,"clear"),inv,fid)
                        key = fid+"_4"
                        detections = (repaired_keys(original[key]),fixed_keys,repaired_keys(pred))
                        details[fid] = compare(obs,target,ng,sites,reference,detections)
                        points[key] = pred
                        bar.update()
                inputs.save_npz(dest,details=json.dumps(details),**points)
            require(list(details)==ids,"Wrong validation frames")
            for c in details.values():
                for label in ARMS:
                    totals[label].update(c[label])
    report,rows = {},[]
    for label,cut in zip(ARMS,(arm.info["threshold"],.5,summary["threshold"])):
        c = totals[label]
        require(c["views"]==len(arm.ids),"Missing official validation frames")
        r = metrics(c)
        report[label] = r
        row = dict(sweeps=n,arm=label,threshold=cut,**{k:v for k,v in r.items() if k!="counts"},**c)
        rows.append(row)
        print(f"{label} @{cut:.3f} | fault-area IoU {r['input_fault_area_iou']:.3%} -> "
              f"{r['fault_area_iou']:.3%} ({r['fault_gain_pp']:+.3f} pp) | scene {r['scene_iou']:.3%} | "
              f"outside-fault FP {c['outside_fp']:,} | extra-region hits/FP {c['extra_hit']:,}/{c['extra_fp']:,}")
    print(f"Radar {n} | 3.2 m vs saved 1.6 m | fault-area change "
          f"{rows[-1]['fault_gain_pp']-rows[0]['fault_gain_pp']:+.3f} pp")
    write(out/"reconstruction.json",report)
    write_csv(out/"reconstruction.csv",rows)
