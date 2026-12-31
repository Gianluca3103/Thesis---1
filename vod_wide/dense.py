"""VoD beta 0.200, 1.6 m radar gate, +5 or +10 clean LiDAR supervision only."""
from collections import Counter, defaultdict
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from tqdm import tqdm

from aura_fog import experiment_b_eval
from aura_fog.localization import Fusion, keys
from aura_fog.r2_metrics import GRID, require, write_csv
from aura_fog.radius_eval import safe_inference
from vod_a import inputs, train
from vod_a.release import SEED, EVAL, Scans, fixed, read, sha, write
from vod_a.repair import additions
from . import future, point_metrics
from .narrow import verified_source, settings
from .narrow_eval import load_net
from .review import repaired_keys


def source_check(vod, source, out, sweeps):
    ready,split = verified_source(vod,source,out,sweeps)
    require((Path(ready["plan"]["reuse_from"])/"prepared").is_dir(),"Missing original clean and radar cache")
    files = read(source/"release.json")
    require(Path(files["_CVL_beta_0.200.zip"]).is_file(),"Missing original VoD L4 zip")
    return ready,split


def prepare(vod, old, root):
    corpora = [source_check(vod,old/f"radar{n}",root/f"radar{n}",n)[1] for n in (5,20)]
    require(corpora[0]==corpora[1],"Different training IDs between radar histories")
    future.build(vod,root/"targets",corpora[0],int(os.getenv("STACK_WORKERS","5")))


def setup(vod,source,out,root,n,h):
    ready,split = source_check(vod,source,out,n)
    targets = root/"targets"
    plan = read(targets/"ready.json")
    require(plan["sources"]==sha(targets/"sources.json") and plan["windows"]==sha(targets/"windows.csv")
            and read(targets/"sources.json")["train"]==sorted(f for f,_ in split["train"])
            and read(targets/"sources.json")["code"]==sha(future.__file__), "Mismatched target cache")
    fixed(out/"experiment.json",dict(source=str(source), ready=sha(source/"prepared/ready.json"),
          target_cache=sha(targets/"ready.json"), horizon=h, support=[6,1.6], radar_frames=n,
          validation="single", trainer=sha(train.__file__), evaluation=sha(experiment_b_eval.__file__),
          points=sha(point_metrics.__file__), experiment=sha(__file__)))
    return ready,split,sha(out/"experiment.json")


def fit(vod,source,out,root,n,h):
    ready,split,digest = setup(vod,source,out,root,n,h)
    scans = Scans(vod,read(source/"release.json"))
    allowed = {f for f,_ in split["val"]}-set(ready["unsupported"])
    def geometry(epoch):
        return point_metrics.Validation(out/"geometry"/f"inner_{epoch}.csv",scans,allowed)
    train.main(SimpleNamespace(work=source,cache=source/"prepared",out=out/"r2",
        settings=settings(source),workers=int(os.getenv("TRAIN_WORKERS","2")),
        sites=int(os.getenv("SITE_BUDGET","90000")),val_batch=1,
        extra_targets=future.ExtraTargets(root/"targets",h),target_digest=digest,geometry=geometry))
    log = []
    for item in read(out/"r2/history.json"):
        v = item["val"]
        row = dict(epoch=item["epoch"],train_loss=item["train"]["total_loss"],
                   val_loss=v["total_loss"],val_x0_mse=v["x0_mse"],val_wbce=v["wbce"],
                   fault_area_iou=v["fixed"]["fault_area_iou"],scene_iou=v["fixed"]["scene_iou"])
        for region in point_metrics.REGIONS:
            m = next((p for p in v.get("point_metrics_at_0p5",[])
                      if p["region"]==region and p["policy"]=="fixed"),{})
            for field in point_metrics.FIELDS:
                row[f"{region}_{field}"] = m.get(field)
        log.append(row)
    write_csv(out/"epochs.csv",log)


def predict(scans, fid, n, localizer, cutoff, model, threshold, *, return_active=False):
    # No extra targets, clean scans, poses or labels participate in inference.
    t = inputs.geometry(scans,fid)
    radar,sites = inputs.support(scans,fid,t,n)
    observed,x = inputs.measurement(scans.scan(fid,EVAL[4]),np.linalg.inv(t),radar,n)
    p = inputs.predict(*localizer,[x])[0]
    require(np.isfinite(p).all(),"Non-finite XGBoost output")
    row = inputs.select_sites(observed,sites,p,cutoff)
    row.update(frame_id=str(2*int(fid)),filtered_radar=torch.from_numpy(radar))
    predictions,_ = safe_inference([row],*model)
    result = tuple(additions(row,observed,*predictions[0],cut) for cut in (.5,threshold))
    if return_active:
        return (*result, inputs.gate_keys(row["fine_zyx"].numpy()))
    return result


def exact(clean, measured, variants):
    target = np.unique(keys(clean))
    observed = np.unique(keys(measured))
    lost = np.setdiff1d(target,observed,assume_unique=True)
    area = GRID.count(lost)>0
    def inside(k):
        return int(area[GRID.tile(k)].sum())
    base = dict(scene_union=len(observed)+len(lost),scene_hit=len(target)-len(lost),
                area_union=inside(observed)+len(lost),area_hit=inside(target)-len(lost))
    counts = {"measured":Counter(base)}
    for name,points in variants.items():
        new = repaired_keys(points)
        require(not np.isin(new,observed).any(),"Addition overlaps measured LiDAR")
        hits = int(np.isin(new,lost,assume_unique=True).sum())
        counts[name] = Counter(scene_union=base["scene_union"]+len(new)-hits,
                               scene_hit=base["scene_hit"]+hits,area_hit=base["area_hit"]+hits,
                               area_union=base["area_union"]+inside(new)-hits,
                               outside_fp=len(new)-inside(new))
    return counts


def score(scans,ids,parts,report,baseline=None):
    """Report the best EMA on untouched official validation. All thresholds are frozen."""
    totals = defaultdict(Counter)
    for start in tqdm(range(0,len(ids),48),desc="Official single-scan geometry",unit="part"):
        name = f"{start:05d}.npz"
        old = {}
        if baseline:
            with np.load(baseline/name,allow_pickle=False) as data:
                old = {f:data[f+"_4"] for f in ids[start:start+48]}
        with np.load(parts/name,allow_pickle=False) as data:
            for fid in ids[start:start+48]:
                inv = np.linalg.inv(inputs.geometry(scans,fid))
                clean = inputs.region(scans.scan(fid,"clear"),inv)[:,:3]
                measured = inputs.region(scans.scan(fid,EVAL[4]),inv)[:,:3]
                variants = dict(fixed=data[fid+"_fixed"],calibrated=data[fid+"_4"])
                if old:
                    variants["single_calibrated"] = old[fid]
                for label,c in exact(clean,measured,variants).items():
                    totals[label].update(c)
                report.add(fid,clean,measured,variants)
    rows = report.finish(len(ids))
    for row in rows:
        c = totals[row["policy"]]
        row.update(fault_area_iou=c["area_hit"]/c["area_union"],scene_iou=c["scene_hit"]/c["scene_union"],
                   outside_fp=c["outside_fp"])
    return rows


@torch.no_grad()
def evaluate(vod,source,out,root,n,h):
    ready,_,digest = setup(vod,source,out,root,n,h)
    ids = read(out/"ids.json")["val"]
    scans = Scans(vod,read(source/"release.json"))
    summary = read(out/"r2/results.json")
    path = out/"r2/best_fault_area.ckpt"
    parts = out/"repairs"
    fixed(parts/"policy.json",dict(r2=sha(path),experiment=digest,frames=sha(out/"ids.json"),
          level=4,threshold=summary["threshold"],epoch=summary["epoch"]))
    if (out/"official.json").exists():
        print("Already scored",out)
        return
    torch.manual_seed(SEED)
    localizer = Fusion.load(source/"prepared")
    localizer[1].booster.set_param({"nthread":1})
    model = load_net(path,settings(source),summary,digest,source/"prepared",torch.device("cuda"),
                     radius=1.6,digest_key="future_supervision")
    names = [f"{i:05d}.npz" for i in range(0,len(ids),48)]
    with tqdm(total=len(ids),desc=f"Official L4 radar{n} +{h}",unit="frame") as bar:
        for i,name in enumerate(names):
            current = ids[48*i:48*i+48]
            if not (parts/name).exists():
                result = {}
                for fid in current:
                    result[fid+"_fixed"],result[fid+"_4"] = predict(
                        scans,fid,n,localizer,ready["cutoff"],model,summary["threshold"])
                    bar.update()
                inputs.save_npz(parts/name,**result)
            else:
                bar.update(len(current))
    baseline = source/"repairs"
    cuts = {"fixed":.5,"calibrated":summary["threshold"],"measured":None}
    epochs = {"fixed":summary["epoch"],"calibrated":summary["epoch"],"measured":None}
    if (baseline/"policy.json").exists() and all((baseline/name).is_file() for name in names):
        policy = read(baseline/"policy.json")
        original = read(source/"r2/results.json")
        require(policy["ready"]==sha(source/"prepared/ready.json") and
                policy["threshold"]==original["threshold"] and
                policy["frames"]==sha(source/"ids.json"),"Unmatched saved baseline")
        cuts["single_calibrated"] = policy["threshold"]
        epochs["single_calibrated"] = original["epoch"]
    else:
        print("Original single-target predictions unavailable, reporting measured baseline only")
        baseline = None
    rows = score(scans,ids,parts,point_metrics.Report(out/"geometry/official.csv"),baseline)
    baseline_iou = next(r["fault_area_iou"] for r in rows if r["policy"]=="measured")
    for row in rows:
        depth = h if row["policy"] in ("fixed","calibrated") else 0
        row.update(radar_sweeps=n,training_future=depth,selected_epoch=epochs[row["policy"]],
                   threshold=cuts[row["policy"]],fault_gain_pp=100*(row["fault_area_iou"]-baseline_iou))
    write_csv(out/"official.csv",rows)
    write(out/"official.json",rows)


def results(root):
    rows = []
    seen = set()
    for n in (5,20):
        for h in future.HORIZONS:
            path = root/f"radar{n}/future{h}/official.json"
            if path.exists():
                for row in read(path):
                    key = (n,row["training_future"],row["policy"],row["region"])
                    if key not in seen:
                        rows.append(row)
                        seen.add(key)
    if not rows:
        return
    write_csv(root/"comparison.csv",rows)
    print("Official VoD L4 | single-scan references, 1.6 m | fault-area geometry")
    for r in rows:
        if r["region"]=="fault":
            print(f"Radar {r['radar_sweeps']:2d} +{r['training_future']:2d} | {r['policy']:17s} | "
                  f"fault IoU {r['fault_area_iou']:.2%} ({r['fault_gain_pp']:+.2f} pp) | {point_metrics.line(r)}")
    print("Results",root/"comparison.csv")


def main():
    torch.set_num_threads(1)
    vod,old,root = (Path(os.environ[k]) for k in ("VOD","L4_SOURCE","DENSE"))
    phase = sys.argv[1]
    if phase=="prepare":
        prepare(vod,old,root)
    elif phase=="report":
        results(root)
    else:
        n,h = map(int,sys.argv[2:])
        require(n in (5,20) and h in future.HORIZONS,"Invalid radar or LiDAR history")
        action = {"train":fit,"evaluate":evaluate}[phase]
        action(vod,old/f"radar{n}",root/f"radar{n}/future{h}",root,n,h)


if __name__=="__main__":
    main()
