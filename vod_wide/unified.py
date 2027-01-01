"""VoD L4 radar5 single-scan R2, supervised on all clean occupancy."""
from collections import Counter, defaultdict
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from tqdm import tqdm

from aura_fog.localization import Fusion, keys
from aura_fog.r2_metrics import GRID, TOTAL, require, write_csv
from vod_a import inputs, train
from vod_a.release import SEED, EVAL, Scans, fixed, read, sha, write
from . import dense, point_metrics as pm
from .l4dr_all import single_meta
from .narrow import settings
from .narrow_eval import load_net
from .review import repaired_keys


def setup(vod, source, out):
    ready, split = dense.source_check(vod, source, out, 5)
    baseline = single_meta(source,5,vod)
    require(baseline["epoch"] == 26 and EVAL[4]=="0.200","Expected radar5 +0 epoch 26 on L4")
    variant = os.getenv("VOD_LOSS_TRIAL")
    extra = {}
    if variant:
        from . import loss_trials
        extra = dict(loss_variant=variant, loss_weights=list(loss_trials.VARIANTS[variant]),
                     loss_code=sha(loss_trials.__file__))
    fixed(out/"experiment.json", dict(source=str(source), baseline=baseline, **extra,
          gate=sha(source/"prepared/ready.json"), support=[6,1.6], radar_frames=5,
          supervision="full_clean_single_scan", train=sha(train.__file__), code=sha(__file__),
          points=sha(pm.__file__), inference=sha(dense.__file__)))
    return ready,split,sha(out/"experiment.json")


def preflight(source, out, split, ready):
    # Keep exactly the same fit/tuning population as B, including its plane-fit exclusions.
    parent = Path(ready["plan"]["reuse_from"])
    skip = set(ready["unsupported"])
    for part in ("train","val"):
        rows = [fid for fid,level in split[part] if fid not in skip]
        for fid in rows:
            for folder in (source,parent):
                p = folder/"prepared"/(fid+".npz")
                require(p.is_file(),f"Missing original VoD cache {p}")
        print(f"{part}: {len(rows)} unchanged R2 examples")
    data = train.FogRows(source/"prepared","val",include_ground=True)
    stats = Counter()
    for row in tqdm(data,desc="Inner validation gate coverage"):
        stats.update(row["labels"][0])
    ground = stats["missing"]-stats["missing_ng"]
    covered = stats["covered"]-stats["covered_ng"]
    write(out/"inner_coverage.json",dict(stats,missing_ground=ground,covered_ground=covered))
    print(f"Active gate covers {covered:,}/{ground:,} missing ground voxels ({covered/max(1,ground):.2%})")


def fit(vod, source, out, ready, split, digest, *, workers=2, val_workers=2,
        sites=90000, recompute=4, speed_probe=None):
    original = torch.load(source/"r2/best_fault_area.ckpt", map_location="meta", weights_only=True)
    require(original["epoch"]==26 and original["identity"]["training"]["ground_ablation"]=="B",
            "Expected non-ground epoch 26")
    if not (out/"inner_coverage.json").exists():
        preflight(source,out,split,ready)
    allowed = {f for f,_ in split["val"]}-set(ready["unsupported"])
    scans = Scans(vod,read(source/"release.json"))
    def geometry(epoch):
        return pm.Validation(out/"geometry"/f"inner_{epoch}.csv",scans,allowed)
    train.main(SimpleNamespace(work=source,cache=source/"prepared",out=out/"r2",
        vod=vod,loss_variant=os.getenv("VOD_LOSS_TRIAL"),
        settings=settings(source),workers=workers,sites=sites,val_batch=1,val_workers=val_workers,
        recompute=recompute,speed_probe=speed_probe,
        include_ground=True,ground_digest=digest,geometry=geometry,baseline=original["identity"]))


@torch.no_grad()
def export(scans, source, out, frames, ready, digest, summary):
    path = out/"r2/best_fault_area.ckpt"
    parts = out/"repairs"
    fixed(parts/"policy.json",dict(r2=sha(path),experiment=digest,frames=sha(out/"ids.json"),
          level=4,threshold=summary["threshold"],epoch=summary["epoch"]))
    if all((parts/f"{i:05d}.npz").exists() for i in range(0,len(frames),48)):
        return
    torch.manual_seed(SEED)
    localizer = Fusion.load(source/"prepared")
    localizer[1].booster.set_param({"nthread":1})
    model = load_net(path,settings(source),summary,digest,source/"prepared",torch.device("cuda"),
                     radius=1.6,digest_key="full_ground_supervision")
    with tqdm(total=len(frames),desc="Official L4 unified R2") as bar:
        for i in range(0,len(frames),48):
            dest = parts/f"{i:05d}.npz"
            chunk = frames[i:i+48]
            if dest.exists():
                bar.update(len(chunk))
                continue
            data = {}
            for fid in chunk:
                fixed_xyz, tuned, active = dense.predict(scans,fid,5,localizer,ready["cutoff"],
                                                        model,summary["threshold"],return_active=True)
                data[fid+"_fixed"],data[fid+"_4"] = fixed_xyz,tuned
                mask = np.zeros(TOTAL, bool)
                mask[active] = True
                data[fid+"_active"] = np.packbits(mask)
                bar.update()
            inputs.save_npz(dest,**data)


def counts(clean, fog, variants, active, ground_mask, *, offsets=False):
    # Classify mixed ground/non-ground voxels as non-ground, just like the separate head.
    true, seen = np.unique(keys(clean)), np.unique(keys(fog))
    missing = np.setdiff1d(true,seen,assume_unique=True)
    area = GRID.count(missing)>0
    far_true = np.unique(keys(clean[np.hypot(clean[:,0],clean[:,1])>=30]))
    far_seen = np.unique(keys(fog[np.hypot(fog[:,0],fog[:,1])>=30]))
    labels = {}
    if ground_mask is not None:
        ng = np.unique(keys(clean[~ground_mask]))
        is_ng = np.isin(missing,ng,assume_unique=True)
        labels = {"ground":missing[~is_ng],"non_ground":missing[is_ng]}
    rows = {}
    for name,extra in dict(measured=np.empty((0,3)),**variants).items():
        if offsets and name.startswith("unified_"):
            from .review import LOW, HIGH
            require(np.all((extra >= LOW) & (extra < HIGH)), "Out-of-grid offset")
            add = keys(extra)
            require(len(add) == len(np.unique(add)), "Duplicate offset prediction")
        else:
            add = repaired_keys(extra)
        require(not np.isin(add,seen).any(),"Repair overwrote a measurement")
        if name != "dual":
            require(active[add].all(),"R2 prediction outside saved active gate")
        pred = np.concatenate((seen,add))
        fp = int((~area[GRID.tile(add)]).sum())
        c = Counter(added=len(add),outside_fp=fp,missing=len(missing),valid_planes=int(bool(labels)))
        for key,subset in labels.items():
            c[key+"_missing"] = len(subset)
            c[key+"_covered"] = int(active[subset].sum())
            c[key+"_hit"] = int(np.isin(subset,add,assume_unique=True).sum())
        far_pred = np.union1d(far_seen,keys(extra[np.hypot(extra[:,0],extra[:,1])>=30]))
        for region,t,p in (("scene",true,pred),("fault",true[area[GRID.tile(true)]],pred[area[GRID.tile(pred)]]),
                           ("far30",far_true,far_pred)):
            hit = int(np.isin(p,t,assume_unique=True).sum())
            c[region+"_hit"] = hit
            c[region+"_union"] = len(t)+len(p)-hit
        rows[name] = c
    return rows


def compare(scans,source,out,frames,dual):
    offsets = os.getenv("VOD_LOSS_TRIAL") == "wbce_offset"
    totals = defaultdict(Counter)
    report = pm.Report(out/"geometry/official.csv")
    use_dual = (dual/"export.json").is_file() and all((dual/(fid+".npy")).is_file() for fid in frames)
    if use_dual:
        require(read(dual/"source.json")["policy"]==sha(source/"repairs/policy.json") and
                read(dual/"selection.json")["epoch"]==23,"Unexpected separate ground baseline")
    else:
        print("Separate ground export unavailable. Scoring fog, epoch 26 and unified R2.")
    with tqdm(total=len(frames),desc="Single-scan geometry") as bar:
        for i in range(0,len(frames),48):
            path = f"{i:05d}.npz"
            with np.load(source/"repairs"/path,allow_pickle=False) as old, np.load(
                    out/"repairs"/path,allow_pickle=False) as new:
                for fid in frames[i:i+48]:
                    inv = np.linalg.inv(inputs.geometry(scans,fid))
                    clean = inputs.region(scans.scan(fid,"clear"),inv)[:,:3]
                    fog = inputs.region(scans.scan(fid,EVAL[4]),inv)[:,:3]
                    baseline = old[fid+"_4"]
                    variants = dict(epoch26=baseline, unified_fixed=new[fid+"_fixed"],
                                    unified_calibrated=new[fid+"_4"])
                    if use_dual:
                        both = np.load(dual/(fid+".npy"),allow_pickle=False)
                        require(np.array_equal(both[:len(baseline)],baseline),"Different R2 predictions")
                        variants["dual"] = both
                    active = np.unpackbits(new[fid+"_active"],count=TOTAL).astype(bool)
                    g = inputs.raw.clean_ground_mask(clean,seed=SEED+int(fid))
                    for name,c in counts(clean,fog,variants,active,g,offsets=offsets).items():
                        totals[name].update(c)
                    report.add(fid,clean,fog,variants)
                    bar.update()
    rows = report.finish(len(frames))
    cuts = {"measured":None,"epoch26":read(source/"r2/results.json")["threshold"],
            "unified_fixed":.5,"unified_calibrated":read(out/"r2/results.json")["threshold"],"dual":None}
    for r in rows:
        k = r["region"]
        c = totals[r["policy"]]
        r.update(iou=c[k+"_hit"]/max(1,c[k+"_union"]),threshold=cuts[r["policy"]])
    for key in pm.REGIONS:
        base = next(r for r in rows if r["region"]==key and r["policy"]=="epoch26")
        for r in rows:
            if r["region"] != key:
                continue
            r["delta_iou_pp"] = 100*(r["iou"]-base["iou"])
            print(f"{key:6} {r['policy']:20} IoU {r['iou']:.3%} ({r['delta_iou_pp']:+.3f} pp) | {pm.line(r)}")
    details = []
    for name,c in totals.items():
        d = dict(policy=name,**c)
        for key in ("ground","non_ground"):
            den = c[key+"_missing"]
            d[key+"_recall"] = c[key+"_hit"]/max(1,den)
            d[key+"_gate_coverage"] = c[key+"_covered"]/max(1,den)
        details.append(d)
        print(f"{name} | missing ground recall {d['ground_recall']:.2%} | non-ground recall {d['non_ground_recall']:.2%} | outside-fault FP {c['outside_fp']:,}")
    print(f"Gate covers {details[0]['ground_gate_coverage']:.2%} of missing ground | supported planes {details[0]['valid_planes']}/{len(frames)}")
    write_csv(out/"coverage.csv",details)
    write_csv(out/"comparison.csv",rows)
    print("Results",out/"comparison.csv")


def main():
    torch.set_num_threads(1)
    root,vod,out = (Path(os.environ[k]) for k in ("ROOT","VOD","OUT"))
    source = root/"experiment_A_l4dr_L4_only_v1/radar5"
    ready, split, digest = setup(vod,source,out)
    if sys.argv[1]=="train":
        fit(vod,source,out,ready,split,digest)
    elif sys.argv[1]=="evaluate":
        scans = Scans(vod,read(source/"release.json"))
        frames = read(source/"ids.json")["val"]
        export(scans,source,out,frames,ready,digest,read(out/"r2/results.json"))
        compare(scans,source,out,frames,root/"ground_L4_radar5_epoch26_v1")
    else:
        raise ValueError("Expected train or evaluate")


if __name__=="__main__":
    main()
