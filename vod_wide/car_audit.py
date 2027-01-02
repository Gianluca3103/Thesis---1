"""R1 WBCE diagnostic only. Clean points and labels are privileged oracle inputs."""
import csv
import os
import sys
from pathlib import Path
import numpy as np

CLASSES = ("Car", "Pedestrian", "Cyclist")
ORACLES = ("active", "radar", "xgb", "boxes")
FIELDS = ("raw", "outside_range", "outside_support", "rejected", "active_seen", "active_empty")


def save(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def partition(valid, support, active, seen):
    if np.any(active & ~support):
        raise ValueError("Active outside radar support")
    return np.column_stack((np.ones_like(valid), ~valid, valid & ~support,
                            valid & support & ~active, valid & active & seen,
                            valid & active & ~seen)).astype("i8")


def geometry(a, b):
    from scipy.spatial import cKDTree
    r = dict(reference=len(a), predicted=len(b), hit2=0, hit4=0, found2=0, found4=0,
             cd=None, centroid=None, length_err=None, width_err=None, height_err=None)
    if len(a) and len(b):
        p = cKDTree(a).query(b)[0]
        q = cKDTree(b).query(a)[0]
        for k in (2,4):
            r["hit"+str(k)] = int((p <= k/10).sum())
            r["found"+str(k)] = int((q <= k/10).sum())
        r.update(cd=(p.mean()+q.mean())/2, centroid=np.linalg.norm(a.mean(0)-b.mean(0)))
        r.update(zip(("length_err","width_err","height_err"), abs(np.ptp(a,0)-np.ptp(b,0))))
    return r


def ratio(a,b):
    return round(100*a/b,2) if b else None


def summary(rows):
    def total(k):
        return sum(x[k] for x in rows)
    d = dict(objects=len(rows), no_radar=sum(x["raw"]==0 for x in rows),
             no_active_return=sum(x["active_seen"]+x["active_empty"]==0 for x in rows),
             zero_missing_covered=sum(x["missing"]>0 and not x["covered"] for x in rows))
    for k in FIELDS+("missing","covered","support_missing","xgb_missing","recovered",
                     "reference","predicted","fog","current","current_out","intersection","union"):
        d[k] = total(k)
    d["outside_active"] = d["raw"]-d["active_seen"]-d["active_empty"]
    d["outside_pct"] = ratio(d["outside_active"], d["raw"])
    for k in ("covered","support_missing","xgb_missing","recovered"):
        d[k+"_pct"] = ratio(d[k],d["missing"])
    d["iou"] = ratio(d["intersection"],d["union"])
    for k in ("2","4"):
        p = total("hit"+k)/max(1,d["predicted"])
        q = total("found"+k)/max(1,d["reference"])
        d["f"+k] = round(200*p*q/(p+q),2) if p+q else 0
    d["acc2"] = ratio(total("hit2"),d["predicted"])
    d["comp2"] = ratio(total("found2"),d["reference"])
    for k in ("cd","centroid","length_err","width_err","height_err"):
        values = [x[k] for x in rows if x[k] is not None]
        d[k] = round(float(np.mean(values)),4) if values else None
    d["paired"] = len(values)
    return d


def prepare(root, run, out, vod):
    from vod_a import inputs as I
    from vod_a.release import Scans, read, splits, sha
    from vod_wide.future import boxes
    from aura_fog.r2_metrics import GRID, TOTAL
    from aura_fog.localization import Fusion
    source = root/"experiment_A_l4dr_L4_only_v1/radar5/prepared"
    cut = read(source/"ready.json")["cutoff"]
    localizer = Fusion.load(source)
    localizer[1].booster.set_param({"nthread":1})
    scans = Scans(vod,read(run/"release.json"))
    ids = splits(vod)
    frames = ids["val"]
    policy = read(run/"repairs/policy.json")
    if (len(frames)!=1296 or ids!=read(run/"ids.json") or policy["epoch"]!=22 or
        policy["r2"]!=sha(run/"r2/best_fault_area.ckpt") or policy["level"]!=4 or
        abs(policy["threshold"]-.381)>.00051):
        raise ValueError("Expected R1 WBCE epoch 22, calibrated VoD L4")
    print("R1 WBCE",policy["epoch"],"cut",policy["threshold"],"XGB",cut/I.SCALE)
    rows, counts, ages = [], [], []
    for start in range(0,len(frames),48):
        data = {}
        with np.load(run/"repairs"/f"{start:05d}.npz") as archive:
            for fid in frames[start:start+48]:
                T = I.geometry(scans,fid)
                inv = np.linalg.inv(T)
                raw = scans.radar5(fid)
                raw[:,:3] = raw[:,:3]@T[:3,:3].T+T[:3,3]
                radar, sites = I.support(scans,fid,T,5)
                measured = scans.scan(fid,"0.200")
                obs, features = I.measurement(measured,inv,radar,5)
                p = I.predict(*localizer,[features])[0]
                if not np.isfinite(p).all():
                    raise ValueError(fid)
                active = np.unpackbits(archive[fid+"_active"])[:TOTAL].astype(bool)
                support = np.zeros(TOTAL,bool)
                support[I.gate_keys(sites)] = True
                seen = np.zeros(TOTAL,bool)
                seen[obs] = True
                def xgb(keys):
                    return (np.floor(p[GRID.tile(keys)].astype(float)*I.SCALE)>=cut) & bool(len(obs))
                idx = np.flatnonzero(support)
                if active.sum()!=active[idx].sum() or not np.array_equal(active[idx],xgb(idx)):
                    raise ValueError("Replayed gate differs "+fid)
                extra = archive[fid+"_4"]
                if not active[I.keys(extra)].all() or seen[I.keys(extra)].any():
                    raise ValueError("Invalid R1 additions "+fid)
                xyz = raw[:,:3]
                valid = ((xyz>=I.MINIMUM)&(xyz<I.MAXIMUM)).all(1)&I.in_fov(xyz,inv)
                k = I.keys(xyz)
                flags = partition(valid,support[k],active[k],seen[k])
                original = scans.scan(fid,"clear")
                sel = np.flatnonzero(((original[:,:3]>=I.MINIMUM)&(original[:,:3]<I.MAXIMUM)).all(1)&I.in_fov(original,inv))
                clean = original[sel,:3]
                ck = I.keys(clean)
                fog = I.region(measured,inv)[:,:3]
                label = scans.lidar/"label_2"/(fid+".txt")
                cal = I.camera_from_sensor((scans.lidar/"calib"/(fid+".txt")).read_bytes())
                names = [s.split()[0] for s in label.read_text().splitlines() if s.strip() and s.split()[0].lower()!="dontcare"]
                boxes3 = boxes(label,cal,False)
                assert len(names)==len(boxes3)
                inside = np.zeros(len(clean),bool)
                cars = np.zeros(len(raw),bool)
                for j,(name,box) in enumerate(zip(names,boxes3)):
                    if name not in CLASSES:
                        continue
                    a = box.inside(clean,0)
                    inside[a] = True
                    b = box.inside(fog,0)
                    e = box.inside(extra,0)
                    h = box.inside(xyz,0)
                    if name=="Car":
                        cars[h] = True
                    ref = np.unique(ck[a])
                    lost = ref[~seen[ref]]
                    add = np.unique(I.keys(extra[e]))
                    cur = h[raw[h,6]==0]
                    rr = dict(frame=fid,box=j,cls=name,distance=float(np.linalg.norm(box.origin[:2])),
                              current=len(cur),current_out=int(flags[cur,1:4].sum()),fog=len(b),
                              missing=len(lost),support_missing=int(support[lost].sum()),
                              covered=int(active[lost].sum()),xgb_missing=int(xgb(lost).sum()),
                              recovered=len(np.intersect1d(lost,add)),**dict(zip(FIELDS,flags[h].sum(0))))
                    for mode,cloud in (("fog",fog[b]),("R1",np.vstack((fog[b],extra[e])))):
                        pred = np.unique(I.keys(cloud))
                        hit = len(np.intersect1d(ref,pred))
                        rows.append(dict(rr,mode=mode,intersection=hit,union=len(ref)+len(pred)-hit,
                                         **geometry((clean[a]-box.origin)@box.rotation,
                                                    (cloud-box.origin)@box.rotation)))
                counts.append(dict(frame=fid,**dict(zip(FIELDS,flags[cars].sum(0)))))
                for age in range(5):
                    ages.append(dict(frame=fid,age=age,**dict(zip(FIELDS,flags[cars & (raw[:,6]==-age)].sum(0)))))
                for tag,mask in zip(ORACLES,(active[ck],support[ck],xgb(ck),inside)):
                    data[fid+"_"+tag] = sel[mask & ~seen[ck]].astype("i4")
        np.savez(out/f"{start:05d}.npz",**data)
        if start%288==0:
            print("Geometry",start+48,"/1296")
    save(out/"objects.csv",rows)
    save(out/"cars.csv",counts)
    save(out/"age.csv",ages)
    c = {k:int(sum(x[k] for x in counts)) for k in FIELDS}
    print("1 Car radar returns (union of boxes per frame)",c)
    missed = sum(c[k] for k in FIELDS[1:4])
    print("Outside active:",missed,"/",c["raw"],ratio(missed,c["raw"]),"% | in range:",missed-c["outside_range"],"/",c["raw"]-c["outside_range"])
    for age in range(5):
        group = [r for r in ages if r["age"]==age]
        n = sum(r["raw"] for r in group)
        m = sum(r["outside_range"]+r["outside_support"]+r["rejected"] for r in group)
        print("Car t-%d outside"%age,m,"/",n,ratio(m,n),"%")
    results = []
    for name in CLASSES:
        for mode in ("fog","R1"):
            for lo,hi in ((0,9999),(0,15),(15,30),(30,9999)):
                group = [r for r in rows if r["cls"]==name and r["mode"]==mode and lo<=r["distance"]<hi]
                if group:
                    results.append(dict(cls=name,mode=mode,band=f"{lo}-{hi}" if hi<9999 else ("all" if not lo else "30+"),**summary(group)))
    save(out/"summary.csv",results)
    for title,fields in [
        ("2 Gate coverage","objects raw outside_active no_radar zero_missing_covered missing support_missing_pct xgb_missing_pct covered_pct recovered_pct"),
        ("2b Points inside boxes","reference fog predicted paired"),
        ("3 Box geometry","iou f2 f4 acc2 comp2 cd paired"),
        ("4 Centroid and extent errors (m)","centroid length_err width_err height_err"),
        ("5 Distance and sweep age","objects current current_out outside_pct covered_pct iou f2 cd")]:
        print(title,"| class mode band",fields)
        for r in results:
            if title[0]!="5" and r["band"]!="all" or title[0] in "25" and r["mode"]=="fog":
                continue
            print(r["cls"],r["mode"],r["band"],*[r[k] for k in fields.split()])


def detect(root,run,out,vod):
    from vod_a import detectors as det
    from vod_a.release import SEED, read, splits
    from vod_wide import ap_detection as ap
    from vod_wide.r1_detection import DetectorScans, additions
    from pcdet.datasets.vod.kitti_object_eval_python import eval as kitti
    ids = splits(vod)
    frames = ids["val"]
    suite = root/"unified_L4_radar5_losses_v1"
    scans = DetectorScans(vod,read(run/"release.json"))
    name = "L4DR"
    model,cfg,empty,cls,_ = ap.load(root,suite,name,Path(os.environ["DETECTOR"]),ids,scans,out/name)
    infos = det.annotations(empty,frames,"official",out,2)
    gt = [v["annos"] for v in infos]
    data = cls(cfg,scans,name,infos)
    assert not data.training and data.scans is scans and not any("annos" in v for v in data.vod_infos)
    print("6 L4DR Moderate AP_R40 | condition IoU Car Ped Cyc mAP")
    rows = []
    for mode in ("clean","fog","R1")+ORACLES:
        scans.extras = None
        data.beta = "clear" if mode=="clean" else "0.200"
        if mode=="R1":
            scans.extras = additions(run,frames)
        if mode in ORACLES:
            extras = {}
            for start in range(0,len(frames),48):
                with np.load(out/f"{start:05d}.npz") as z:
                    for fid in frames[start:start+48]:
                        extras[fid] = scans.scan(fid,"clear")[z[fid+"_"+mode]]
            scans.extras = extras
        det.trainer.set_random_seed(SEED)
        pred,_ = det.trainer.predict(model,data,2,1)
        if len(pred)!=len(gt):
            raise ValueError("Incomplete inference")
        standard = det.ap(gt,pred)["R40_moderate"]
        cuts = [.25,.35,.50,.70]
        overlaps = np.array([[[t]*3]*3 for t in cuts])
        result = kitti.eval_class(gt,pred,[0,1,2],[0,1,2],2,overlaps,num_parts=100)
        scores = kitti.get_mAP_R40(result["precision"])[:,1,:]
        if not np.allclose(scores[[0,1,2],[2,0,0]],[standard[k] for k in CLASSES],atol=.001):
            raise ValueError("AP sweep differs from official scorer")
        for t,values in [("std",[standard[k] for k in CLASSES])]+list(zip(cuts,scores.T)):
            label = "oracle_"+mode if mode in ORACLES else mode
            rows.append(dict(mode=label,iou=t,mAP=np.mean(values),**dict(zip(CLASSES,values))))
            print(label,t,*["%.2f"%x for x in list(values)+[np.mean(values)]])
        save(out/"detection.csv",rows)


if __name__=="__main__":
    root = Path(os.environ["ROOT"])
    run = root/"unified_L4_radar5_intensity_v1/r1_wbce"
    {"prepare":prepare,"detect":detect}[sys.argv[1]](root,run,Path(os.environ["AUDIT"]),Path(os.environ["VOD"]))
