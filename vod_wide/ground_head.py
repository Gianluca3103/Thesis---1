"""L4 LiDAR-only ground completion. Official validation is inference-only."""
import csv
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from tqdm import tqdm

from vod_a.release import CLASSES, EVAL, SEED, Scans, fixed, read, read_repairs, sha, write
from vod_fog.cache import camera_from_sensor
from .extra_diagnostic import scan_keys, evaluate
from .l4dr_all import single_meta
from .review import LOW, STEP, TOTAL, check, repaired_keys
from .stage import EXTENT, DIMS

Z = DIMS[-1]


def block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.GroupNorm(8, b), nn.SiLU(),
                         nn.Conv2d(b, b, 3, padding=1, bias=False), nn.GroupNorm(8, b), nn.SiLU())


class Ground(nn.Module):
    """BEV U-Net. One Bernoulli logit per height bin and horizontal cell."""
    def __init__(self):
        super().__init__()
        x, y = torch.meshgrid(torch.arange(256)/256 + .5/256,
                              (torch.arange(256)+.5)/256-.5, indexing="ij")
        self.register_buffer("pos", torch.stack((x,y,torch.hypot(x,y)))[None])
        self.a, self.b, self.c = block(Z+3,24), block(24,48), block(48,64)
        self.d = nn.Sequential(block(64,96), nn.Conv2d(96,96,3,padding=2,dilation=2), nn.SiLU())
        self.u, self.v, self.w = block(160,64), block(112,48), block(72,24)
        self.head = nn.Conv2d(24,Z,1)
        nn.init.constant_(self.head.bias, -4.)

    def forward(self, seen):
        def join(a,b):
            return torch.cat((a, F.interpolate(b,scale_factor=2)),1)
        a = self.a(torch.cat((seen.float(),self.pos.expand(len(seen),-1,-1,-1)),1))
        b = self.b(F.max_pool2d(a,2))
        c = self.c(F.max_pool2d(b,2))
        d = self.d(F.max_pool2d(c,2))
        return self.head(self.w(join(a,self.v(join(b,self.u(join(c,d))))))).float()


def split_ids(split, ids):
    result = {}
    for part in ("train","val"):
        rows = split[part]
        fids = [fid for fid,level in rows if level == 4]
        check(fids and len(set(fids)) == len(rows) and set(fids) <= set(ids["train"]),
              "Invalid L4 split")
        result[part] = fids
    check(set(result["train"]).isdisjoint(result["val"]), "Overlapping inner split")
    return result


def examples(src, parent, frames):
    rows = []
    for fid in tqdm(frames,desc="Load L4 measured and ground keys"):
        with np.load(src/"prepared"/(fid+".npz"), allow_pickle=False) as a:
            if bool(a["unsupported"]):
                continue
            seen = a["observed"]
        with np.load(parent/"prepared"/(fid+".npz"), allow_pickle=False) as b:
            ground = np.setdiff1d(b["target"], b["ng"])
            rows.append((seen, np.setdiff1d(ground, seen)))
    print("Usable",len(rows),"skipped unsupported plane",len(frames)-len(rows))
    check(rows and any(len(y) for _, y in rows), "No usable missing ground labels")
    return rows


def grid(keys, device):
    indices = np.concatenate([np.asarray(k,dtype=np.int64)+i*TOTAL for i,k in enumerate(keys)])
    a = torch.zeros(len(keys)*TOTAL, dtype=torch.bool, device=device)
    a[torch.from_numpy(indices).to(device)] = True
    return a.view(-1,*DIMS).permute(0,3,1,2)


def best_height(logits, seen):
    return logits.masked_fill(seen, -torch.inf).max(dim=1)


def epoch(net, rows, batch, optimizer=None, calibrate=False):
    training = optimizer is not None
    net.train(training)
    order = np.random.permutation(len(rows)) if training else np.arange(len(rows))
    thresholds = [.5] if not calibrate else [.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95]
    device = next(net.parameters()).device
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    totals = torch.zeros(3+2*len(thresholds),device=device,dtype=torch.float64)
    weight = torch.tensor(3.5,device=device)
    for start in tqdm(range(0,len(rows),batch),desc="Ground train" if training else "Ground inner val"):
        data = [rows[i] for i in order[start:start+batch]]
        seen, y = [grid(keys,device) for keys in zip(*data)]
        with torch.set_grad_enabled(training):
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type,dtype=torch.bfloat16,enabled=amp):
                pred = net(seen)
            loss = F.binary_cross_entropy_with_logits(pred,y.float(),pos_weight=weight,reduction="none")
            numerator = loss.masked_fill(seen,0).sum()
            denom = (~seen).sum().clamp_min(1)
            if training:
                (numerator/denom).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
        totals[0] += numerator.detach()
        totals[1] += denom
        if not training:
            value, index = best_height(pred, seen)
            hit = y.gather(1,index[:,None]).squeeze(1)
            totals[2] += y.sum()
            for j,t in enumerate(thresholds):
                added = value >= float(np.log(t/(1-t)))
                totals[3+2*j] += added.sum()
                totals[4+2*j] += (hit & added).sum()
    a = totals.tolist()
    scores = []
    for j,t in enumerate(thresholds):
        n,tp = a[3+2*j:5+2*j]
        scores.append(dict(threshold=t,iou=tp/max(1,n+a[2]-tp),precision=tp/max(1,n),
                           recall=tp/max(1,a[2]),hits=int(tp),added=int(n),missing=int(a[2])))
    return a[0]/a[1], scores


def fit(src, out, ids, run):
    check(torch.cuda.is_available(),"CUDA required")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    split = split_ids(read(src/"assignment.json"),ids)
    parent = Path(run["reuse_from"])
    batch = int(os.getenv("GROUND_BATCH","8"))
    net = Ground().cuda().to(memory_format=torch.channels_last)
    policy = out/"selection.json"
    best = out/"best.pt"
    if not policy.exists():
        train, val = [examples(src,parent,split[k]) for k in ("train","val")]
        opt = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
        last = out/"last.pt"
        start, peak, selected, stale = 0, -1., 0, 0
        if last.exists():
            state = torch.load(last,map_location="cpu",weights_only=True)
            net.load_state_dict(state["model"])
            opt.load_state_dict(state["optimizer"])
            start, peak, selected, stale = [state[k] for k in ("epoch","peak","selected","stale")]
        for e in range(start+1,41):
            if stale >= 5:
                break
            np.random.seed(SEED+e)
            loss,_ = epoch(net,train,batch,opt)
            valid, scores = epoch(net,val,batch)
            score = scores[0]["iou"]
            if score > peak or (score == peak == 0 and valid < read(out/f"epoch-{selected}.json")["val"]):
                peak, selected, stale = score, e, 0
                torch.save(net.state_dict(),out/"best.tmp")
                (out/"best.tmp").replace(best)
            else:
                stale += 1
            print(f"Ground {e}/40 | WBCE train {loss:.6f} val {valid:.6f} | missing ground IoU @0.5 {score:.3%} | best {peak:.3%} epoch {selected} | stale {stale}/5")
            write(out/f"epoch-{e}.json",dict(train=loss,val=valid,**scores[0]))
            torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),epoch=e,peak=peak,
                            selected=selected,stale=stale),out/"last.tmp")
            (out/"last.tmp").replace(last)
        net.load_state_dict(torch.load(best,map_location="cpu",weights_only=True))
        _, scores = epoch(net,val,batch,calibrate=True)
        chosen = max(scores,key=lambda s:(s["iou"],s["threshold"]))
        check(chosen["hits"]>0,"No ground recovered on inner validation")
        write(policy,dict(epoch=selected,sha=sha(best),chosen=chosen,grid=scores))
    saved = read(policy)
    check(saved["sha"]==sha(best),"Ground checkpoint changed")
    net.load_state_dict(torch.load(best,map_location="cpu",weights_only=True))
    print("Selected ground epoch",saved["epoch"],saved["chosen"])
    return net.eval(), saved["chosen"]["threshold"], batch


def merge(r2, candidates, measured, inv):
    xyz = LOW + (np.array(np.unravel_index(candidates,DIMS)).T+.5)*STEP
    r = xyz @ inv[:2,:3].T + inv[:2,3]
    valid = (r[:,0]>0) & (np.abs(r[:,1])<=np.tan(np.deg2rad(70))*r[:,0])
    occupied = np.union1d(measured,repaired_keys(r2))
    keep = valid & ~np.isin(candidates,occupied)
    ground = xyz[keep].astype("f4")
    check(np.array_equal(repaired_keys(ground), candidates[keep]),"Invalid voxel conversion")
    return np.concatenate((r2,ground))


@torch.no_grad()
def export(net, cutoff, batch, scans, frames, r2, out):
    counts = []
    for start in tqdm(range(0,len(frames),batch),desc="Ground inference on official L4"):
        chunk = frames[start:start+batch]
        obs, invs, locks = [], [], []
        for fid in chunk:
            l,r = [camera_from_sensor((folder/(fid+".txt")).read_bytes())
                   for folder in (scans.lidar/"calib",scans.rc)]
            inv = np.linalg.inv(np.linalg.solve(l,r))
            invs.append(inv)
            fog = scans.scan(fid,EVAL[4])
            obs.append(scan_keys(fog,inv))
            # Also protect occupied edge cells with a measured return just outside the angular crop.
            xyz = fog[:,:3]
            lo,hi = np.array(EXTENT,dtype="f4").reshape(2,3)
            xyz = xyz[((xyz>=lo)&(xyz<hi)).all(axis=1)]
            ijk = ((xyz-lo)/STEP.astype("f4")).astype(int)
            locks.append(np.ravel_multi_index(tuple(ijk.T),DIMS,mode="clip"))
        seen = grid(obs,"cuda")
        value, z = best_height(net(seen),seen)
        take = (value.sigmoid()>=cutoff).cpu().numpy()
        z = z.cpu().numpy()
        for i,fid in enumerate(chunk):
            x,y = np.where(take[i])
            k = np.ravel_multi_index((x,y,z[i,x,y]),DIMS)
            combined = merge(r2[fid],k,locks[i],invs[i])
            counts.append([fid,len(r2[fid]),len(combined)-len(r2[fid])])
            np.save(out/(fid+".npy"),combined,allow_pickle=False)
    print("New ground additions",sum(row[2] for row in counts))
    with (out/"counts.csv").open("w",newline="") as f:
        csv.writer(f).writerows([["frame","R2","new_ground"],*counts])
    write(out/"export.json",dict(selection=sha(out/"selection.json"),frames=len(frames)))


def main():
    root,vod,out = (Path(os.environ[k]) for k in ("ROOT","VOD","OUT"))
    src = root/"experiment_A_l4dr_L4_only_v1/radar5"
    run = read(src/"run.json")
    meta = single_meta(src,5,vod)
    check(meta["epoch"]==26 and run["geometry"]==list(EXTENT) and run["voxels"]==list(DIMS)
          and run["eval_beta"]==list(EVAL) and run["assignments"]==sha(src/"assignment.json"),
          "Expected original L4 radar5 +0 epoch 26")
    fixed(out/"source.json",dict(meta,code=sha(Path(__file__)),run=sha(src/"run.json")))
    ids = read(src/"ids.json")
    frames = ids["val"]
    scans = Scans(vod,read(src/"release.json"))
    r2 = read_repairs(src,frames,4)
    if sys.argv[1]=="train":
        if not (out/"export.json").exists():
            net, cutoff, batch = fit(src,out,ids,run)
            export(net,cutoff,batch,scans,frames,r2,out)
        return
    check(sys.argv[1]=="score" and read(out/"export.json")==dict(
          selection=sha(out/"selection.json"),frames=len(frames)),"Missing export")
    import tempfile
    dest = Path(tempfile.mkdtemp(dir=out,prefix="detection-"))
    combined = {fid:np.load(out/(fid+".npy"),allow_pickle=False) for fid in frames}
    for fid,a in combined.items():
        check(np.array_equal(a[:len(r2[fid])],r2[fid]),"Changed R2 predictions")
        repaired_keys(a)
    results = evaluate("L4DR",Path(os.environ["DETECTOR"]),src,dest,scans,ids,
                       dict(fog=None,r2=r2,r2_ground=combined))
    names = (*CLASSES,"mAP")
    results["ground_gain_pp"] = {k:results["r2_ground"][k]-results["r2"][k] for k in names}
    with (dest/"comparison.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm",*names])
        print("KITTI 3D AP_R40 Moderate",*names)
        for tag,values in results.items():
            w.writerow([tag,*(values[k] for k in names)])
            print(f"{tag:16}",*(f"{values[k]:8.3f}" for k in names))
    print("Results",dest/"comparison.csv")


if __name__=="__main__":
    main()
