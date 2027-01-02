"""Paired VoD PointPillars feature audit, one frame and one reference at a time."""
from contextlib import ExitStack
from pathlib import Path
import os
import tempfile

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from . import ap_detection as ap
from .stage import EXTENT
from .pp_diagnostic import Control, matched


def raw_stats(cloud):
    xyz = cloud[:, :3]
    x = cloud[((xyz >= EXTENT[:3]) & (xyz < EXTENT[3:])).all(1)]
    if not len(x):
        raise ValueError("No returns inside detector range")
    radius = np.hypot(x[:,0], x[:,1])
    return dict(points=len(x), intensity=x[:,3].mean(), intensity_std=x[:,3].std(),
                zero_fraction=(x[:,3]==0).mean(), height=x[:,2].mean(),
                height_std=x[:,2].std(), range_m=radius.mean(),
                near10=(radius<10).sum(), far30=(radius>=30).sum())


def key(coords):
    a = coords.detach().cpu().numpy().astype(np.int64)
    if a.ndim != 2 or a.shape[1]!=4 or np.any(a[:,0]) or np.any(a<0) or np.any(a>=65536):
        raise ValueError("Expected one scan of BZYX pillars")
    ids = (a[:,1]*65536+a[:,2])*65536+a[:,3]
    if len(ids)!=len(np.unique(ids)):
        raise ValueError("Duplicate pillar coordinates")
    return ids


def similarity(ref, other):
    a,x,b = ref
    c,y,d = other
    common,i,j = np.intersect1d(a,c,assume_unique=True,return_indices=True)
    stats = dict(pillar_recall=len(i)/len(a), pillar_precision=len(j)/len(c),
                 pillar_iou=len(i)/(len(a)+len(c)-len(i)), common=len(common))
    if len(i):
        u,v = x[i],y[j]
        stats["matched_cos"] = F.cosine_similarity(u,v,dim=1).mean().item()
        dot = (u*v).sum()
    else:
        stats["matched_cos"] = np.nan
        dot = x.new_zeros(())
    stats["union_cos"] = (dot/(x.norm()*y.norm()).clamp_min(1e-8)).item()
    stats["bev_cos"] = F.cosine_similarity(b.flatten(),d.flatten(),dim=0).item()
    stats["bev_rel_error"] = ((b-d).norm()/b.norm().clamp_min(1e-8)).item()
    return stats


@torch.no_grad()
def main():
    from vod_a import detectors as det
    root,suite,detector,vod = (Path(os.environ[k]) for k in ("ROOT","SUITE","DETECTOR","VOD"))
    dest = suite/"detection_ap"
    out = Path(tempfile.mkdtemp(prefix="pp-features-",dir=dest))
    print("Paired feature report",out)
    ids = ap.splits(vod)
    frames = ids["val"]
    if len(frames)!=1296 or ids != ap.read(suite/"wbce/ids.json"):
        raise ValueError("Unexpected VoD split")
    scans = ap.Scans(vod,ap.read(suite/"wbce/release.json"))
    name = "PP_lidar"
    model,cfg,empty,cls,identity = ap.load(root,suite,name,detector,ids,scans,out)
    if cls is not det.VoD or identity != ap.read(dest/name/"identity.json"):
        raise ValueError("PointPillars preprocessing or weights changed")
    infos = det.annotations(empty,frames,"official",out,2)
    class Cached(Control):
        def scan(self, frame, beta):
            if frame!=fid or beta not in ("clear","0.200"):
                raise ValueError("Unexpected frame or severity")
            cloud = (clean if beta=="clear" else fog).copy()
            if self.zero:
                cloud[:,3] = 0
            return cloud[keep] if self.filtered else cloud
    control = Cached(scans)
    data = cls(cfg,control,name,infos)
    cuts = ap.read(dest/"selection.json")["trials"]
    prior = ap.read(dest/name/"official/inputs.json")
    for arm in ap.TRIALS:
        if prior[arm]!=ap.read(dest/arm/"official/manifest.json") or prior[arm]["frames"]!=frames:
            raise ValueError("Different repaired frames")
    activation = {}
    def capture(module, args, output):
        for k in ("pillar_features","spatial_features_2d"):
            if k in output:
                activation[k] = output[k].detach()
    model.vfe.register_forward_hook(capture)
    model.backbone_2d.register_forward_hook(capture)
    rows = []
    for start in tqdm(range(0,len(frames),48),desc="Official VoD blocks"):
        with ExitStack() as stack:
            parts = {a:stack.enter_context(np.load(dest/a/"official"/f"{start:05d}.npz",
                      allow_pickle=False)) for a in ap.TRIALS}
            for idx in range(start,min(start+48,len(frames))):
                fid = frames[idx]
                clean,fog = scans.scan(fid,"clear"),scans.scan(fid,"0.200")
                keep = matched(clean,fog)
                if not keep.any():
                    raise ValueError("No matching clean returns in "+fid)
                cases = [("clean",None,False,None),("zero",None,False,None),
                         ("fog",None,False,None),("filtered",None,True,None)]
                for arm,(letter,_) in ap.TRIALS.items():
                    cut = cuts[arm]["shared"]
                    added = ap.ap_points.threshold(parts[arm][fid],cut)
                    cases.extend([(letter,added,False,cut),(letter+"_filtered",added,True,cut)])
                for label,added,filtered,cut in cases:
                    data.beta = "clear" if label in ("clean","zero") else "0.200"
                    control.zero, control.filtered = label=="zero",filtered
                    data.added = None if added is None else {fid:added}
                    activation.clear()
                    batch = data.collate_batch([data[idx]])
                    if str(batch["frame_id"][0])!=fid:
                        raise ValueError("Unexpected frame order")
                    stats = raw_stats(data.get_pc(fid))
                    coords = key(torch.as_tensor(batch["voxel_coords"]))
                    stats.update(pillars=len(coords), retained_per_pillar=float(
                        np.mean(batch["voxel_num_points"])))
                    det.trainer.load_data_to_gpu(batch)
                    model(batch)
                    x = activation["pillar_features"].float().reshape(len(coords),-1)
                    bev = activation["spatial_features_2d"].float()
                    if not torch.isfinite(x).all() or not torch.isfinite(bev).all():
                        raise ValueError("Nonfinite features "+fid)
                    current = (coords,x,bev)
                    if label=="clean":
                        ref = current
                    rows.append(dict(frame=fid,condition=label,threshold=cut/1000 if cut else "",
                                     **stats,**similarity(ref,current)))
        ap.table(out/"frames.csv",rows)
    summary = []
    for label in dict.fromkeys(r["condition"] for r in rows):
        group = [r for r in rows if r["condition"]==label]
        summary.append(dict(condition=label,threshold=group[0]["threshold"],frames=len(group),
            **{k:float(np.nanmean([r[k] for r in group])) for k in list(rows[0])[3:]}))
    ap.table(out/"summary.csv",summary)
    print("Per-frame means | counts in detector range | similarities vs clean")
    print("Condition       Points    >30m   Zero%   Pillars  IoU%  MatchCos UnionCos BEVcos RelErr")
    for r in summary:
        print("{condition:13} {points:8.0f} {far30:7.0f} {zero_fraction:7.1%} {pillars:8.0f} "
              "{pillar_iou:6.1%} {matched_cos:8.3f} {union_cos:8.3f} {bev_cos:6.3f} "
              "{bev_rel_error:6.3f}".format(**r))
    print(out/"summary.csv")


if __name__ == "__main__":
    main()
