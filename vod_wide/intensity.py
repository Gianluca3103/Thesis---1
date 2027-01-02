"""VoD L4 intensity on unobserved positive sites only. No XYZ regression."""
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from aura_fog.localization import keys
from aura_fog.r2_metrics import require
from vod_a import inputs
from vod_a.release import Scans, fixed, read, sha
from .stage import DIMS

WEIGHT = .1
BETA = .2
ARMS = ("r1_wbce", "r1_intensity", "r2_intensity")


def labels(points, target, observed, gate):
    k, inv = np.unique(keys(points), return_inverse=True)
    require(np.array_equal(k, target), "Clean intensity scan differs from saved occupancy")
    ids = gate[np.isin(gate, k) & ~np.isin(gate, observed)]
    means = np.bincount(inv, weights=points[:,3]) / np.bincount(inv)
    values = means[np.searchsorted(k, ids)].astype("f4")
    require(np.isfinite(values).all() and (values >= 0).all(), "Invalid intensity")
    return ids, values


def folder():
    return Path(os.environ["OUT"]).parent/"intensity_targets"


def prepare():
    from vod_a.train import FogRows
    from .unified import setup
    root, vod, out = (Path(os.environ[k]) for k in ("ROOT","VOD","OUT"))
    source = root/"experiment_A_l4dr_L4_only_v1/radar5"
    cache = source/"prepared"
    scans = Scans(vod,{})
    directory = folder()
    fixed(directory/"source.json",dict(code=sha(__file__), gate=sha(cache/"ready.json"),
                                      assignment=sha(source/"assignment.json"), vod=str(vod)))
    def build(row,fid,target,obs):
        path = directory/(fid+".npz")
        if not path.exists():
            inv = np.linalg.inv(inputs.geometry(scans,fid))
            points = inputs.region(scans.scan(fid,"clear"),inv)
            gate = inputs.gate_keys(row["fine_zyx"].numpy())
            ids,values = labels(points,target,obs,gate)
            inputs.save_npz(path, ids=ids, values=values)
        with np.load(path,allow_pickle=False) as z:
            row["values"] = z["values"]
    stats = directory/"scale.json"
    if not stats.exists():
        for split in ("train","val"):
            ds = FogRows(cache, split, include_ground=True, offset_labels=build)
            values = np.concatenate([ds[i]["values"] for i in tqdm(range(len(ds)),desc="Intensity "+split)])
            require(len(values)>0, "Empty intensity targets")
            if split=="train":
                scale = float(values.max())
                require(scale>0, "All training intensities are zero")
                state = dict(scale=scale,mean=float(values.mean())/scale, train_targets=len(values))
            print(split,len(values),"positive intensity labels | min/mean/max",
                  values.min(),values.mean(),values.max())
        fixed(stats,state)
    print("Train-only intensity normalization",read(stats))
    setup(vod,source,out)


class Targets:
    def __init__(self, path, scale):
        self.path, self.scale = path,scale

    def __call__(self,row,fid,target,observed):
        with np.load(self.path/(fid+".npz"),allow_pickle=False) as z:
            row["intensity_ids"] = torch.from_numpy(z["ids"])
            row["intensity_values"] = torch.from_numpy(z["values"]/self.scale)


def expected(rows, cells, device):
    ids = torch.cat([r["intensity_ids"] for r in rows]).to(device)
    b,x,y,z = cells.long().T
    sizes = [len(r["intensity_ids"]) for r in rows]
    batch = torch.from_numpy(np.repeat(np.arange(len(rows)), sizes)).to(device)
    require(torch.equal(batch,b) and torch.equal(ids,(x*DIMS[1]+y)*DIMS[2]+z),
            "Wrong intensity points or order")
    return torch.cat([r["intensity_values"] for r in rows]).to(device)


def loss(model, x0, rows, fine, positive, device, batch_counts):
    target = expected(rows,fine[positive],device)
    if not len(target):
        return x0.new_zeros(())
    pred = model.intensity_head(x0[positive]).flatten()
    denom = batch_counts[2] if batch_counts is not None else len(target)
    return F.smooth_l1_loss(pred,target,beta=BETA,reduction="sum")/max(1,denom)


def attach(net, spec, device):
    head = nn.Sequential(nn.Linear(net.diffusion_channels,64),nn.SiLU(),
                         nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1),nn.Sigmoid())
    mean = np.clip(spec["mean"],.001,.999)
    nn.init.constant_(head[-2].bias,float(np.log(mean/(1-mean))))
    net.intensity_head = head.to(device)
    net.intensity_scale = spec["scale"]


def configure(net, args, opt, identity, device):
    state = read(folder()/"scale.json")
    require(opt.point_offset_weight==0 and opt.occupied_weight==3.5 and args.include_ground,
            "Expected full-ground WBCE without offset loss")
    opt.intensity_weight = WEIGHT
    args.offset_labels = Targets(folder(),state["scale"])
    attach(net,state,device)
    identity["training"].update(intensity=state,intensity_weight=WEIGHT,
                                intensity_beta=BETA,intensity_target="missing_clean_voxel_mean")
    print("Intensity | new points only | Smooth L1", BETA, "| weight",WEIGHT)


def infer(rows, net, x0, fine, sizes, losses, observed, labels_, device):
    pred = net.intensity_head(x0).flatten()
    require(torch.isfinite(pred).all().item(),"Nonfinite intensity")
    if losses:
        positive = ~observed & labels_.bool()
        target = expected(rows,fine[positive],device)
        diff = pred[positive]-target
        err = F.smooth_l1_loss(pred[positive],target,beta=BETA,reduction="none")
        counts = [len(r["intensity_ids"]) for r in rows]
        for r,v,d in zip(rows,err.split(counts),diff.split(counts)):
            r["intensity_stats"] = (float(v.sum()),float(d.abs().sum())*net.intensity_scale,len(v))
    for row,v in zip(rows,(pred*net.intensity_scale).split(sizes)):
        row["predicted_intensity"] = v.cpu().numpy()


def export_pair(row, predictions, result, threshold):
    p, allowed = predictions
    intensity = row.get("predicted_intensity", np.empty(0,"f4"))
    require(len(p)==len(intensity),"Missing intensity predictions")
    return tuple(np.column_stack((xyz,intensity[allowed & (p>=np.float32(cut))])).astype("f4")
                 for xyz,cut in zip(result,(.5,threshold)))


if __name__=="__main__":
    prepare()
