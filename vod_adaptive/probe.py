"""Local component check on real VoD scans with a controlled synthetic dropout."""
import argparse
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from aura_fog.localization import keys
from vod_a import inputs
from vod_a.release import Scans
from vod_wide.run import grid_check
from . import ops, geometry, cache
from .model import config


def run(vod, count, fog):
    grid_check()
    scans = Scans(vod, {})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(torch.cuda.get_device_name() if device.type=="cuda" else "CPU")
    rng = np.random.default_rng(3103)
    samples = []
    sizes = []
    with tempfile.TemporaryDirectory() as folder:
        ids_to_test = (sorted(f.stem for f in fog.glob("*.bin"))[:count] if fog else
                       [f"{i:05d}" for i in range(count)])
        print("Measured input", fog or "25% simulated retention")
        for fid in ids_to_test:
            matrix = inputs.geometry(scans, fid)
            clean = inputs.region(scans.scan(fid, "clear"), np.linalg.inv(matrix))[:, :3]
            measured = (inputs.region(np.fromfile(fog/(fid+".bin"), "<f4").reshape(-1,4),
                                      np.linalg.inv(matrix))[:, :3] if fog else
                        clean[rng.random(len(clean)) < .25])
            _, sites = inputs.support(scans, fid, matrix)
            seen = np.unique(keys(measured))
            gate = inputs.gate_keys(sites)
            ids = gate[~np.isin(gate, seen)]
            path = Path(folder)/(fid+".npz")
            t = time.perf_counter()
            data = cache.correspondence(ids, clean, seen, config("D").radii)
            inputs.save_npz(path, stamp=fid, **data)
            sizes.append([len(ids), path.stat().st_size, time.perf_counter()-t])
            data = cache.read_frame(path, fid, ids)
            data.update(missing=np.setdiff1d(keys(clean),seen), measured=seen)
            samples.append((clean, measured, gate, data))
    print("Frames, total candidates, bytes, search+write seconds", len(samples), np.sum(sizes, axis=0))
    clean, measured, gate, data = max(samples, key=lambda a:len(a[-1]["ids"]))
    ids = data["ids"]
    cells = torch.tensor(np.column_stack((np.zeros(len(ids)),ids//5120,ids//20%256,ids%20)),
                         device=device, dtype=torch.int32)
    print("Largest frame anchors",len(ids))
    for variant in ("baseline","D"):
        torch.manual_seed(3103)
        cfg = config(variant)
        if variant == "baseline":
            from models.radar_lidar_stage2.point_offsets import RadarPointOffsetHead
            head = RadarPointOffsetHead(128).to(device)
        else:
            head = ops.AdaptiveHead(cfg).to(device)
        x = torch.randn(len(ids),128,device=device,requires_grad=True)
        logits = torch.randn(len(ids),device=device,requires_grad=True)
        labels = cache.targets([{"adaptive":data}], cfg, device)
        def step():
            head.zero_grad(set_to_none=True)
            logits.grad = x.grad = None
            loss, delta, _, _ = ops.objective(x,logits,cells,head,labels,x.square().mean(),cfg)
            loss.backward()
            return delta.detach()
        step()
        if device.type=="cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for _ in range(20):
            delta = step()
        if device.type=="cuda":
            torch.cuda.synchronize()
        ms = 50*(time.perf_counter()-start)
        assert torch.isfinite(logits.grad).all() and torch.isfinite(x.grad).all()
        assert 0 < head.layers[-1].weight.grad.norm() < float("inf")
        delta = delta.cpu().numpy()
        result = geometry.place(ids,delta,logits.detach().sigmoid().cpu().numpy(),measured,cfg)
        report = geometry.Report()
        report.add(clean,measured,gate,ids,delta,result,cfg,data)
        assert report.summary()["merged"]["fault"]["iou"] >= 0
        print(variant, "objective + head ms", ms, "peak allocated MiB",
              torch.cuda.max_memory_allocated()/2**20 if device.type=="cuda" else None,
              "merge ms", result[-1]*1000)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("vod",type=Path)
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--fog", type=Path, help="directory of matching XYZI .bin scans")
    args = p.parse_args()
    run(args.vod, args.count, args.fog)
