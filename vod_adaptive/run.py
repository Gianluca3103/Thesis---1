"""SSD1 entry point. Cache and smoke never advance any saved model."""
import argparse
import gc
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from HDD_Model.shards import as_rows, worker_sockets
from HDD_Model.train import atomic_checkpoint
from aura_fog.localization import Fusion
from vod_a import inputs, train
from vod_a.release import SEED, EVAL, Scans, read, write, fixed, sha
from vod_wide.dense import source_check
from . import cache, geometry, model


def loader(ctx, split, cfg, limit=None):
    labels = cache.Labels(ctx.vod, ctx.folder, split, ctx.info,
                         original=Path(ctx.ready["plan"]["reuse_from"])/"prepared")
    dataset = train.FogRows(ctx.source/"prepared", split, include_ground=True, offset_labels=labels)
    if limit:
        dataset = Subset(dataset, range(min(limit,len(dataset))))
    fit = split=="train"
    return DataLoader(dataset, batch_size=cfg.batch if fit else 1, num_workers=ctx.workers,
                      collate_fn=as_rows, worker_init_fn=worker_sockets, shuffle=fit,
                      generator=torch.Generator(), persistent_workers=ctx.workers>0, pin_memory=True)


class Stats:
    def __init__(self):
        self.items = 0

    def add(self, output, grad=None):
        values, bands = output[-2:]
        values = torch.cat((values, grad)) if grad is not None else values
        if not self.items:
            self.totals = torch.zeros_like(values)
            self.bands = torch.zeros_like(bands)
        self.items += 1
        self.totals += values
        self.bands[0] += bands[0]
        self.bands[1:] += bands[1:]*bands[0]

    def finish(self):
        if not self.items:
            raise ValueError("No active frames in this sample")
        means = (self.totals/self.items).cpu().tolist()
        fields = ("loss","latent_mse","initial_wbce","final_wbce","offset",
                  "head_grad","logit_grad","total_grad_before_clip")
        if not np.isfinite(means).all():
            raise ValueError("Nonfinite loss or gradient")
        self.bands[1:] /= self.bands[0].clamp_min(1)
        return dict(zip(fields,means), bands=[dict(count=int(n),mean=x,weighted=y)
                                             for n,x,y in self.bands.T.cpu().tolist()])


def update(m, rows, epoch, stats, profile=None):
    m.optimizer.zero_grad(set_to_none=True)
    output = model.forward(m, rows, epoch, True, profile)
    if output is None:
        return
    logits, _, _, loss, _, _ = output
    logits.retain_grad()
    loss.backward()
    head = torch.stack([p.grad.float().norm() for p in m.net.point_offset_head.parameters()]).norm()
    total = torch.nn.utils.clip_grad_norm_(m.net.parameters(), 1., error_if_nonfinite=True)
    stats.add(output, torch.stack((head, logits.grad.norm(), total)))
    m.optimizer.step()


def official_row(scans, fid, localizer, cutoff):
    t = inputs.geometry(scans, fid)
    radar, sites = inputs.support(scans, fid, t, 5)
    fog = scans.scan(fid, EVAL[4])
    observed, features = inputs.measurement(fog, np.linalg.inv(t), radar, 5)
    p = inputs.predict(*localizer, [features])[0]
    if not np.isfinite(p).all():
        raise ValueError("Nonfinite localization at "+fid)
    row = inputs.select_sites(observed, sites, p, cutoff)
    row["radar_gate"] = inputs.gate_keys(sites)
    row["measured_xyzi"] = inputs.region(fog,np.linalg.inv(t))
    row.update(frame_id=str(2*int(fid)), filtered_radar=torch.from_numpy(radar))
    return row


@torch.no_grad()
def validate(m, ctx, stream, full, export=None):
    official = stream is None
    stats = Stats()
    report = geometry.Report()
    start = perf_counter()
    if official:
        localizer = Fusion.load(ctx.source/"prepared")
        localizer[1].booster.set_param({"nthread":1})
        stream = read(ctx.source/"ids.json")["val"]
    for entry in tqdm(stream, desc="official" if official else "inner"):
        if official:
            fid = entry
            row = official_row(ctx.scans, fid, localizer, ctx.ready["cutoff"])
        else:
            row, = entry
            fid = f"{int(row['frame_id'])//2:05d}"
        gate = inputs.gate_keys(row["fine_zyx"].numpy())
        output = model.forward(m, [row], losses=not official)
        if output is None:
            ids, d, p = gate, np.empty((0,3),"f4"), np.empty(0,"f4")
        else:
            logits, offsets, valid = output[:3]
            ids = gate[valid.cpu().numpy()]
            d, p = offsets.cpu().numpy(), logits.sigmoid().cpu().numpy()
            if not official:
                stats.add(output)
        inv = np.linalg.inv(inputs.geometry(ctx.scans, fid))
        measured = row["measured_xyzi"] if official else inputs.region(ctx.scans.scan(fid, EVAL[4]),inv)
        fog = measured[:, :3]
        result = geometry.place(ids, d, p, fog, m.cfg)
        if export:
            inputs.save_npz(export/(fid+".npz"), xyz=geometry.fuse(fog,result[0]["merged"]),
                            measured_xyzi=measured,
                            measured_count=len(fog), generated_confidence=result[1])
        clean = inputs.region(ctx.scans.scan(fid, "clear"), inv)[:, :3]
        ground = inputs.raw.clean_ground_mask(clean,seed=SEED+int(fid)) if full else None
        report.add(clean,fog,gate,ids,d,result,m.cfg,row.get("adaptive"),ground,full,
                   row.get("radar_gate"))
    summary = report.summary()
    if not official:
        summary["losses"] = stats.finish()
    summary["seconds"] = perf_counter()-start
    return summary


def smoke(ctx, cfg, out):
    torch.manual_seed(SEED)
    m = model.make(ctx.source,cfg,ctx.version,torch.device("cuda"))
    batches = list(loader(ctx, "train", cfg, min(8*cfg.batch, 32)))
    if len(batches)<2:
        raise ValueError("Need at least two batches for profiling")
    update(m, batches[0], 1, Stats())
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    stats = Stats()
    events = []
    start = perf_counter()
    for rows in batches[1:]:
        pair = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        if any(len(r["fine_zyx"]) for r in rows):
            events.append(pair)
            update(m, rows, 1, stats, pair)
    torch.cuda.synchronize()
    elapsed = perf_counter()-start
    perf = dict(train=stats.finish(), peak_gib=torch.cuda.max_memory_allocated()/2**30,
                train_s=elapsed, views_s=sum(map(len,batches[1:]))/elapsed,
                objective_ms=float(np.mean([x.elapsed_time(y) for x,y in events])))
    if min(perf["train"]["head_grad"], perf["train"]["logit_grad"]) <= 0:
        raise ValueError("Smoke test did not exercise both gradient paths")
    perf["inner"] = validate(m,ctx,loader(ctx,"val",cfg,4),True)
    print(cfg.name, "smoke", {k:v for k,v in perf.items() if k!="inner"},
          "inner merged fault",perf["inner"]["merged"]["fault"]["iou"])
    write(out/"smoke.json", perf)


def fit(ctx, cfg, out):
    torch.manual_seed(SEED)
    m = model.make(ctx.source,cfg,ctx.version,torch.device("cuda"))
    path = out/"last.ckpt"
    history, best = [], None
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["identity"] != m.identity:
            raise ValueError("Checkpoint mismatch")
        for key in ("net", "ema", "optimizer"):
            getattr(m,key).load_state_dict(saved[key])
        history, best = saved["history"], saved["best"]
        atomic_checkpoint(out/"best.ckpt",best)
        del saved
    train_loader = loader(ctx,"train",cfg)
    val_loader = loader(ctx,"val",cfg)
    while len(history)<cfg.epochs and (best is None or len(history)-best["epoch"] < cfg.patience):
        epoch = len(history)+1
        train_loader.generator.manual_seed(SEED+epoch)
        torch.manual_seed(SEED+epoch)
        m.net.train()
        stats = Stats()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        for rows in tqdm(train_loader,desc=f"{cfg.name}/{cfg.steps} train {epoch}"):
            update(m,rows,epoch,stats)
        training = stats.finish()
        training.update(seconds=perf_counter()-start, peak_gib=torch.cuda.max_memory_allocated()/2**30)
        val = validate(m,ctx,val_loader,epoch%5==0)
        score = val["merged"]["fault"]["iou"]
        history.append(dict(epoch=epoch,train=training,val=val))
        improved = not best or score>best["score"]
        if improved:
            best = dict(epoch=epoch,score=score,identity=m.identity,
                        model={k:v.detach().cpu().clone() for k,v in m.ema.state_dict().items()})
        atomic_checkpoint(path,dict(net=m.net.state_dict(),ema=m.ema.state_dict(),
                          optimizer=m.optimizer.state_dict(),history=history,best=best,identity=m.identity))
        if improved:
            atomic_checkpoint(out/"best.ckpt",best)
        write(out/"history.json",history)
        print(f"{cfg.name} epoch {epoch} | train {training} | val {val['losses']} | "
              f"merged fault {score:.3%} | best {best['score']:.3%} epoch {best['epoch']} | "
              f"val {val['seconds']:.1f}s")
    print("Selected",out/"best.ckpt",best["epoch"])


def evaluate(ctx, cfg, out, save):
    m = model.make(ctx.source,cfg,ctx.version,torch.device("cuda"))
    best = torch.load(out/"best.ckpt", map_location="cpu", weights_only=True)
    if best["identity"] != m.identity:
        raise ValueError("Incompatible checkpoint")
    m.ema.load_state_dict(best["model"])
    export = out/"clouds" if save else None
    if export:
        export.mkdir(exist_ok=True)
    for name, stream in (("inner",loader(ctx,"val",cfg)), ("official",None)):
        summary = validate(m,ctx,stream,True,export if name=="official" else None)
        summary.update(epoch=best["epoch"], threshold=cfg.threshold)
        write(out/(name+".json"),summary)
        for stage in ("measured","before","moved","merged"):
            metrics = summary[stage]["fault"]
            print(name, stage, f"fault IoU {metrics['iou']:.3%}", geometry.pm.line(metrics))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=("cache","smoke","train","evaluate"))
    parser.add_argument("arms", nargs="*", default=["baseline","D"])
    parser.add_argument("--steps",type=int,choices=(1,2,4))
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--config",type=Path, default=Path(__file__).with_name("experiments.json"))
    parser.add_argument("--export",action="store_true")
    ctx = parser.parse_args()
    torch.set_num_threads(1)
    ctx.vod = Path(os.environ["VOD"])
    ctx.source = Path(os.environ["ROOT"])/"experiment_A_l4dr_L4_only_v1/radar5"
    base = Path(os.environ["OUT"])
    ctx.ready,_ = source_check(ctx.vod,ctx.source,base,5)
    ctx.scans = Scans(ctx.vod,read(ctx.source/"release.json"))
    configs = [model.config(a,ctx.steps,ctx.config) for a in ctx.arms]
    radii = configs[0].radii
    if any(c.radii!=radii for c in configs):
        raise ValueError("Use one shared maximum search table")
    ctx.info = cache.manifest(ctx.source,ctx.ready,radii)
    ctx.version = cache.digest(ctx.info)
    ctx.folder = base/"cache"/ctx.version[:16]
    print("Cache",ctx.folder)
    if ctx.action=="cache":
        cache.build(ctx.vod,ctx.source,ctx.folder,ctx.info,ctx.workers)
        return
    if ctx.action=="smoke":
        cache.build(ctx.vod,ctx.source,ctx.folder,ctx.info,ctx.workers,limit=32)
    for cfg in configs:
        out = base/f"steps{cfg.steps}"/cfg.name/cache.digest([ctx.version,vars(cfg)])[:12]
        print("Run",out)
        fixed(out/"config.json",dict(settings=vars(cfg),cache=ctx.version))
        if ctx.action=="smoke":
            smoke(ctx,cfg,out)
        elif ctx.action=="train":
            for marker in (out/"smoke.json",ctx.folder/"train.json",ctx.folder/"val.json"):
                if not marker.is_file():
                    raise RuntimeError(f"Run cache and smoke before training. Missing {marker}")
            fit(ctx,cfg,out)
        else:
            evaluate(ctx,cfg,out,ctx.export)
        gc.collect()
        torch.cuda.empty_cache()


if __name__=="__main__":
    main()
