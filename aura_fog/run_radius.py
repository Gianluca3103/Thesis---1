"""Interleave independent 1.6 m and 3.2 m FOV runs on one GPU."""
import argparse
import gc
import math
from pathlib import Path
import shutil
import time
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader, RandomSampler

from HDD_Model.shards import as_rows, worker_sockets
from HDD_Model.train import atomic_checkpoint, build_spconv, iou_stop
from .r2_compare import core, read, sha256
from .r2_metrics import require, write_csv
from .radius_data import CUTOFF, RADII, SEED, RadiusRows
from .radius_eval import describe, evaluate
from .radius_model import FaultInputs, ProbabilityR2, ema_copy, paired_noise
from vod_fog.cache import _atomic, _json

MAX_EPOCHS, PATIENCE = 40, 5


class ScoredRows(RadiusRows):
    def __init__(self, work, cache, split, radius):
        super().__init__(work,cache,split,radius)
        self.seed = read(work/"cache/manifest.json")["config"]["seed"]

    def __getitem__(self, i):
        row = super().__getitem__(i)
        if self.split != "train":
            row["labels"] = describe(row,self.split,self.seed)
            del row["reference_gate"]
        for k in ("non_ground_xyz","clean_ground_mask"):
            del row[k]
        return row


def loader(work,cache,split,radius,workers):
    dataset = ScoredRows(work,cache,split,radius)
    train = split=="train"
    sampler = RandomSampler(dataset, generator=torch.Generator()) if train else None
    return DataLoader(dataset, batch_size=4 if train else 2, num_workers=workers,
                      sampler=sampler, collate_fn=as_rows, worker_init_fn=worker_sockets,
                      pin_memory=True, persistent_workers=workers>0 and split!="test",
                      prefetch_factor=1 if workers else None)


def batches(train,opt,budget):
    for rows in train:
        sizes = [len(r["fine_zyx"]) for r in rows]
        # Limit active sites per forward pass, preserving the four-view
        # optimizer batch and the original per-site normalization.
        opt.train_microbatch_size = next(n for n in (4,2,1) if n==1 or
            max(sum(sizes[j:j+n]) for j in range(0,len(sizes),n)) <= budget)
        with paired_noise(rows):
            yield rows


def parameters(work):
    cache = work/"cache"
    return SimpleNamespace(cache=cache, ssd_index=work/"ssd_index"/sha256(cache/"manifest.json"),
        encoders=work/"aeva20_5_5_100_x0_t999/models/autoencoders",scene_context="R2",
        activation_checkpoint=True, k_reuse=True,k_recompute=4,lr=.0001,buffer_mib=256,
        forward_timestep=None, seed=SEED, ema_decay=.999, occupied_weight=3.5,
        batch_size=4, benchmark_frames=0)


def initial_weights(out, model, identity):
    """Keep the original random draw even if interrupted before the second arm starts."""
    path = out / "initial.ckpt"
    if path.is_file():
        initial = torch.load(path, map_location="cpu", weights_only=True)
        require(initial["identity"] == identity, "Initial model or cache changed")
        model.load_state_dict(initial["model"], strict=True)
    else:
        require(not any(out.glob("radius-*/last.ckpt")), "Missing shared initial weights")
        atomic_checkpoint(path, dict(identity=identity, model=model.state_dict()))
    return sha256(path)


class Trial:
    def __init__(self,args,radius):
        self.args, self.radius = args,radius
        self.device = torch.device("cuda")
        self.folder = args.out/("radius-"+str(radius))
        self.folder.mkdir(parents=True,exist_ok=True)
        self.latest = self.folder/"last.ckpt"
        self.best_path = self.folder/"best_fault_area.ckpt"
        self.report = self.folder/"results.json"
        torch.manual_seed(SEED)
        settings = parameters(args.work)
        decoder,conditioner,base,opt,alpha,identity = build_spconv(settings,self.device)
        self.net = ProbabilityR2(base)
        identity["training"].update(input_channels=277, fault_probability="FOV_XGB_scene_oof",
            min_voxels=6, cutoff=CUTOFF, selection="EMA_fault_area_iou_at_0.5",
            max_epochs=MAX_EPOCHS, patience=PATIENCE, gate_plan=sha256(args.cache/"ready.json"),
            implementation=[sha256(Path(__file__).with_name(k+".py"))
                            for k in ("run_radius","radius_eval","radius_model")])
        initial = initial_weights(args.out, self.net, identity)
        identity["training"].update(radius_m=radius, initial_sha256=initial)
        self.fast = FaultInputs(conditioner.eval(),batched=True)
        self.decoder, self.opt, self.alpha = decoder.eval(),opt,alpha
        self.optimizer = torch.optim.AdamW(self.net.parameters(),lr=settings.lr,weight_decay=.01)
        self.ema = ema_copy(self.net,self.optimizer,self.device,settings.ema_decay)
        self.identity = identity
        self.history = []
        self.best = None
        if self.latest.is_file():
            last = torch.load(self.latest,map_location="cpu",weights_only=True)
            require(last["identity"] == identity,"Saved run settings or cache changed")
            self.net.load_state_dict(last["model"])
            self.optimizer.load_state_dict(last["optimizer"])
            self.ema.load_state_dict(last["ema_model"])
            self.history,self.best = last["history"],last["best"]
            atomic_checkpoint(self.best_path,self.best)
            _atomic(self.folder/"history.json",_json(self.history))
        elif self.report.exists() or self.best_path.exists():
            raise ValueError(f"Missing resume checkpoint in {self.folder}")
        if self.report.exists():
            require(self.done() and read(self.report)["epoch"]==self.best["epoch"],
                    "Existing result does not match last checkpoint")
        self.train,self.val = None,None
        print(f"R2 + XGB {radius} m | {self.epoch}/{MAX_EPOCHS} epochs completed | {self.folder}")

    @property
    def epoch(self):
        return len(self.history)

    def done(self):
        return self.epoch >= MAX_EPOCHS or (self.best is not None and
            iou_stop(self.epoch,self.best["epoch"],PATIENCE)["stopped"])

    def step(self):
        epoch = self.epoch+1
        a = self.args
        if self.train is None:
            self.train = loader(a.work,a.cache,"train",self.radius,a.workers)
            self.val = loader(a.work,a.cache,"val",self.radius,a.workers)
        torch.manual_seed(SEED+epoch)
        self.train.sampler.generator.manual_seed(SEED+epoch)
        started = time.monotonic()
        stream = batches(self.train,self.opt,a.sites)
        try:
            stats = core._epoch(stream,self.decoder,self.net,self.optimizer,self.alpha,self.device,
                    self.opt,epoch,label=f"{self.radius} m train {epoch:02d}",conditioner=self.fast,
                    batch_total=len(self.train),timing_limit=0)
        finally:
            stream.close()
        val = evaluate(self.val,self.ema,self.decoder,self.fast,self.alpha,self.opt,self.device)
        r = val["fixed"]
        metric = r["fault_area_iou"]
        require(all(math.isfinite(x) for x in (stats["total_loss"],metric,val["wbce"],val["x0_mse"])),
                "Nonfinite epoch values")
        self.history.append(dict(epoch=epoch,train=stats,val=val,seconds=time.monotonic()-started))
        improved = self.best is None or metric>self.best["score"]
        if improved:
            self.best = dict(identity=self.identity, epoch=epoch, score=metric, weights="ema",
                             model={k:v.detach().cpu().clone() for k,v in self.ema.state_dict().items()})
        atomic_checkpoint(self.latest,dict(identity=self.identity, history=self.history, best=self.best,
            model=self.net.state_dict(),optimizer=self.optimizer.state_dict(),ema_model=self.ema.state_dict()))
        if improved:
            atomic_checkpoint(self.best_path,self.best)
        _atomic(self.folder/"history.json",_json(self.history))
        print(f"{self.radius} m epoch {epoch} | train MSE {stats['x0_mse']:.5f} WBCE {stats['generated_bce']:.5f}"
              f" | val MSE {val['x0_mse']:.5f} WBCE {val['wbce']:.5f} | EMA @0.5 scene {r['scene_iou']:.3%}"
              f" fault {metric:.3%} known gate {r['known_gate_iou']:.3%} | outside FP {r['counts']['outside_fp']:,}"
              f" | best {self.best['score']:.3%} epoch {self.best['epoch']}"
              f" | stale {epoch-self.best['epoch']}/{PATIENCE} | {time.monotonic()-started:.1f}s")

    def finish(self):
        require(self.done(),"Cannot open test split before model selection")
        if self.report.exists():
            return read(self.report)
        a = self.args
        self.train = None
        self.ema.load_state_dict(self.best["model"])
        print(f"{self.radius} m | selected EMA epoch {self.best['epoch']} | calibrating on validation only")
        if self.val is None:
            self.val = loader(a.work,a.cache,"val",self.radius,a.workers)
        val = evaluate(self.val,self.ema,self.decoder,self.fast,self.alpha,self.opt,self.device,sweep=True)
        self.val = None
        threshold = round(1000*val["best_grid"]["threshold"])
        test = evaluate(loader(a.work,a.cache,"test",self.radius,a.workers),self.ema,self.decoder,
                        self.fast,self.alpha,self.opt,self.device,selected=threshold,out=self.folder)
        result = dict(radius=self.radius,epoch=self.best["epoch"],checkpoint=str(self.best_path),
                      validation=val,test=test)
        _atomic(self.report,_json(result))
        return result


def compare(out, reports):
    rows = []
    print("Test  | policy | occupancy cutoff | scene | fault area | known gate | missing covered | outside FP")
    for result in reports:
        for name,r in result["test"].items():
            print(f"{result['radius']} m | {name} | {r['threshold']:.3f} | {r['scene_iou']:.3%} | "
                  f"{r['fault_area_iou']:.3%} | {r['known_gate_iou']:.3%} | {r['coverage']:.2%} | "
                  f"{r['counts']['outside_fp']:,}")
            rows.append(dict(radius=result["radius"],epoch=result["epoch"],policy=name,
                         **{k:v for k,v in r.items() if k!="counts"},**r["counts"]))
    write_csv(out/"comparison.csv",rows)
    print(f"Results in {out}")


def main(args):
    torch.set_num_threads(1)
    require(torch.cuda.is_available(),"Use Stage II CUDA Python")
    require(read(args.cache/"ready.json")==read(args.cache/"plan.json"),"Incomplete gate plan")
    print("R2 from scratch | XGB 0.3573 | 277 inputs | EMA | 4 steps | batch 4 | 40 epochs, patience 5")
    trials = [Trial(args,r) for r in RADII]
    require(len({t.identity["training"]["initial_sha256"] for t in trials}) == 1,
            "The two arms must start from the same random weights")
    print("Matched initial weights | alternating epochs | selecting by validation fault-area IoU @0.5")
    while any(not t.done() for t in trials):
        for trial in sorted(trials,key=lambda t:t.epoch):
            if not trial.done():
                require(shutil.disk_usage(args.out).free > 1024**3,"Low SSD2 space. Free space and resume.")
                trial.step()
                if trial.done():
                    trial.train = trial.val = None
                    print(f"{trial.radius} m stopped at epoch {trial.epoch}")
                gc.collect()
                torch.cuda.empty_cache()
    compare(args.out,[trial.finish() for trial in trials])


if __name__=="__main__":
    p = argparse.ArgumentParser()
    for k in ("work","cache","out"):
        p.add_argument("--"+k,required=True,type=Path)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--sites",type=int,default=220000)
    main(p.parse_args())
