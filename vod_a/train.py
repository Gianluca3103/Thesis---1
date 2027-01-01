"""Train a new R2 on exactly one fixed VoD fog severity per training frame."""
import argparse
import math
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

from HDD_Model.shards import as_rows, worker_sockets
from HDD_Model.train import atomic_checkpoint, build_spconv, iou_stop
from vod_fog.cache import _atomic, _json
from aura_fog.experiment_b_data import SCALE
from aura_fog.experiment_b_eval import describe, evaluate
from aura_fog.localization import centers
from aura_fog.r2_compare import core, read, sha256
from aura_fog.r2_metrics import GRID, require
from aura_fog.radius_data import SEED, SHAPE
from aura_fog.radius_model import FaultInputs, ProbabilityR2, ema_copy
from aura_fog.run_radius import MAX_EPOCHS, PATIENCE, batches, parameters
from .inputs import select_sites, sample
from .release import write


def xyz(keys):
    # The frozen stride-one encoders consume occupancy only. Recreate exact grid indices.
    return torch.from_numpy(centers(keys).astype(np.float32))


class FogRows(torch.utils.data.Dataset):
    def __init__(self, cache, split, restriction=None, extra_targets=None, include_ground=False,
                 offset_labels=None):
        self.offset_labels = offset_labels
        require(not include_ground or extra_targets is None, "Use a single reference for ground supervision")
        self.include_ground = include_ground
        require(extra_targets is None or split=="train", "Future scans are training targets only")
        self.extra_targets = extra_targets
        self.restriction = restriction
        self.split = split
        self.cache = cache
        self.rows = read(cache.parent/"assignment.json")[split]
        ready = read(cache/"ready.json")
        self.parent = ready.get("plan", {}).get("reuse_from")
        self.cutoff = ready["cutoff"]
        self.p = np.load(cache/(split+".npy"), allow_pickle=False)
        require(self.p.shape == (len(self.rows), GRID.size), "Invalid probability matrix")

        skip = set(ready["unsupported"])
        idx = [i for i,(fid,_) in enumerate(self.rows) if fid not in skip]
        self.rows = [self.rows[i] for i in idx]
        self.p = self.p[idx]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        fid, level = self.rows[i]
        with sample(self.cache, fid, self.parent) as data:
            obs, target, ng = data["observed"],data["target"],data["ng"]
            if hasattr(self.restriction, "expanded_sites"):
                sites = self.restriction.expanded_sites(fid)
                row = select_sites(obs, sites, self.p[i], self.cutoff)
                require(len(sites)==len(row["fine_zyx"]), "Changed fault selection at "+fid)
            else:
                sites = np.argwhere(np.unpackbits(data["support"]).reshape(SHAPE)).astype(np.int32)
                row = select_sites(obs,sites,self.p[i],self.cutoff)
                if self.restriction is not None:
                    self.restriction.apply(row, fid)
            if self.extra_targets is not None:
                target, ng = self.extra_targets(fid,target,ng)
            # Pinned R2 uses even numeric IDs for the front view.
            row.update(frame_id=str(2*int(fid)), radar_target_xyz=xyz(target if self.include_ground else ng),
                       filtered_radar=torch.from_numpy(data["radar"]))
            if self.split=="train":
                row["full_clean_xyz"] = xyz(target)
            else:
                row["level"] = level
                row["labels"] = describe(obs, target, ng, row["fine_zyx"].numpy())
            if self.offset_labels is not None:
                self.offset_labels(row, fid, target, obs)
        return row


def loader(args, split):
    train = split == "train"
    workers = args.workers if train else getattr(args, "val_workers", args.workers)
    dataset = FogRows(args.cache, split, getattr(args, "restriction", None),
                      getattr(args, "extra_targets", None) if train else None,
                      include_ground=getattr(args, "include_ground", False),
                      offset_labels=getattr(args, "offset_labels", None))
    sampler = RandomSampler(dataset, replacement=False, generator=torch.Generator()) if train else None
    return DataLoader(dataset, batch_size=4 if train else getattr(args, "val_batch", 2), num_workers=workers,
                      sampler=sampler, collate_fn=as_rows, worker_init_fn=worker_sockets,
                      drop_last=False, pin_memory=True, persistent_workers=workers>0 and split!="test",
                      prefetch_factor=1 if workers else None)


def enable_ground(opt, identity, digest):
    from models.radar_lidar_stage2.radar_ground_targets import RadarReconstruction
    require(digest and opt.ground_reconstruction.remove_ground_from_target,
            "Expected the original non-ground R2 settings")
    opt.ground_reconstruction = RadarReconstruction.ablation("A")
    require(not opt.ground_reconstruction.remove_ground_from_target and
            opt.ground_reconstruction.active_penalty == 0, "Ground suppression still enabled")
    identity["training"].update(ground_ablation="A", full_ground_supervision=digest)


def compare_baseline(identity, baseline):
    for k in ("architecture", "widths", "diffusion_channels", "lr", "lidar_checkpoint_sha256",
              "faulty_lidar_checkpoint_sha256", "radar_checkpoint_sha256"):
        require(identity[k] == baseline[k], "Different epoch-26 setting: "+k)
    def settings_of(item):
        return {k:v for k,v in item["training"].items()
                if k not in ("ground_ablation", "implementation", "full_ground_supervision")}
    current, old = map(settings_of,(identity,baseline))
    changed = sorted(k for k in current.keys() | old.keys() if current.get(k) != old.get(k))
    require(not changed, "Different epoch-26 parameters: "+str(changed))


def main(args):
    torch.set_num_threads(1)
    require(torch.cuda.is_available(), "Use Stage II CUDA Python")
    torch.manual_seed(SEED)
    device = torch.device("cuda")
    folder = args.out
    probe = getattr(args, "speed_probe", None)
    if probe is None:
        folder.mkdir(parents=True, exist_ok=True)
    latest, best_path, result = (folder/k for k in ("last.ckpt", "best_fault_area.ckpt", "results.json"))
    ready = read(args.cache/"ready.json")
    cutoff = ready["cutoff"]/SCALE
    settings = getattr(args, "settings", None) or parameters(args.work)
    decoder, conditioner, base, opt, alpha, identity = build_spconv(settings, device)
    sweeps = ready["plan"]["radar_frames"]
    restriction = getattr(args, "restriction", None)
    radius = restriction.radius if restriction is not None else 1.6
    identity["storage"] = f"VoD_train_fog_radar{sweeps}"
    identity["training"].update(input_channels=277, fault_probability="VoD_XGB_block_oof",
        min_voxels=6, radius_m=radius, cutoff=cutoff, selection="EMA_fault_area_iou_at_0.5",
        max_epochs=MAX_EPOCHS, patience=PATIENCE, gate_plan=sha256(args.cache/"ready.json"),
        assignments=ready["plan"]["assignments"], implementation=sha256(Path(__file__)))
    identity['frozen_encoder_source'] = identity['dataset']
    identity['dataset'] = ready['plan']['assignments']
    if getattr(args, "include_ground", False):
        enable_ground(opt, identity, args.ground_digest)
        compare_baseline(identity,args.baseline)
        print("Ground included in clean x0 and occupancy targets | no ground suppression")
    trial = getattr(args, "loss_variant", None)
    if trial:
        from vod_wide import loss_trials
        loss_trials.configure(trial, opt, identity)
    loss_name = "BCE" if getattr(opt, "occupied_weight", 3.5) == 1. else "WBCE"
    if restriction is not None:
        identity["training"]["restriction"] = restriction.digest
    geometry = getattr(args, "geometry", None)
    if getattr(args, "extra_targets", None) is not None:
        identity["training"]["future_supervision"] = args.target_digest
    net = ProbabilityR2(base)
    if trial and opt.point_offset_weight:
        loss_trials.attach(net, device)
        args.offset_labels = loss_trials.OffsetLabels(args.vod, folder.parent/"centroid_labels")
    net.k_recompute = getattr(args, "recompute", 4)
    fast = FaultInputs(conditioner.eval(), batched=True)
    decoder.eval()
    optimizer = torch.optim.AdamW(net.parameters(), lr=settings.lr, weight_decay=.01)
    ema = ema_copy(net, optimizer, device, settings.ema_decay)
    if probe is not None:
        # A separate process exercises the real update including EMA. Never
        # open a resume checkpoint or write trial weights to the experiment.
        return probe(loader(args, "train"), opt, decoder, net, optimizer, alpha, device, fast)
    history, best = [], None
    if latest.is_file():
        last = torch.load(latest, map_location="cpu", weights_only=True)
        require(last["identity"] == identity, "Saved model or assignment changed")
        net.load_state_dict(last["model"])
        optimizer.load_state_dict(last["optimizer"])
        ema.load_state_dict(last["ema_model"])
        history, best = last["history"], last["best"]
        del last
        atomic_checkpoint(best_path, best)
        _atomic(folder/"history.json", _json(history))
    else:
        require(not best_path.exists() and not result.exists(), "Missing resume checkpoint")
    print(f"VoD R2 | R2 from scratch | radar {sweeps} | XGBoost @{cutoff:.4f} | {radius} m | EMA validation fault-area IoU @0.5"
          f" | {len(history)}/{MAX_EPOCHS} epochs completed, patience {PATIENCE}")

    def stopped():
        return len(history) >= MAX_EPOCHS or (best is not None and
            iou_stop(len(history), best["epoch"], PATIENCE)["stopped"])

    if result.exists():
        require(stopped() and read(result)["epoch"] == best["epoch"], "Inconsistent results")
        print("Already completed", result)
        return
    train, val = loader(args, "train"), loader(args, "val")
    while not stopped():
        require(shutil.disk_usage(folder).free > 2**30, "Low SSD1 space. Free space and resume.")
        epoch = len(history)+1
        torch.manual_seed(SEED+epoch)
        train.sampler.generator.manual_seed(SEED+epoch)
        started = time.monotonic()
        stream = batches(train, opt, args.sites)
        try:
            stats = core._epoch(stream, decoder, net, optimizer, alpha, device, opt, epoch,
                    label=f"VoD R2 train {epoch:02d}", conditioner=fast, batch_total=len(train), timing_limit=0)
        finally:
            stream.close()
        observer = geometry(epoch) if geometry and epoch % 5 == 0 else None
        scores = evaluate(val, ema, decoder, fast, alpha, opt, device, point_metrics=observer)
        scores["total_loss"] = validation_loss(opt, scores)
        r = scores["fixed"]
        metric = r["fault_area_iou"]
        require(all(math.isfinite(x) for x in (stats["total_loss"],metric,scores["wbce"],scores["x0_mse"])),
                "Nonfinite epoch values")
        history.append(dict(epoch=epoch, train=stats, val=scores, seconds=time.monotonic()-started))
        improved = best is None or metric > best["score"]
        if improved:
            best = dict(identity=identity, epoch=epoch, score=metric, weights="ema",
                        model={k:v.detach().cpu().clone() for k,v in ema.state_dict().items()})
        atomic_checkpoint(latest, dict(identity=identity, history=history, best=best,
            model=net.state_dict(), optimizer=optimizer.state_dict(), ema_model=ema.state_dict()))
        if improved:
            atomic_checkpoint(best_path, best)
        _atomic(folder/"history.json", _json(history))
        c = r["counts"]
        gain = 100*(metric-r["input_fault_area_iou"])
        print(f"EMA @0.5 | fault-area IoU {r['input_fault_area_iou']:.3%} -> {metric:.3%} "
              f"({gain:+.3f} pp) | recovered {c['hit']:,}/{c['missing']:,} | "
              f"outside-fault FP {c['outside_fp']:,} | empty gates {c['empty_gate']}/{c['views']}")
        control = (f" | L0 false additions {r['groups']['L0']['false_additions']:,}"
                   if "L0" in r["groups"] else "")
        offsets = (f" | offset train {stats['point_offset_loss']:.5f} val {scores['point_offset_loss']:.5f}"
                   if getattr(opt, "point_offset_weight", 0.) else "")
        print(f"VoD R2 epoch {epoch} | train MSE {stats['x0_mse']:.5f} {loss_name} {stats['generated_bce']:.5f}"
              f" | val loss {scores['total_loss']:.5f} MSE {scores['x0_mse']:.5f} {loss_name} {scores['wbce']:.5f}"
              f"{offsets}"
              f" | EMA @0.5 scene {r['scene_iou']:.3%}"
              f" fault {metric:.3%}{control}"
              f" | best {best['score']:.3%} epoch {best['epoch']} | stale {epoch-best['epoch']}/{PATIENCE}"
              f" | {time.monotonic()-started:.1f}s")

    del train
    ema.load_state_dict(best["model"])
    print(f"Selected EMA epoch {best['epoch']} | calibrating occupancy on validation only")
    validation = evaluate(val, ema, decoder, fast, alpha, opt, device, sweep=True, out=folder,
                          point_metrics=geometry("best") if geometry else None)
    validation["total_loss"] = validation_loss(opt, validation)
    del val
    threshold = round(1000*validation["best_grid"]["threshold"])
    write(result,dict(epoch=best["epoch"], checkpoint=str(best_path), xgb_cutoff=cutoff,
                      threshold=threshold/1000, inner_tuning=validation))
    print("Selected R2 occupancy threshold", threshold/1000)


def validation_loss(opt, scores):
    total = opt.mse_weight*scores["x0_mse"] + opt.bce_weight*scores["wbce"]
    if getattr(opt, "occupied_weight", 3.5) == 1.:
        scores["bce"] = scores["wbce"]
    if getattr(opt, "point_offset_weight", 0.):
        total += opt.point_offset_weight*scores["point_offset_loss"]
    require(math.isfinite(total), "Nonfinite validation loss")
    return total


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("work","cache","out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--sites", type=int, default=220000)
    main(p.parse_args())
