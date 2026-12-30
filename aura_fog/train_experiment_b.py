"""Train a new R2 on exactly one fixed AEVA condition per timestamp."""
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
from .experiment_b_data import SCALE, blocks
from .experiment_b_eval import describe, evaluate, report
from .localization import centers
from .r2_compare import core, gate_keys, read, sha256
from .r2_metrics import GRID, require
from .radius_data import SEED, SHAPE, mapped
from .radius_model import FaultInputs, ProbabilityR2, ema_copy
from .run_radius import MAX_EPOCHS, PATIENCE, batches, parameters


def xyz(keys):
    # The frozen stride-one encoders consume occupancy only. Recreate exact grid indices.
    return torch.from_numpy(centers(keys).astype(np.float32))


class FogRows(torch.utils.data.Dataset):
    def __init__(self, fog, cache, split):
        self.split = split
        self.fog = fog
        self.rows = read(cache/"views.json")[split]
        self.cutoff = read(cache/"ready.json")["cutoff"]
        self.p = np.load(cache/(split+".npy"), mmap_mode="r", allow_pickle=False)
        require(self.p.shape == (len(self.rows), GRID.size), "Invalid probability matrix")
        self.address = [None]*len(self.rows)
        for ix, _, indices in blocks(self.rows):
            for j,i in enumerate(indices):
                self.address[i] = cache/split/f"{ix}.bin", j

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        split, fid, _, level = self.rows[i]
        path, j = self.address[i]
        pair = mapped(path)[j]
        observed = np.flatnonzero(np.unpackbits(pair[0]))
        sites = np.argwhere(np.unpackbits(pair[1]).reshape(SHAPE)).astype(np.int32)
        prob = self.p[i, GRID.tile(gate_keys(sites))]
        active = np.floor(prob.astype(float)*SCALE) >= self.cutoff
        if not len(observed):
            active[:] = False
        sites = sites[active]
        with np.load(self.fog/"inputs"/split/(fid+".npz"), allow_pickle=False) as data:
            radar = data["radar"]
        row = dict(frame_id=fid, faulty_xyz=xyz(observed), filtered_radar=torch.from_numpy(radar),
                   fine_zyx=torch.from_numpy(sites), fault_p=torch.from_numpy(prob[active]))
        with np.load(self.fog/"ground_truth"/split/(fid+".npz"), allow_pickle=False) as gt:
            clean, ng = gt["clean"], gt["non_ground"]
        if split != "test":
            row["radar_target_xyz"] = xyz(ng)
        if split == "train":
            row["full_clean_xyz"] = xyz(clean)
        else:
            row["level"] = level
            row["labels"] = describe(observed, clean, ng, sites)
        return row


def loader(args, split):
    dataset = getattr(args, "dataset", FogRows)(args.fog, args.cache, split)
    train = split == "train"
    sampler = RandomSampler(dataset, replacement=False, generator=torch.Generator()) if train else None
    return DataLoader(dataset, batch_size=4 if train else 2, num_workers=args.workers,
                      sampler=sampler, collate_fn=as_rows, worker_init_fn=worker_sockets,
                      drop_last=False, pin_memory=True, persistent_workers=args.workers>0 and split!="test",
                      prefetch_factor=1 if args.workers else None)


def main(args):
    torch.set_num_threads(1)
    require(torch.cuda.is_available(), "Use Stage II CUDA Python")
    torch.manual_seed(SEED)
    device = torch.device("cuda")
    folder = args.out
    folder.mkdir(parents=True, exist_ok=True)
    latest, best_path, result = (folder/k for k in ("last.ckpt", "best_fault_area.ckpt", "results.json"))
    ready = read(args.cache/"ready.json")
    cutoff = ready["cutoff"]/SCALE
    settings = getattr(args, "settings", None) or parameters(args.work)
    name = getattr(args, "label", "Fog B")
    radius = ready["plan"].get("radius_m", 1.6)
    decoder, conditioner, base, opt, alpha, identity = build_spconv(settings, device)
    identity["storage"] = getattr(args, "storage", "fog_B_fixed_aeva20")
    identity["training"].update(input_channels=277, fault_probability="fog_XGB_scene_oof",
        min_voxels=6, radius_m=radius, cutoff=cutoff, selection="EMA_fault_area_iou_at_0.5",
        max_epochs=MAX_EPOCHS, patience=PATIENCE, gate_plan=sha256(args.cache/"ready.json"),
        assignments=ready["plan"]["assignments"], implementation=[sha256(Path(__file__).with_name(k+".py"))
        for k in ("train_experiment_b","experiment_b_eval","radius_model","radius_eval","run_radius")])
    if "level" in ready["plan"]:
        identity["training"].update(radar_sweeps=ready["plan"]["radar_sweeps"],
            fog_level=ready["plan"]["level"], conditioning_radius_m=ready["plan"]["conditioning_radius_m"],
            activation_checkpoint=settings.activation_checkpoint,
            rows_sha256=sha256(Path(__file__).with_name("l4_train.py")))
    net = ProbabilityR2(base)
    fast = FaultInputs(conditioner.eval(), batched=True)
    decoder.eval()
    optimizer = torch.optim.AdamW(net.parameters(), lr=settings.lr, weight_decay=.01)
    ema = ema_copy(net, optimizer, device, settings.ema_decay)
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
    print(f"{name} | R2 from scratch | XGBoost @{cutoff:.4f} | {radius} m | EMA validation fault-area IoU @0.5"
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
        require(shutil.disk_usage(folder).free > 2**30, "Low SSD2 space. Free space and resume.")
        epoch = len(history)+1
        torch.manual_seed(SEED+epoch)
        train.sampler.generator.manual_seed(SEED+epoch)
        started = time.monotonic()
        source = train
        if "level" in ready["plan"]:
            nonempty = ([r for r in rows if len(r["fine_zyx"])] for rows in train)
            source = (batch for batch in nonempty if batch)
        stream = batches(source, opt, args.sites)
        try:
            stats = core._epoch(stream, decoder, net, optimizer, alpha, device, opt, epoch,
                    label=f"{name} train {epoch:02d}", conditioner=fast, batch_total=len(train), timing_limit=0)
        finally:
            stream.close()
        scores = evaluate(val, ema, decoder, fast, alpha, opt, device)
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
        extra = (f"L0 false additions {r['groups']['L0']['false_additions']:,}" if "L0" in r["groups"]
                 else f"in-gate NG {r['in_gate_ng_iou'] or 0:.3%} | gate recall {r['gate_recall']:.3%}")
        print(f"{name} epoch {epoch} | train MSE {stats['x0_mse']:.5f} WBCE {stats['generated_bce']:.5f}"
              f" | val MSE {scores['x0_mse']:.5f} WBCE {scores['wbce']:.5f} | EMA @0.5 scene {r['scene_iou']:.3%}"
              f" fault {metric:.3%} | {extra}"
              f" | best {best['score']:.3%} epoch {best['epoch']} | stale {epoch-best['epoch']}/{PATIENCE}"
              f" | {time.monotonic()-started:.1f}s")

    del train
    ema.load_state_dict(best["model"])
    print(f"Selected EMA epoch {best['epoch']} | calibrating occupancy on validation only")
    validation = evaluate(val, ema, decoder, fast, alpha, opt, device, sweep=True, out=folder)
    del val
    threshold = round(1000*validation["best_grid"]["threshold"])
    test = evaluate(loader(args,"test"), ema, decoder, fast, alpha, opt, device, selected=threshold, out=folder)
    _atomic(result, _json(dict(epoch=best["epoch"], checkpoint=str(best_path), xgb_cutoff=cutoff,
        assignments=ready["plan"]["assignments"], validation=validation, test=test)))
    for name in ("fixed", "validation_selected"):
        report("test", name, test[name])
    print("Results", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("work","fog","cache","out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--sites", type=int, default=220000)
    main(p.parse_args())
