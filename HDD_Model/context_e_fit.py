"""Fit a few cached training views repeatedly and measure raw, EMA and noise sensitivity."""

import argparse
import math
import random
import tempfile
from copy import copy
from pathlib import Path

import torch

from .audit_aura import checkpoint
from .audit_cache import csv_rows, require, side
from .compare_thresholds import scene_map
from .occupancy_diagnostics import TransferredThreshold
from .shards import write_json
from .ssd_cache import IndexedRows
from .train import build_spconv, track_ema, validation_bce


def sample_indices(records, count, seed):
    """Two side-balanced sets from distinct training scenes, one view per scene."""
    rng = random.Random(seed)
    scenes = scene_map(records)
    buckets = {"front": [], "rear": []}
    for i, (_, fid, *_) in enumerate(records):
        buckets[side(fid)].append((i, scenes[fid]))
    for group in buckets.values():
        rng.shuffle(group)
    used, selections = set(), []
    for _ in range(2):
        picked = []
        for j in range(count):
            values = buckets[("front", "rear")[j % 2]]
            while values and values[-1][1] in used:
                values.pop()
            require(values, "Need more distinct training scenes for that subset size")
            idx, scene = values.pop()
            used.add(scene)
            picked.append(idx)
        selections.append(picked)
    return selections


def batches(views, batch, seed=None):
    rows = list(views)
    if seed is not None:
        random.Random(seed).shuffle(rows)
    return [rows[i:i+batch] for i in range(0, len(rows), batch)]


def score(m, net, views, name, step, seed):
    from scripts.train_stage2_minkowski_completion import _evaluate
    opt = copy(m.options)
    opt.seed = seed
    net.eval()
    collector = TransferredThreshold(.527, m.device)
    stats = _evaluate(batches(views, opt.batch_size), m.decoder, net, m.alpha, m.device, opt,
                      split=name, threshold=.5, conditioner=m.conditioner, include_bce=True,
                      include_forward_mse=True, collect_additions=collector)
    counts = collector.summarize(stats)
    require(stats["missing_cell_additions"]["frames"] == len(views), "Incomplete subset evaluation")
    locked = counts["validation_selected"]
    return dict(updates=step, sample=name, seed=seed, iou_05=counts["fixed"]["iou"],
                iou_0527=locked["iou"], precision=locked["precision"], recall=locked["recall"],
                wbce=validation_bce(stats, opt.occupied_weight), x0_mse=stats["x0_mse"],
                **{k:locked[k] for k in ("tp", "fp", "fn")})


def fit(work, out, device, views=16, updates=1000, interval=100, epoch=24, mse_weight=1., fresh=False):
    from scripts.train_stage2_minkowski_completion import _epoch
    require(min(views, updates, interval) > 0 and math.isfinite(mse_weight) and mse_weight > 0,
            "Counts and MSE weight must be positive")
    m = checkpoint(work, "Context_E", device, out, epoch=epoch)
    a, opt = m.args, m.options
    require(views % 2 == 0 and views % a.batch_size == 0,
            "Use an even number of views divisible by the original batch size")
    per_pass = views // a.batch_size
    require(updates % per_pass == 0 and interval % per_pass == 0, "Use whole passes for updates and interval")
    if fresh:
        torch.manual_seed(a.seed)
        m.net = build_spconv(a, device)[2]
    if a.activation_checkpoint:
        m.net.k_reuse = True
    opt.mse_weight = mse_weight
    data = IndexedRows(a.cache, a.ssd_index, "train", "stage2", a.seed)
    indices = sample_indices(data.records, views, a.seed)
    train, control = [[data[i] for i in subset] for subset in indices]
    scene = scene_map(data.records)
    csv_rows(out / "views.csv", [dict(subset=name, frame=v["frame_id"], scene=scene[v["frame_id"]],
                                     side=side(v["frame_id"]), fault=v["fault_kind"])
                                 for name, group in (("fit", train), ("control", control)) for v in group])
    optimizer = torch.optim.AdamW(m.net.parameters(), lr=a.lr, weight_decay=.01)
    ema = track_ema(m.net, optimizer, device, a.ema_decay)
    init = "fresh denoiser" if fresh else f"EMA epoch {epoch}"
    write_json(out / "settings.json", dict(views=views, updates=updates, interval=interval, init=init,
               mse_weight=mse_weight, lr=a.lr, batch=a.batch_size, ema=a.ema_decay, seed=a.seed))
    print(f"Context E | {init} | {views} fit + {views} control views from train | "
          f"{updates} updates | fresh AdamW | {mse_weight:g} MSE + WBCE | {out}")
    rows = []

    def report(step):
        measurements = [
            score(m, m.net, train, "fit", step, a.seed),
            score(m, ema, train, "fit_ema", step, a.seed),
            score(m, m.net, train, "fit_other_noise", step, a.seed + 500000),
            score(m, m.net, control, "control", step, a.seed)]
        rows.extend(measurements)
        csv_rows(out / "learning_curve.csv", rows)
        raw, avg, other, ref = measurements
        print(f"Updates {step:4d} | raw IoU @0.5 {raw['iou_05']:.2%} | @0.527 {raw['iou_0527']:.2%} | "
              f"EMA {avg['iou_0527']:.2%} | other noise {other['iou_0527']:.2%} | "
              f"control {ref['iou_0527']:.2%} | WBCE {raw['wbce']:.5f} | x0 MSE {raw['x0_mse']:.6f}", flush=True)

    report(0)
    for i in range(1, updates // per_pass + 1):
        ep = i if fresh else epoch + i
        torch.manual_seed(a.seed + ep)
        stats = _epoch(batches(train, a.batch_size, a.seed + ep), m.decoder, m.net, optimizer,
                       m.alpha, device, opt, ep, label=f"Fit pass {i}", conditioner=m.conditioner,
                       batch_total=per_pass, timing_limit=0)
        require(stats["frames"] == views, "Incomplete fit pass")
        step = i * per_pass
        if step % interval == 0 or step == updates:
            report(step)
    top = max((r for r in rows if r["sample"] == "fit"), key=lambda r:r["iou_0527"])
    print(f"Peak sampled fit IoU @0.527 {top['iou_0527']:.2%} after {top['updates']} updates")
    print(f"Training-only diagnostic. No production weights changed. Results in {out}")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--views", type=int, default=16)
    p.add_argument("--updates", type=int, default=1000)
    p.add_argument("--interval", type=int, default=100)
    p.add_argument("--mse-weight", type=float, default=1.)
    p.add_argument("--fresh", action="store_true", help="Initialize the denoiser from scratch")
    args = p.parse_args()
    require(torch.cuda.is_available(), "Use the Stage II CUDA environment")
    torch.set_num_threads(1)
    folder = args.work / "diagnostics"
    folder.mkdir(exist_ok=True)
    destination = Path(tempfile.mkdtemp(prefix="context-E-fit-", dir=folder))
    fit(**vars(args), out=destination, device=torch.device("cuda"))
