"""Evaluate the four clean estimates on the actual Context E inference trajectory."""

from collections import defaultdict

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from .audit_cache import csv_rows, require, side
from .compare_thresholds import paired_deltas, scene_map
from .occupancy_diagnostics import metrics_at
from .shards import make_loader, write_json

GRID = (np.arange(1001) / 1000).astype(np.float32)
TIMES = (999, 666, 333, 0)


def validation_cutoff(hist):
    # Column k counts scores that pass exactly k thresholds, including equality.
    tp, fp = np.cumsum(hist[:, :0:-1], axis=1)[:, ::-1]
    return int(np.argmax(tp / np.maximum(hist[0].sum() + fp, 1))) / 1000


def transitions(a, b, y):
    return dict(recovered_fn=int((~a & b & y).sum()), lost_tp=int((a & ~b & y).sum()),
                removed_fp=int((a & ~b & ~y).sum()), new_fp=int((~a & b & ~y).sum()))


@torch.no_grad()
def step_batch(m, rows):
    from scripts import train_stage2_minkowski_completion as stage
    # Hold the cached active sites fixed. No clean values are passed to the sampler.
    inputs = [{k: row[k] for k in ("frame_id", "fine_zyx", "filtered_radar", "faulty_xyz")}
              for row in rows]
    opt, device = m.options, m.device
    prepared = stage._prepare(inputs, m.decoder, device, training_target=False, conditioner=m.conditioner)
    fine, parents, _, _, faulty, present, radar, _, measured = prepared
    require(fine is parents, "Context E requires stride-one batched inputs")
    previous = []
    final = stage._sample(
        m.net, parents, faulty / opt.latent_scale, present, radar, m.alpha,
        [row["frame_id"] for row in inputs], steps=opt.validation_steps, seed=opt.seed,
        gradient_steps=0, prediction_type="x0", x0_clip=opt.x0_clip,
        site_counts=[len(row["fine_zyx"]) for row in inputs],
        scene_maps=m.conditioner.scene_maps(inputs, device), intermediate_x0=previous)
    require(len(previous) == 3, "Expected four clean estimates from one DDIM trajectory")
    estimates = [*previous, final]
    valid = ~measured

    def decode(estimate):
        code = stage.diffusion_to_lidar(m.net, estimate)
        decoded = stage.decode_codes(m.decoder, parents, code * opt.latent_scale)
        require(decoded.coordinates is fine, "Unexpected decoder site order")
        return decoded.logits[valid].float()

    logits = torch.stack([decode(x) for x in estimates], 1)
    clean = m.conditioner.clean_cells(rows, device)
    target, occupied = stage._clean_target_codes(rows, m.decoder, clean, parents)
    require(torch.equal(occupied, m.conditioner.occupied(rows, fine, device, "radar_target_xyz")),
            "Different clean encoder and occupancy targets")
    truth = occupied[valid]
    target = target / opt.latent_scale
    err = torch.stack([(stage.diffusion_to_lidar(m.net, x) - target).square().mean(1)[valid]
                       for x in estimates], 1)
    bce = F.binary_cross_entropy_with_logits(logits, truth[:, None].expand_as(logits).float(), reduction="none")
    require(bool(torch.isfinite(logits).all() & torch.isfinite(err).all()), "Nonfinite step outputs")
    return (parents[valid, 0].cpu().numpy(), truth.cpu().numpy(), logits.sigmoid().cpu().numpy(),
            bce.cpu().numpy(), err.cpu().numpy())


def score_steps(m, split, cutoff, out, workers, thresholds=None):
    """Fit cutoffs on validation only. Paired comparisons always use the same common cutoffs."""
    require(split in ("val", "test") and (thresholds is None) == (split == "val"),
            "Step thresholds must come from validation")
    a = m.args
    m.net.eval()
    loader = make_loader(a.cache, split, a.batch_size, workers=workers, seed=a.seed, index=a.ssd_index)
    scenes = scene_map(loader.dataset.records)
    hist = np.zeros((4, 2, len(GRID) + 1), np.int64)
    totals = np.zeros((4, 7), np.float64)
    views, changes = [], []
    paired = [defaultdict(lambda: np.zeros(6, np.int64)) for _ in TIMES]
    seen = set()
    for rows in tqdm(loader, desc=f"Decode all four steps | {split}", unit="batch"):
        ids, y, p, bce, mse = step_batch(m, rows)
        require((np.diff(ids) >= 0).all(), "Unexpected batch order")
        offsets = np.r_[0, np.cumsum(np.bincount(ids, minlength=len(rows)))]
        for col in range(4):
            if split == "val":
                passing = np.searchsorted(GRID, p[:, col], side="right")
                for j, mask in enumerate((y, ~y)):
                    hist[col, j] += np.bincount(passing[mask], minlength=len(GRID)+1)
            else:
                selected = p[:, col] >= np.float32(thresholds[col])
                totals[col, 4:] += [(selected & y).sum(), selected.sum(), y.sum()]
        totals[:, :4] += np.stack([values[mask].sum(0, dtype=np.float64)
                                    for values in (mse, bce) for mask in (y, ~y)], axis=1)
        for i, row in enumerate(rows):
            fid = row["frame_id"]
            require(fid not in seen, f"Duplicate view {fid}")
            seen.add(fid)
            sl = slice(offsets[i], offsets[i+1])
            truth = y[sl]
            n, pos = len(truth), int(truth.sum())
            common, fixed = p[sl] >= np.float32(cutoff), p[sl] >= .5
            meta = dict(view=fid, scene=scenes[fid], side=side(fid), fault=row["fault_kind"])
            for col in range(4):
                pred = common[:, col]
                tp, count = int((pred & truth).sum()), int(pred.sum())
                ft = int((fixed[:, col] & truth).sum())
                paired[col][scenes[fid]] += [n, pos, ft, int(fixed[:, col].sum()) - ft, tp, count-tp]
                views.append(dict(**meta, step=col+1, sites=n, **metrics_at(cutoff, tp, count, pos)))
                if col:
                    changes.append(dict(**meta, step=col+1,
                                        **transitions(common[:, col-1], pred, truth)))
    require(seen == scenes.keys() and seen, f"Incomplete {split} trajectory coverage")
    summary = []
    for col, t in enumerate(TIMES):
        n, pos, ft, ff, tp, fp = np.sum(list(paired[col].values()), axis=0).tolist()
        require(0 < pos < n, "Need both positive and negative targets")
        pm, nm, pb, nb = totals[col, :4].tolist()
        if split == "val":
            threshold = validation_cutoff(hist[col])
            idx = int(round(threshold * 1000)) + 1
            hits, extra = hist[col, :, idx:].sum(1).tolist()
            tuned = metrics_at(threshold, hits, hits + extra, pos)
        else:
            tuned = metrics_at(thresholds[col], *map(int, totals[col, 4:]))
        pooled = metrics_at(cutoff, tp, tp + fp, pos)
        item = dict(step=col+1, timestep=t, fixed_iou=metrics_at(.5, ft, ft+ff, pos)["iou"],
                    **pooled, own_val_cutoff=tuned["threshold"], own_val_iou=tuned["iou"],
                    mse=(pm+nm)/n, occupied_mse=pm/pos, empty_mse=nm/(n-pos),
                    occupied_bce=pb/pos, empty_bce=nb/(n-pos),
                    wbce=(pb*m.options.occupied_weight+nb)/n)
        if col:
            item.update({k:sum(r[k] for r in changes if r["step"] == col+1)
                         for k in ("recovered_fn", "lost_tp", "removed_fp", "new_fp")})
        summary.append(item)
        print(f"{split} step {col+1} | MSE {item['mse']:.6f} | WBCE {item['wbce']:.5f} | "
              f"IoU @{cutoff:.3f} {pooled['iou']:.3%} | @{tuned['threshold']:.3f} {tuned['iou']:.3%}")
    delta = paired_deltas(paired[2], paired[3])
    output = dict(steps=summary, step4_minus_step3=delta, views=len(seen), cutoff=cutoff)
    csv_rows(out / f"{split}_steps.csv", summary)
    csv_rows(out / f"{split}_step_views.csv", views)
    csv_rows(out / f"{split}_changes.csv", changes)
    write_json(out / f"{split}_steps.json", output)
    return output
