"""Pooled AURA occupancy diagnostics and validation-only threshold selection."""

import argparse
import csv
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from .gradient_probe import checkpoint_settings
from .shards import make_loader, write_json
from .train import build_spconv, sha256


def ranking(positive, negative):
    """Exact trapezoidal PR area and stepwise AP from sorted ascending scores.

    Only thresholds crossing positives change recall. Include all tied negatives
    in the same step, and use the precision immediately before each step.
    """
    scores, counts = np.unique(positive, return_counts=True)
    if not len(scores):
        return None, None
    tp = np.cumsum(counts[::-1], dtype=np.int64)[::-1]
    area = ap = 0.
    for start in range(0, len(scores), 250000):
        s = slice(start, start + 250000)
        fp = len(negative) - negative.searchsorted(scores[s], side="left")
        fp_before = len(negative) - negative.searchsorted(scores[s], side="right")
        tp_before = tp[s] - counts[s]
        n = tp_before + fp_before
        before = np.divide(tp_before, n, out=np.ones(len(n)), where=n > 0)
        after = tp[s] / (tp[s] + fp)
        ap += float(np.sum(counts[s] * after))
        area += float(np.sum(counts[s] * (before + after) / 2))
    return area / len(positive), ap / len(positive)


def threshold_curve(positive, negative):
    grid = np.arange(1001) / 1000
    thresholds = grid.astype(np.float32)
    tp = len(positive) - positive.searchsorted(thresholds)
    fp = len(negative) - negative.searchsorted(thresholds)
    rows = []
    for threshold, hits, extra in zip(grid.tolist(), tp.tolist(), fp.tolist()):
        rows.append(metrics_at(threshold, hits, hits + extra, len(positive)))
    return rows


def bins(positive, negative, count):
    edges = np.linspace(0, 1, count + 1)
    starts = [a.searchsorted(edges.astype(np.float32)) for a in (positive, negative)]
    for start, a in zip(starts, (positive, negative)):
        start[-1] = len(a)  # 1.0 belongs in the last bin
    for i in range(count):
        p, n = [a[j[i]:j[i+1]] for a, j in zip((positive, negative), starts)]
        yield i, float(edges[i]), float(edges[i+1]), p, n


def calibration(positive, negative):
    """Occupancy ECE, weighted by voxel count over 20 equal-width bins."""
    error, rows = 0., []
    for _, low, high, p, n in bins(positive, negative, 20):
        count = len(p) + len(n)
        total = float(p.sum(dtype=np.float64) + n.sum(dtype=np.float64))
        error += abs(total - len(p))
        rows.append(dict(low=low, high=high, count=count,
                         mean_probability=total/count if count else None,
                         occupied_fraction=len(p)/count if count else None))
    return error / (len(positive) + len(negative)), rows


def distributions(positive, negative):
    hist = []
    for i, low, high, p, n in bins(positive, negative, 100):
        tp, tn, fp, fn = (0, len(n), 0, len(p)) if i < 50 else (len(p), 0, len(n), 0)
        hist.append(dict(low=low, high=high, tp=tp, tn=tn, fp=fp, fn=fn,
                         correct=tp+tn, incorrect=fp+fn))
    ip, inn = positive.searchsorted(.5), negative.searchsorted(.5)
    groups = dict(tp=positive[ip:], fn=positive[:ip], fp=negative[inn:], tn=negative[:inn])
    summary = {}
    for name, a in groups.items():
        summary[name] = {"count": len(a)}
        if len(a):
            quantiles = a[np.rint((len(a)-1)*np.array([.1, .5, .9])).astype(int)]
            summary[name].update(mean=float(a.mean(dtype=np.float64)),
                                 **dict(zip(("p10", "p50", "p90"), quantiles.tolist())))
    return summary, hist


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class Scores:
    def __init__(self):
        self.positive, self.negative = [], []

    def __call__(self, probability, target):
        p = probability.detach().float().cpu().numpy().reshape(-1)
        y = target.detach().bool().cpu().numpy().reshape(-1)
        self.positive.append(p[y])
        self.negative.append(p[~y])

    def summarize(self, output, validation):
        pos = np.concatenate(self.positive)
        self.positive.clear()
        neg = np.concatenate(self.negative)
        self.negative.clear()
        if not len(pos) or not len(neg):
            raise RuntimeError("Validation needs both positive and negative gate sites")
        pos.sort()
        neg.sort()
        curve = threshold_curve(pos, neg)
        fixed = curve[500]
        ref = validation["missing_cell_additions"]
        if (fixed["tp"], fixed["tp"] + fixed["fp"], len(pos)) != (
                ref["exact_tp"], ref["predicted"], ref["eligible_target"]):
            raise RuntimeError("Diagnostic counts disagree with trainer at 0.5")
        auc, ap = ranking(pos, neg)
        ece, reliability = calibration(pos, neg)
        groups, hist = distributions(pos, neg)
        save_csv(output / "thresholds.csv", curve)
        save_csv(output / "calibration.csv", reliability)
        save_csv(output / "probabilities.csv", hist)
        return dict(eligible_voxels=len(pos) + len(neg), positives=len(pos),
                    pr_auc=auc, average_precision=ap, ece_20=ece, fixed=fixed,
                    best_grid=max(curve, key=lambda row: row["iou"]), probabilities=groups)


def metrics_at(threshold, tp, predicted, target):
    fp = predicted - tp
    return dict(threshold=threshold, tp=tp, fp=fp, fn=target-tp,
                precision=tp / max(predicted, 1), recall=tp / max(target, 1),
                iou=tp / max(target + fp, 1))


class TransferredThreshold:
    """Score one preselected threshold alongside the standard 0.5 test pass."""
    def __init__(self, threshold, device):
        self.threshold = threshold
        self.counts = torch.zeros(3, dtype=torch.long, device=device)

    def __call__(self, probability, target):
        predicted = probability >= self.threshold
        self.counts += torch.stack(((predicted & target).sum(), predicted.sum(), target.sum()))

    def summarize(self, test):
        ref = test["missing_cell_additions"]
        tp, predicted, target = self.counts.tolist()
        if target != ref["eligible_target"]:
            raise RuntimeError("Test target counts differ between thresholds")
        return dict(fixed=metrics_at(.5, ref["exact_tp"], ref["predicted"], target),
                    validation_selected=metrics_at(self.threshold, tp, predicted, target))


def report_thresholds(folder, selected, validation, test):
    report = dict(checkpoint_epoch=selected["epoch"], selection=selected["iou_selection"],
                  training=selected["identity"]["training"], validation=validation, test=test)
    path = folder / "threshold_results.json"
    write_json(path, report)
    print(f"Best epoch {selected['epoch']} | validation PR-AUC {validation['pr_auc']:.5f}")
    print("Exact in-gate metrics | threshold | IoU | precision | recall")
    for split, scores in (("val", validation), ("test", test)):
        for key in ("fixed", "best_grid" if split == "val" else "validation_selected"):
            row = scores[key]
            print(f"{split} {key} | {row['threshold']:.3f} | {row['iou']:.2%} | "
                  f"{row['precision']:.2%} | {row['recall']:.2%}")
    print(f"Threshold report saved to {path}")


def evaluate_snapshot(work, path, key, label, folder, inputs, workers, device):
    from scripts.train_stage2_minkowski_completion import _evaluate

    saved = torch.load(path, map_location="cpu", weights_only=False)
    identity, epoch = saved["identity"], saved["epoch"]
    args = checkpoint_settings(work, identity)
    decoder, conditioner, model, options, alpha, expected = build_spconv(args, device)
    if expected != identity or args.forward_timestep != 999 or not args.equal_loss_weights:
        raise ValueError(f"Unexpected cache, encoders or training settings for {path}")
    if label.endswith("EMA") != (key == "ema_model" or saved.get("weights") == "ema"):
        raise ValueError(f"Unexpected weight type for {label} at {path}")
    if "best" in label and epoch != saved["iou_selection"]["epoch"]:
        raise ValueError(f"Wrong selection epoch in {path}")
    previous = saved["best_val_iou"] if "best" in label else None
    model.load_state_dict(saved[key])
    del saved
    if inputs != "original":
        from .fast_spconv import FastInputs
        conditioner = FastInputs(conditioner, batched=inputs == "batched")
    val = make_loader(args.cache, "val", args.batch_size, workers=workers, seed=args.seed, index=args.ssd_index)
    print(f"{label} | epoch {epoch} | {len(val.dataset):,} validation views | {key} in {path}")
    scores = Scores()
    validation = _evaluate(val, decoder, model, alpha, device, options, threshold=.5, split="val",
                           conditioner=conditioner, include_bce=True, collect_additions=scores)
    if validation["validation_frames"] != len(val.dataset) or not len(val.dataset):
        raise RuntimeError("Incomplete AURA validation")
    print("Computing pooled precision-recall area, calibration and threshold sweep...")
    folder.mkdir()
    stats = scores.summarize(folder, validation)
    report = dict(label=label, epoch=epoch, path=str(path), sha256=sha256(path), state_key=key,
                  identity=identity, validation=validation, inputs=inputs, **stats)
    write_json(folder / "metrics.json", report)
    fixed, best = stats["fixed"], stats["best_grid"]
    if previous is not None and abs(fixed["iou"] - previous) > 1e-4:
        print(f"Warning: checkpoint recorded {previous:.4%}, rescored {fixed['iou']:.4%}")
    print(f"IoU @0.5 {fixed['iou']:.2%} | P/R {fixed['precision']:.2%}/{fixed['recall']:.2%} | "
          f"best grid IoU {best['iou']:.2%} @ {best['threshold']:.3f}")
    print(f"PR-AUC {stats['pr_auc']:.5f} | AP {stats['average_precision']:.5f} | ECE {stats['ece_20']:.5f}")
    print("Predicted occupancy probability by outcome at 0.5")
    for name, group in stats["probabilities"].items():
        detail = (f"mean {group['mean']:.4f} | p10/50/90 {group['p10']:.4f}/"
                  f"{group['p50']:.4f}/{group['p90']:.4f}") if group["count"] else ""
        print(f"  {name.upper()} {group['count']:,} | {detail}")
    return report


def run(work, inputs, workers, device):
    base = work / "diagnostics"
    base.mkdir(exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="BC-validation-", dir=base))
    print(f"Results in {output} | inputs {inputs}")
    print("BCE uses the training validation mask, including ground-only negatives. "
          "Other metrics use unobserved in-gate sites. All targets exclude ground.")
    b = work / "aeva20_5_5_100_x0_t999_B_equal/models/spconv"
    c = work / "aeva20_5_5_100_x0_t999_C_equal_ema/models/spconv"
    best = "best_in_gate_iou.ckpt"
    jobs = [("B_best", b / best, "model"), ("B_last", b / "last.ckpt", "model"),
            ("C_best_EMA", c / best, "model"), ("C_last_EMA", c / "last.ckpt", "ema_model"),
            ("C_last_raw", c / "last.ckpt", "model")]
    summary = []
    reference = None
    for label, path, key in jobs:
        r = evaluate_snapshot(work, path, key, label, output / label, inputs, workers, device)
        v, fixed, peak = r["validation"], r["fixed"], r["best_grid"]
        signature = (r["identity"]["dataset"], r["identity"]["training"]["seed"],
                     v["validation_frames"], r["eligible_voxels"], r["positives"])
        if reference is not None and signature != reference:
            raise RuntimeError("Validation sets, seed or gate populations differ across runs")
        reference = signature
        summary.append(dict(run=label, epoch=r["epoch"], pr_auc=r["pr_auc"], ap=r["average_precision"],
                            ece=r["ece_20"], bce=v["validation_generated_bce"],
                            occupied_bce=v["validation_occupied_bce"], empty_bce=v["validation_empty_bce"],
                            iou=fixed["iou"], precision=fixed["precision"], recall=fixed["recall"],
                            best_grid_iou=peak["iou"], threshold=peak["threshold"]))
        save_csv(output / "summary.csv", summary)
    print("Run           Epoch  PR-AUC     AP     ECE      BCE  Occ BCE  Emp BCE   IoU@.5  Grid IoU  Threshold")
    for s in summary:
        print(f"{s['run']:14} {s['epoch']:3d}  {s['pr_auc']:.4f}  {s['ap']:.4f}  {s['ece']:.4f}  "
              f"{s['bce']:.5f}  {s['occupied_bce']:.5f}  {s['empty_bce']:.5f}  "
              f"{s['iou']:7.2%}  {s['best_grid_iou']:8.2%}    {s['threshold']:.3f}")
    print(f"Validation only. No threshold or checkpoint changes. Results in {output}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--inputs", choices=("original", "serial", "batched"), default="original")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    run(args.work, args.inputs, args.workers, torch.device("cuda"))
