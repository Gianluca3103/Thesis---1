"""Score AURA Context checkpoints once on test at the saved validation cutoff."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile

import numpy as np
import torch
from tqdm import tqdm

from models.radar_lidar_stage2.eligible_occupancy_metrics import _wide_tolerance_matching
from .audit_cache import LOW, SIZE, csv_rows, keys, occupancy, read, require, side
from .compare_thresholds import PREFIX, paired_deltas, scene_map
from .fast_spconv import FastInputs
from .gradient_probe import checkpoint_settings
from .scene_context import RADAR_CONTEXTS
from .occupancy_diagnostics import metrics_at
from .shards import make_loader, write_json
from .train import CONTEXT_CONTROLS, build_spconv, sha256


RADII = (0.2, 0.5, 1.0)


def score_view(view):
    fid, predicted, target, exact = view
    limit = min(len(predicted), len(target))
    row = dict(view=fid, side=side(fid), predicted=len(predicted), target=len(target), exact=exact)
    previous = exact
    left, right = [LOW + (xyz + .5) * SIZE for xyz in (predicted, target)]
    for radius in RADII:
        # Use the same unit-capacity maximum-flow matcher at every radius.
        # Recompute the assignment: fixing exact pairs can hide augmenting paths.
        matched = limit if previous == limit else _wide_tolerance_matching(left, right, radius + 1e-9)
        require(previous <= matched <= limit, f"Invalid match count for {fid} at {radius} m")
        row[f"{radius:g}m"] = previous = matched
    return row


def pooled(rows, threshold):
    predicted = sum(row["predicted"] for row in rows)
    target = sum(row["target"] for row in rows)
    return {key: metrics_at(threshold, sum(r[key] for r in rows), predicted, target)
            for key in ["exact", *(f"{m:g}m" for m in RADII)]}


def export_rows(out, rows):
    """Keep empty unions blank in per-view CSVs. Aggregate IoU uses pooled counts."""
    for row in rows:
        for key in ["exact", *(f"{m:g}m" for m in RADII)]:
            union = row["predicted"] + row["target"] - row[key]
            row["iou_" + key] = row[key] / union if union else None
    csv_rows(out / "views.csv", rows)
    for direction in ("front", "rear"):
        csv_rows(out / f"{direction}.csv", [r for r in rows if r["side"] == direction])


class ViewCollector:
    def __init__(self, threshold):
        self.threshold = threshold
        self.views = {}
        self.counts = {}

    def collect(self, rows, batch_ids, probability, target):
        b = batch_ids.long().cpu().numpy()
        pred = (probability >= self.threshold).cpu().numpy()
        fixed = (probability >= .5).cpu().numpy()
        truth = target.bool().cpu().numpy()
        require(len(b) == len(pred) == len(truth) and (np.diff(b) >= 0).all(), "Unexpected batch order")
        offsets = np.r_[0, np.cumsum(np.bincount(b, minlength=len(rows)))]
        require(len(offsets) == len(rows) + 1, "Invalid batch indices")
        for i, row in enumerate(rows):
            fid = row["frame_id"]
            require(fid not in self.views, f"Duplicate test view {fid}")
            sl = slice(offsets[i], offsets[i+1])
            p, y = pred[sl], truth[sl]
            # Batched FastInputs preserves the original gate order. The trainer
            # drops measured cells before calling this collector.
            xyz = row["fine_zyx"].numpy()[:, ::-1]
            if len(xyz) != len(y):
                xyz = xyz[~occupancy(row["faulty_xyz"])[keys(xyz)]]
            require(len(xyz) == len(y), f"Gate and score count mismatch at {fid}")
            tp = int((p & y).sum())
            self.views[fid] = (fid, xyz[p].astype(np.int16), xyz[y].astype(np.int16), tp)
            self.counts[fid] = [len(y), int(y.sum()), int((fixed[sl] & y).sum()),
                                int((fixed[sl] & ~y).sum()), tp, int(p.sum()) - tp]

    def scene_counts(self, scenes):
        require(scenes.keys() == self.counts.keys(), "Different test views in index and predictions")
        totals = {}
        for fid, counts in self.counts.items():
            scene = scenes[fid]
            totals.setdefault(scene, np.zeros(6, dtype=np.int64))
            totals[scene] += counts
        return {key: value.tolist() for key, value in totals.items()}


def evaluate(work, variant, epoch, device, workers=2, matchers=4, expect_cutoff=None, output=None):
    from scripts.train_stage2_minkowski_completion import _evaluate

    tag = "Context_" + variant
    directory = work / (PREFIX + tag) / "models/spconv"
    previous = read(directory / "threshold_results.json")
    if epoch is None:
        epoch = previous["checkpoint_epoch"]
    cutoff = previous["validation"]["best_grid"]["threshold"]
    require(0 <= cutoff <= 1 and (expect_cutoff is None or abs(cutoff - expect_cutoff) < 1e-8),
            f"Unexpected validation cutoff {cutoff}")
    path = directory / "best_in_gate_iou.ckpt"
    if not path.is_file():
        path = work.parent / "Gianluca" / (tag + ".ckpt")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    identity, selection = saved["identity"], saved["iou_selection"]
    require(saved["epoch"] == selection["epoch"] == previous["checkpoint_epoch"] == epoch
            and identity["training"]["ablation"] == tag and identity["training"]["scene_context"] == variant
            and previous["training"] == identity["training"] and selection == previous["selection"]
            and saved.get("weights") == selection.get("weights") == "ema"
            and selection["objective"] == "in_gate" and selection["threshold"] == .5,
            f"Checkpoint or threshold report does not match {tag} EMA epoch {epoch}")
    args = checkpoint_settings(work, identity)
    decoder, cond, net, options, alpha, expected = build_spconv(args, device)
    require(expected == identity, "Cache, model settings or frozen encoders differ from training")
    net.load_state_dict(saved["model"], strict=True)
    del saved
    loader = make_loader(args.cache, "test", args.batch_size, workers=workers, seed=args.seed, index=args.ssd_index)
    expected_views = sum(s["count"] for s in read(args.cache / "manifest.json")["splits"]["test"])
    require(len(loader.dataset) == expected_views > 0, "Incomplete test index")
    print(f"{tag} EMA epoch {epoch} | {expected_views:,} test views | saved validation cutoff {cutoff:.3f}")
    collector = ViewCollector(cutoff)
    result = _evaluate(loader, decoder, net, alpha, device, options, threshold=cutoff, split="test",
                       conditioner=FastInputs(cond, batched=True), include_bce=False,
                       collect_views=collector.collect)["missing_cell_additions"]
    require(result["frames"] == len(collector.views) == expected_views, "Incomplete test inference")
    scenes = collector.scene_counts(scene_map(loader.dataset.records))
    _, positives, tp, fp, _, _ = np.sum(list(scenes.values()), axis=0).tolist()
    fixed = metrics_at(.5, tp, tp + fp, positives)
    del loader
    reference = previous["test"]["validation_selected"]
    print(f"Exact in-gate IoU {result['iou']:.4%} | previous test report {reference['iou']:.4%}")
    if abs(result["iou"] - reference["iou"]) > .0001:
        print("WARNING: exact IoU differs from the original test report by more than 0.01 pp.")
    with ThreadPoolExecutor(max_workers=matchers) as pool:
        rows = list(tqdm(pool.map(score_view, collector.views.values()), total=expected_views,
                         desc="One-to-one matching at 0.2, 0.5 and 1 m", unit="view"))
    groups = {"all": pooled(rows, cutoff)}
    for direction in ("front", "rear"):
        subset = [r for r in rows if r["side"] == direction]
        if subset:
            groups[direction] = pooled(subset, cutoff)
    exact = groups["all"]["exact"]
    require((exact["tp"], exact["tp"] + exact["fp"], exact["tp"] + exact["fn"]) ==
            (result["exact_tp"], result["predicted"], result["eligible_target"]),
            "Exact pooled counts differ from the original evaluator")
    if output is None:
        base = work / "diagnostics"
        base.mkdir(exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix=f"tolerance-{tag}-epoch{epoch}-", dir=base))
    else:
        out = output / tag
        out.mkdir()
    export_rows(out, rows)
    counts = {"all": len(rows), **{k: sum(r["side"] == k for r in rows) for k in ("front", "rear")}}
    write_json(out / "test_iou.json", dict(checkpoint=str(path), sha256=sha256(path), epoch=epoch,
               test_views=expected_views, view_counts=counts, cutoff_from_validation=cutoff,
               reference_exact_iou=reference["iou"], fixed=fixed, scene_counts=scenes,
               scene_columns=["sites", "positive", "tp_fixed", "fp_fixed", "tp_val", "fp_val"],
               voxel_xyz_m=SIZE.tolist(), matching="per-view maximum one-to-one 3D voxel-center distance",
               scope="unobserved in-gate additions against non-ground LiDAR", groups=groups))
    print("Test in-gate IoU    Views    Exact    0.2 m    0.5 m      1 m")
    for label, scores in groups.items():
        print(f"{label:<17s}{counts[label]:8,d}" + "".join(f"{r['iou']:9.2%}" for r in scores.values()))
    print(f"Report {out / 'test_iou.json'}")
    return out


def compare_controls(work, device, workers=2, matchers=4, *, compare_e=False):
    """Score the three saved EMA checkpoints with no fitting on the test split."""
    base = work / "diagnostics"
    base.mkdir(exist_ok=True)
    prefix = "Context_E_vs_C-" if compare_e else "Context_C_no_diffusion-"
    out = Path(tempfile.mkdtemp(prefix=prefix, dir=base))
    reports = {}
    variants = ("C", "E") if compare_e else ("C", *CONTEXT_CONTROLS)
    for variant in variants:
        folder = evaluate(work, variant, None, device, workers, matchers, output=out)
        reports[variant] = read(folder / "test_iou.json")
    print("Test exact in-gate IoU | per-model validation cutoff for all, front and rear")
    print("Run           Epoch   @0.5   Cutoff      All    Front     Rear")
    for name, report in reports.items():
        scores = report["groups"]
        print(f"{name:12} {report['epoch']:5} {report['fixed']['iou']:7.2%} "
              f"{report['cutoff_from_validation']:7.3f}" +
              "".join(f"{scores[side]['exact']['iou']:9.2%}" for side in ("all", "front", "rear")))
    comparisons = {}
    pairs = [("E", "C")] if compare_e else [("C", variant) for variant in CONTEXT_CONTROLS]
    for candidate, reference in pairs:
        delta = paired_deltas(reports[reference]["scene_counts"], reports[candidate]["scene_counts"])
        comparisons[f"{candidate}_minus_{reference}"] = delta
        for key, result in delta.items():
            ci = result["ci95_pp"]
            interval = f" | paired scene bootstrap 95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}] pp" if ci else ""
            print(f"{candidate} minus {reference} | {key} | {result['delta_pp']:+.2f} pp{interval}")
    write_json(out / "comparison.json", dict(runs=reports, differences=comparisons))
    print(f"Comparison saved to {out / 'comparison.json'}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--variant", choices=("B", "C", "E", *RADAR_CONTEXTS, *CONTEXT_CONTROLS), default="C")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--epoch", type=int)
    mode.add_argument("--compare-controls", action="store_true")
    mode.add_argument("--compare-e", action="store_true")
    parser.add_argument("--expect-cutoff", type=float)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--matchers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 0 or args.matchers < 1:
        parser.error("Use nonnegative workers and at least one matcher")
    if not torch.cuda.is_available():
        parser.error("Use the Stage II CUDA environment")
    if args.compare_controls or args.compare_e:
        compare_controls(args.work, torch.device("cuda"), args.workers, args.matchers, compare_e=args.compare_e)
    else:
        evaluate(args.work, args.variant, args.epoch, torch.device("cuda"),
                 args.workers, args.matchers, args.expect_cutoff)
