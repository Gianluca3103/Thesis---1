"""Compare saved AURA SpConv checkpoints without changing weights or thresholds."""

import argparse
import gc
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from .gradient_probe import checkpoint_settings
from .occupancy_diagnostics import Scores, metrics_at, save_csv
from .shards import make_loader, write_json
from .train import build_spconv, sha256


PREFIX = "aeva20_5_5_100_x0_"
LABELS = {
    "t999": "t999", "cosine": "cosine", "cosine_t700_999": "t700-999",
    "cosine_t700_999_equal": "t700-999_equal", "t999_B_equal": "B",
    "t999_C_equal_ema": "C_EMA", "t999_C_ema_pos3p5": "C_weighted_EMA",
    "F_zero_wbce_ema_pos3p5": "F_EMA",
    "G_noise_wbce_ema_pos3p5": "G_EMA",
    "H_connected4_ema_pos3p5": "H_EMA",
    "I_epsilon4_ema_pos3p5": "I_EMA",
    "J_velocity4_ema_pos3p5": "J_EMA",
    "K_radar128_ema_pos3p5": "K_EMA",
    "Context_B": "Context_B_EMA", "Context_C": "Context_C_EMA",
    "Context_E": "Context_E_EMA",
    "Context_C_direct": "Context_C_direct_EMA", "Context_C_refine4": "Context_C_refine4_EMA",
}


def checkpoints(work, hk_only=False):
    """Prefer each run's selected checkpoint, then its known exported copy."""
    roots = {p.parents[1].name.removeprefix(PREFIX): p for p in
             sorted(work.glob(PREFIX + "*/models/spconv")) if p.is_dir()}
    exports = work.parent / "Gianluca"
    seen = set()
    for tag in dict.fromkeys([*LABELS, *roots]):
        label = LABELS.get(tag, tag)
        if hk_only and label not in ("H_EMA", "K_EMA"):
            continue
        name = {"cosine": "cosineschedulerrun", "t999": "t999run"}.get(tag, tag)
        paths = [exports / (name + ".ckpt"), exports / name]
        if tag in roots:
            paths.insert(0, roots[tag] / "best_in_gate_iou.ckpt")
        available = [p for p in paths if p.is_file() and p.stat().st_size]
        if hk_only and label == "H_EMA":
            available = [p for p in available if torch.load(
                p, map_location="meta", weights_only=True)["epoch"] == 29]
        path = next(iter(available), None)
        if path is None:
            if tag in roots or not tag.startswith(("Context_", "cosine_t700", "G_noise", "H_connected",
                                                   "I_epsilon", "J_velocity", "K_radar")):
                print(f"{label} | no saved best checkpoint found")
            continue
        digest = sha256(path)
        if digest in seen:
            print(f"{label} | duplicate checkpoint skipped")
            continue
        seen.add(digest)
        yield label, path, digest


def scene_map(records):
    """Shard numbers restart in each split. Use the cache's original scene IDs when present."""
    names, mapping = {}, {}
    for path, fid, *_ in records:
        stem = path.stem.rsplit("-", 1)[0]
        if stem not in names:
            meta = path.with_name(stem + ".json")
            names[stem] = (json.loads(meta.read_text())["scene"] if meta.is_file()
                           else f"{path.parent.name}/{stem}")
        if fid in mapping:
            raise ValueError(f"Duplicate view {fid} in index")
        mapping[fid] = names[stem]
    return mapping


class SceneScores(Scores):
    """Collect test predictions once. Only the two prespecified cutoffs enter comparisons."""
    def __init__(self, threshold, scenes):
        super().__init__()
        self.threshold = threshold
        self.scenes = scenes
        self.seen = set()
        self.counts = {}

    def collect(self, rows, batch_ids, probability, target):
        b = batch_ids.long().cpu().numpy()
        p = probability.float().cpu().numpy()
        y = target.bool().cpu().numpy()
        self.positive.append(p[y])
        self.negative.append(p[~y])

        def count(mask):
            return np.bincount(b[mask], minlength=len(rows))

        totals = [np.bincount(b, minlength=len(rows)), count(y)]
        for cutoff in (.5, self.threshold):
            predicted = p >= np.float32(cutoff)
            totals.extend((count(predicted & y), count(predicted & ~y)))
        for row, counts in zip(rows, np.stack(totals, axis=1)):
            fid = row["frame_id"]
            if fid in self.seen:
                raise ValueError(f"Duplicate test view {fid}")
            self.seen.add(fid)
            scene = self.scenes[fid]
            if scene not in self.counts:
                self.counts[scene] = np.zeros(6, dtype=np.int64)
            self.counts[scene] += counts

    def transferred(self, stats):
        if self.seen != self.scenes.keys():
            raise RuntimeError("Missing or unexpected test views")
        sites, target, fixed_tp, fixed_fp, tp, fp = np.sum(list(self.counts.values()), axis=0).tolist()
        if (sites, target, fixed_tp, fixed_fp) != (
                stats["eligible_voxels"], stats["positives"], stats["fixed"]["tp"], stats["fixed"]["fp"]):
            raise RuntimeError("Per-scene test counts disagree with pooled counts")
        return metrics_at(self.threshold, tp, tp + fp, target)


def paired_deltas(reference, candidate, draws=10000, seed=3103):
    """Resample whole test scenes in pairs, keeping front/rear views and adjacent frames together."""
    keys = sorted(reference)
    if keys != sorted(candidate) or not keys:
        raise ValueError("Mismatched test scenes")
    a, b = [np.array([counts[k] for k in keys]) for counts in (reference, candidate)]
    if not np.array_equal(a[:, :2], b[:, :2]):
        raise ValueError("Mismatched scene populations")
    weights = np.random.default_rng(seed).multinomial(len(keys), np.full(len(keys), 1 / len(keys)), draws)
    output = {}
    for name, i in (("fixed", 2), ("validation_selected", 4)):
        def iou(totals):
            return totals[..., i] / np.maximum(totals[..., 1] + totals[..., i+1], 1)
        delta = 100 * (iou(b.sum(0)) - iou(a.sum(0)))
        interval = None
        if len(keys) > 1:
            samples = 100 * (iou(weights @ b) - iou(weights @ a))
            interval = np.quantile(samples, [.025, .975]).tolist()
        output[name] = dict(delta_pp=float(delta), ci95_pp=interval, scenes=len(keys))
    return output


def evaluate(work, job, folder, inputs, workers, device):
    from scripts.train_stage2_minkowski_completion import _evaluate

    label, path, digest = job
    snapshot = torch.load(path, map_location="cpu", weights_only=True)
    identity, selection = snapshot["identity"], snapshot["iou_selection"]
    epoch = snapshot["epoch"]
    args = checkpoint_settings(work, identity)
    ema = args.ema_decay is not None
    if (selection["epoch"] != epoch or selection["threshold"] != .5 or selection["objective"] != "in_gate"
            or (snapshot.get("weights") == "ema") != ema or (selection.get("weights") == "ema") != ema):
        raise ValueError(f"Expected best validation @0.5 weights at {path}")
    decoder, conditioner, model, options, alpha, expected = build_spconv(args, device)
    if identity != expected:
        raise ValueError(f"Incompatible encoder, cache or experiment settings at {path}")
    # selected_checkpoint() stores already-averaged weights under "model" for EMA runs.
    model.load_state_dict(snapshot["model"])
    del snapshot
    if getattr(args, "scene_context", None) and inputs == "original":
        inputs = "serial"
    if inputs != "original":
        from .fast_spconv import FastInputs
        conditioner = FastInputs(conditioner, batched=inputs == "batched")
    print(f"{label} | epoch {epoch} | {'EMA' if ema else 'raw'} | {path}")
    report = dict(run=label, path=str(path), sha256=digest, epoch=epoch, identity=identity,
                  inputs=inputs, selection=selection, weights="EMA" if ema else "raw")
    manifest = json.loads((args.cache / "manifest.json").read_text())
    for split in ("val", "test"):
        loader = make_loader(args.cache, split, args.batch_size, workers=workers, seed=args.seed,
                             index=args.ssd_index)
        expected_views = sum(s["count"] for s in manifest["splits"][split])
        if not expected_views or len(loader.dataset) != expected_views:
            raise RuntimeError(f"Incomplete {split} index")
        mapping = scene_map(loader.dataset.records)
        if split == "val":
            val_scenes = set(mapping.values())
            scores = Scores()
            collect = dict(collect_additions=scores)
        else:
            if set(mapping.values()) & val_scenes:
                raise RuntimeError("Overlapping validation and test scenes")
            scores = SceneScores(report["val"]["best_grid"]["threshold"], mapping)
            collect = dict(collect_views=scores.collect)
        result = _evaluate(loader, decoder, model, alpha, device, options, threshold=.5, split=split,
                           conditioner=conditioner, include_bce=False, **collect)
        if result["missing_cell_additions"]["frames"] != expected_views:
            raise RuntimeError(f"Incomplete {split} evaluation")
        directory = folder / split
        directory.mkdir(parents=True)
        stats = scores.summarize(directory, result)
        stats["views"] = expected_views
        report[split] = stats
        if split == "val":
            if abs(stats["fixed"]["iou"] - selection["iou"]) > .0001:
                print(f"Warning | recorded IoU {selection['iou']:.4%}, rescored {stats['fixed']['iou']:.4%}")
            print(f"Validation | {expected_views:,} views | selected threshold {stats['best_grid']['threshold']:.3f}")
        else:
            stats["validation_selected"] = scores.transferred(stats)
            stats["oracle"] = stats.pop("best_grid")
            stats["scene_counts"] = {k: v.tolist() for k, v in scores.counts.items()}
            stats["scene_columns"] = ["sites", "positive", "tp_fixed", "fp_fixed", "tp_val", "fp_val"]
            print(f"Test | {expected_views:,} views | IoU @0.5 {stats['fixed']['iou']:.2%} | "
                  f"at validation threshold {stats['validation_selected']['iou']:.2%} | "
                  f"test sweep maximum (diagnostic) {stats['oracle']['iou']:.2%}")
        del loader
    write_json(folder / "metrics.json", report)
    return report


def summary(report):
    val, test = report["val"], report["test"]
    row = dict(run=report["run"], epoch=report["epoch"], weights=report["weights"],
               val_views=val["views"], test_views=test["views"], val_iou_05=val["fixed"]["iou"],
               val_best_iou=val["best_grid"]["iou"], test_pr_auc=test["pr_auc"], test_ap=test["average_precision"])
    for key in ("fixed", "validation_selected", "oracle"):
        row.update({f"test_{key}_{k}": v for k, v in test[key].items()})
    return row


def run(work, inputs, workers, device, hk_only=False):
    base = work / "diagnostics"
    base.mkdir(exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="compare-thresholds-", dir=base))
    jobs = list(checkpoints(work, hk_only=hk_only))
    if hk_only and len(jobs) != 2:
        raise FileNotFoundError("Comparison needs H epoch 29 and K best EMA. Training outputs are preserved.")
    if not jobs:
        raise FileNotFoundError(f"No AURA best checkpoints in {work} or the Gianluca folder")
    print(f"{len(jobs)} checkpoints | inputs {inputs} | results in {output}")
    print("Exact in-gate IoU on unobserved sites, non-ground targets. Grid 0.000 to 1.000 by 0.001.")
    reference, results, errors = None, {}, {}
    for job in jobs:
        label = job[0]
        try:
            report = evaluate(work, job, output / label, inputs, workers, device)
            if hk_only and report["identity"]["training"]["ablation"] != label[0]:
                raise ValueError(f"Unexpected model in {label}")
            signature = (report["identity"]["dataset"], report["identity"]["training"]["seed"],
                         [(report[k]["views"], report[k]["eligible_voxels"], report[k]["positives"])
                          for k in ("val", "test")],
                         {k: v[:2] for k, v in report["test"]["scene_counts"].items()})
            if reference is not None and signature != reference:
                raise ValueError("Different seed, split or gate populations across runs")
            reference = signature
            results[label] = report
        except Exception as exc:
            errors[label] = f"{type(exc).__name__}: {exc}"
            print(f"Failed {label} | {errors[label]}")
            write_json(output / "errors.json", errors)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if results:
            save_csv(output / "summary.csv", [summary(r) for r in results.values()])

    print("\nExact in-gate IoU | ranked by test IoU at each model's validation-selected threshold")
    print("Run                Epoch  Val@.5  Val max  Val thr  Test@.5  Test@val   Prec   Recall  PR-AUC  Oracle  Test thr")
    for row in sorted(map(summary, results.values()), key=lambda r: -r["test_validation_selected_iou"]):
        print(f"{row['run']:18} {row['epoch']:4} {row['val_iou_05']:7.2%} {row['val_best_iou']:8.2%} "
              f"{row['test_validation_selected_threshold']:8.3f} {row['test_fixed_iou']:8.2%} "
              f"{row['test_validation_selected_iou']:9.2%} {row['test_validation_selected_precision']:7.2%} "
              f"{row['test_validation_selected_recall']:7.2%} {row['test_pr_auc']:7.4f} "
              f"{row['test_oracle_iou']:7.2%} {row['test_oracle_threshold']:8.3f}")
    print("Oracle and Test thr use test labels for tuning. Use Test@val for the held-out comparison.")
    for candidate, reference_label, name in (
            ("F_EMA", "C_weighted_EMA", "F_minus_weighted_C"),
            ("G_EMA", "F_EMA", "G_minus_F"),
            ("G_EMA", "C_weighted_EMA", "G_minus_weighted_C"),
            ("H_EMA", "G_EMA", "H_minus_G"),
            ("H_EMA", "F_EMA", "H_minus_F"),
            ("H_EMA", "C_weighted_EMA", "H_minus_weighted_C"),
            ("I_EMA", "H_EMA", "I_minus_H"),
            ("J_EMA", "H_EMA", "J_minus_H"),
            ("J_EMA", "I_EMA", "J_minus_I"),
            ("K_EMA", "H_EMA", "K_minus_H"),
            ("Context_B_EMA", "K_EMA", "Context_B_minus_K"),
            ("Context_C_EMA", "K_EMA", "Context_C_minus_K"),
            ("Context_C_EMA", "Context_B_EMA", "Context_C_minus_B"),
            ("Context_E_EMA", "Context_C_EMA", "Context_E_minus_C"),
            ("Context_C_EMA", "Context_C_direct_EMA", "Context_C_minus_direct"),
            ("Context_C_EMA", "Context_C_refine4_EMA", "Context_C_minus_refine4")):
        if not {candidate, reference_label} <= results.keys():
            continue
        delta = paired_deltas(results[reference_label]["test"]["scene_counts"],
                              results[candidate]["test"]["scene_counts"])
        write_json(output / f"{name}.json", delta)
        for mode, value in delta.items():
            ci = value["ci95_pp"]
            interval = f" | paired scene bootstrap 95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}] pp" if ci else ""
            print(f"{name.replace('_', ' ')} | {mode} | {value['delta_pp']:+.2f} pp{interval}")
    print(f"Results in {output}")
    if errors:
        raise RuntimeError(f"Failed runs: {', '.join(errors)}. See {output / 'errors.json'}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--inputs", choices=("original", "serial", "batched"), default="batched")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--hk-only", action="store_true", help="Compare best K to H epoch 29")
    args = parser.parse_args()
    run(args.work, args.inputs, args.workers, torch.device("cuda"), hk_only=args.hk_only)
