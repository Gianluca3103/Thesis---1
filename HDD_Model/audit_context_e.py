"""Read-only Context E audit. The saved validation cutoff is locked for all splits."""

import argparse
import csv
import gc
import math
import shutil
import sys
import tempfile
import traceback
import zipfile
from collections import defaultdict
from pathlib import Path
from statistics import median

import torch

from .audit_aura import checkpoint
from .audit_cache import csv_rows, ratio, read, require, scan
from .audit_e_steps import score_steps
from .audit_probes import encoder_checks, probe_views
from .audit_scores import evaluate_split
from .compare_thresholds import PREFIX
from .gradient_probe import norm_stats, probe
from .shards import write_json
from .train import validation_bce


def gradient_groups(names, mg, bg, wm, wb):
    groups = defaultdict(list)
    for i, name in enumerate(names):
        groups["all"].append(i)
        if name.startswith("scene_residuals.adapters."):
            key = ("fine_context", "middle_context", "coarse_context")[int(name.split(".")[2])]
        elif name.startswith(("fusion.radar_adapter.", "fusion.extra_radar_adapter.")):
            key = "radar_adapters"
        elif name.startswith(("latent_expander.", "latent_compressor.", "head.")):
            key = name.split(".")[0]
        else:
            key = "remaining_network"
        groups[key].append(i)
    for group, indices in groups.items():
        if all(mg[i] is None and bg[i] is None for i in indices):
            continue
        _, _, mse, wbce, r, _, cos, combined = norm_stats(
            [mg[i] for i in indices], [bg[i] for i in indices], wm, wb)
        yield dict(group=group, mse=mse, wbce=wbce, combined=combined,
                   ratio=r if math.isfinite(r) else None, cosine=cos if math.isfinite(cos) else None)


def gradients(work, m, n, out):
    rows = []

    def collect(i, *args):
        rows.extend(dict(batch=i, **r) for r in gradient_groups(*args))

    probe(work, Path(m.info["checkpoint"]), n, m.device, collect_gradients=collect)
    csv_rows(out / "gradient_batches.csv", rows)
    stats = []
    for group in sorted({r["group"] for r in rows}):
        part = [r for r in rows if r["group"] == group]
        row = dict(group=group, batches=len(part))
        for key in ("mse", "wbce", "combined", "ratio", "cosine"):
            vals = [r[key] for r in part if r[key] is not None]
            row[key] = median(vals) if vals else None
        angles = [r["cosine"] for r in part if r["cosine"] is not None]
        row["conflict"] = ratio(sum(v < 0 for v in angles), len(angles))
        row["comparable_batches"] = len(angles)
        if group == "all":
            row["over_clip"] = sum(r["combined"] > 1 for r in part)
        stats.append(row)
    csv_rows(out / "gradients.csv", stats)
    return stats


def crosscheck(previous, results):
    for split, key in (("val", "validation"), ("test", "test")):
        ref = previous[key]
        step = results[split + "_steps"]["steps"][-1]
        stats = results[split]
        for mode, stepkey, refkey in (("fixed", "fixed_iou", "fixed"),
                                     ("pooled", "iou", "best_grid" if split == "val" else "validation_selected")):
            actual = stats[mode]["iou"]
            require(abs(actual - ref[refkey]["iou"]) <= 1e-4 and abs(actual - step[stepkey]) <= 1e-4,
                    f"{split} {mode} score mismatch, saved {ref[refkey]['iou']}, "
                    f"trainer {actual}, step 4 {step[stepkey]}")
        require(results[split + "_steps"]["views"] == stats["views"], "Step coverage differs")
    return True


def pct(x):
    return "–" if x is None else f"{x:.2%}"


def val(x):
    return "–" if x is None else f"{x:.4g}"


def table(lines, header, rows):
    lines.extend(["", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)])
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    lines.append("")


def history(path, epoch):
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    require(rows and all(int(row["epoch"]) == i for i, row in enumerate(rows, 1)) and epoch <= len(rows),
            "Incomplete loss history")
    best_loss = min(rows, key=lambda row: float(row["ema_val_wbce"]))
    last = rows[-1]
    best = rows[epoch-1]
    worse = sum(float(r["ema_val_x0_mse_step4"]) > float(r["ema_val_x0_mse_step3"]) for r in rows)
    return dict(epochs=len(rows), worse=worse, records=[("Lowest EMA WBCE", best_loss),
                ("Selected IoU", best), ("Last", last)])


def summarize(results, out):
    cutoff = results["cutoff"]
    lines = [f"# Context E · EMA epoch {results['epoch']}", "",
             f"Exact voxel IoU on unobserved, in-gate cells. Frozen validation cutoff {cutoff:.3f}.",
             "The fault sector is known from injection. These scores are conditional on that gate.",
             "They do not measure fault localization or performance in fog.", ""]
    if results["errors"]:
        lines.extend(["**Partial audit. Check errors before interpreting results.**", ""])
        lines.extend(f"- {name} — {msg}" for name, msg in results["errors"].items())
    if results.get("check_scores"):
        lines.append("Step 4 and the standard evaluator reproduced the saved scores within 0.01 percentage points.")
    lines.append("## Generalization and calibration")
    splits = [s for s in ("train", "val", "test") if s in results]
    rows = []
    for s in splits:
        stats = results[s]
        p = stats["pooled"]
        rows.append([s, stats["views"], pct(stats["fixed"]["iou"]), pct(p["iou"]),
                     pct(p["precision"]), pct(p["recall"]), val(validation_bce(stats["trainer"], 3.5)),
                     val(stats.get("pr_auc")), val(stats.get("ece_20")), val(stats["brier"])])
    table(lines, ["Split", "Views", "IoU @0.5", "IoU locked", "P", "R", "WBCE", "PR-AUC", "ECE", "Brier"], rows)
    if "train" in splits and "val" in splits:
        gap = results["train"]["pooled"]["iou"] - results["val"]["pooled"]["iou"]
        lines.append(f"Train minus validation IoU at the same cutoff is {100*gap:+.2f} pp. "
                     "Both runs use inference mode. Scene and fault distributions can affect this gap.")
    if "history" in results:
        hist = results["history"]
        lines.extend(["", "## Training history", "",
                      f"Step 4 validation MSE exceeded step 3 in {hist['worse']} of {hist['epochs']} epochs. "
                      "Check whether validation WBCE increases as training WBCE falls."])
        table(lines, ["Selection", "Epoch", "Train WBCE", "Raw val WBCE", "EMA val WBCE",
                      "Raw IoU @0.5", "EMA IoU @0.5", "EMA step 3 MSE", "EMA step 4 MSE"],
              [[label, r["epoch"], val(float(r["train_wbce"])), val(float(r["raw_val_wbce"])),
                val(float(r["ema_val_wbce"])), pct(float(r["raw_val_iou_at_0.5"])),
                pct(float(r["ema_val_iou_at_0.5"])), val(float(r["ema_val_x0_mse_step3"])),
                val(float(r["ema_val_x0_mse_step4"]))] for label, r in hist["records"]])
    for split in ("val", "test"):
        if split+"_steps" not in results:
            continue
        trajectory = results[split+"_steps"]
        steps = trajectory["steps"]
        lines.extend(["", f"## Denoising trajectory · {split}",
                      "Each row decodes an estimate from the same rollout. The last two columns use a separate "
                      "cutoff per step selected on validation. P and R use the common locked cutoff."])
        table(lines, ["Step", "t", "MSE", "Occupied MSE", "Empty MSE", "WBCE", "IoU @0.5",
                      "IoU locked", "P", "R", "Val cutoff", "IoU at step cutoff"],
              [[r["step"], r["timestep"], val(r["mse"]), val(r["occupied_mse"]), val(r["empty_mse"]),
                val(r["wbce"]), pct(r["fixed_iou"]), pct(r["iou"]), pct(r["precision"]),
                pct(r["recall"]), r["own_val_cutoff"], pct(r["own_val_iou"])] for r in steps])
        change = trajectory["step4_minus_step3"]["validation_selected"]
        bounds = change["ci95_pp"]
        lohi = f"95% paired scene bootstrap interval [{bounds[0]:+.3f}, {bounds[1]:+.3f}] pp" if bounds else "one scene"
        last = steps[-1]
        lines.extend([f"Step 4 minus step 3 at {cutoff:.3f} is **{change['delta_pp']:+.3f} pp**, "
                      f"{lohi} ({change['scenes']} scenes). MSE changed by {last['mse']-steps[2]['mse']:+.6f}.",
                      f"Step 4 recovered {last['recovered_fn']:,} misses and lost {last['lost_tp']:,} true positives. "
                      f"It removed {last['removed_fp']:,} false positives and introduced {last['new_fp']:,}.",
                      "MSE is pooled across eligible sites. Intermediate logits use the final frozen decoder. "
                      "This comparison cannot predict how a retrained three-step model would perform."])
    for split in ("val", "test"):
        if split not in splits:
            continue
        p = results[split]["pooled"]
        outside = p["missed_outside_gate"]
        coverage = ratio(p["positives"], p["positives"]+outside)
        lines.extend(["", f"## Error sources · {split}", "",
                      f"The gate covers {pct(coverage)} of missing non-ground voxels. "
                      f"{outside:,} lie outside the gate and are excluded from in-gate IoU.",
                      f"Of {p['fp']:,} false positives, {pct(ratio(p['ground_fp'], p['fp']))} coincide with "
                      f"ground-only cells. Of {p['fn']:,} misses, {pct(ratio(p['fn_within_0.2m'], p['fn']))} "
                      "are within 0.2 m of any prediction. This is a nearest-neighbor diagnostic.",
                      f"High-confidence false positives (score ≥0.9) number {p['high_conf_fp']:,}. "
                      f"Low-score misses (<0.1) number {p['low_conf_fn']:,}."])
        with (out / split / "breakdown.csv").open(encoding="utf-8") as f:
            groups = list(csv.DictReader(f))
        def errors(r):
            return int(r["fp"]) + int(r["fn"])
        detail = [r for r in groups if r["group"] in ("side", "fault")]
        for group in ("range_xy_m", "height_m", "azimuth_deg", "nearest_measured_lidar_m",
                      "nearest_filtered_radar_m", "radar_in_same_cell", "scene"):
            detail.append(max((r for r in groups if r["group"] == group), key=errors))
        lines.append("All sides and fault severities are shown. Other rows identify the largest FP + FN "
                     "count per dimension. Frequent bins can dominate counts. Groups overlap.")
        table(lines, ["Dimension", "Bin", "IoU", "TP", "FP", "FN", "Share of errors"],
              [[r["group"], r["label"].replace("|", " / "), pct(float(r["iou"]) if r["iou"] else None),
                r["tp"], r["fp"], r["fn"], pct(ratio(errors(r), p["fp"]+p["fn"]))] for r in detail])
    if "probes" in results:
        lines.extend(["## Validation input sensitivity", "",
                      "The gate stays fixed, including radar support. A drop shows sensitivity to an intervention. "
                      "It cannot establish the performance of a retrained ablation. Oracle rows use labels "
                      "after inference to test the codec. They are excluded from model scores."])
        probes = results["probes"]
        ref = probes["baseline"]
        table(lines, ["Probe", "Views", "IoU", "Δ pp", "Decision flips", "Mean absolute score shift"],
              [[key, r["views"], pct(r["iou"]),
                f"{100*(r['iou']-ref['iou']):+.3f}" if r["views"] == ref["views"] and
                None not in (r["iou"], ref["iou"]) else "–", pct(r["flip_rate"]), val(r["mean_abs_delta"])]
               for key, r in probes.items() if key != "features"])
    if "gradients" in results:
        lines.extend(["## Gradient balance", "",
                      "Medians of weighted batch gradient norms before clipping on a copy of the EMA model. "
                      "A negative cosine indicates conflicting directions. Undefined ratios and angles are omitted."])
        table(lines, ["Group", "MSE", "WBCE", "WBCE / MSE", "Cosine", "Negative cosine", "Comparable batches"],
              [[r["group"], val(r["mse"]), val(r["wbce"]), val(r["ratio"]), val(r["cosine"]),
                pct(r["conflict"]), r["comparable_batches"]] for r in results["gradients"]])
    if "encoders" in results:
        lines.append("## Encoder self-reconstruction at 0.5")
        table(lines, ["Encoder / split", "Views", "IoU", "Point F1 at 0.2 m"],
              [[k, r["frames"], pct(r.get("exact_iou", r.get("voxel_iou", r.get("iou")))),
                pct(r.get("point_f1_0p2m"))] for k, r in results["encoders"].items()])
        lines.append("Self-reconstruction checks the encoded input. A perfect score can coexist with poor completion.")
    if "cache" in results:
        cache = results["cache"]
        lines.extend(["", "## Data integrity", "",
                      f"{sum(x['views'] for x in cache['splits'].values()):,} cached views checked. "
                      f"{len(cache['recording_prefixes_spanning_splits'])} recording prefixes cross split boundaries. "
                      "Inspect cache.json for source fingerprints and scene overlap warnings."])
    if "raw" in results:
        lines.append(f"Replayed {results['raw']['views']} views from source files. See raw_sweeps.csv for alignment.")
    return "\n".join(lines) + "\n"


def run(args, out, device):
    work = args.work
    folder = work / (PREFIX + "Context_E") / "models/spconv"
    previous = read(folder / "threshold_results.json")
    m = checkpoint(work, "Context_E", device, out, epoch=args.epoch)
    cutoff = previous["validation"]["best_grid"]["threshold"]
    require(previous["checkpoint_epoch"] == m.info["epoch"] and previous["selection"] == m.info["selection"]
            and previous["training"] == m.info["identity"]["training"] and m.net.supervise_each_x0
            and m.options.occupied_weight == 3.5 and 0 <= cutoff <= 1, "Wrong Context E checkpoint or cutoff")
    print(f"Context E EMA epoch {args.epoch} | saved validation threshold {cutoff:.3f} | {out}")
    results = dict(epoch=args.epoch, cutoff=cutoff, errors={})
    write_json(out / "original_scores.json", previous)
    if (folder / "losses.csv").is_file():
        shutil.copyfile(folder / "losses.csv", out / "losses.csv")

    def check(name, action):
        print(f"\n--- {name} ---", flush=True)
        try:
            results[name] = action()
        except Exception as exc:
            traceback.print_exc()
            results["errors"][name] = str(exc)
            (out / (name + "_error.txt")).write_text(traceback.format_exc(), encoding="utf-8")
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        write_json(out / "status.json", dict(completed=list(results), errors=results["errors"]))

    def raw():
        for d in ("python", "python-deps"):
            sys.path.append(str(work / d))
        from .audit_raw import replay
        stats = replay(work, args.data, out, args.raw_scenes)
        write_json(out / "raw.json", stats)
        return stats

    if (out / "losses.csv").is_file():
        check("history", lambda: history(out / "losses.csv", args.epoch))
    check("val_steps", lambda: score_steps(m, "val", cutoff, out, args.workers))
    if "val_steps" in results:
        thresholds = [r["own_val_cutoff"] for r in results["val_steps"]["steps"]]
        check("test_steps", lambda: score_steps(m, "test", cutoff, out, args.workers, thresholds))
    for split in ("val", "test"):
        check(split, lambda: evaluate_split(m, split, cutoff, out / split, args.workers, False))
    if all(key in results for key in ("val", "test", "val_steps", "test_steps")):
        check("check_scores", lambda: crosscheck(previous, results))
    check("probes", lambda: probe_views(m, cutoff, out, args.probe_views))
    check("gradients", lambda: gradients(work, m, args.grad_batches, out))
    check("encoders", lambda: encoder_checks(m, out, args.workers))
    check("train", lambda: evaluate_split(m, "train", cutoff, out / "train", args.workers, False))
    check("cache", lambda: scan(work, args.data, out))
    if args.raw_scenes:
        check("raw", raw)
    report = out / "REPORT.md"
    check("report", lambda: report.write_text(summarize(results, out), encoding="utf-8"))
    archive = out.with_suffix(".zip")
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(out.rglob("*")):
            if path.is_file() and path.suffix in (".md", ".csv", ".txt", ".json"):
                z.write(path, path.relative_to(out))
    if report.is_file():
        print(f"Report {report}")
    print(f"Metrics archive {archive}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--epoch", type=int, default=24)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--probe-views", type=int, default=128)
    parser.add_argument("--grad-batches", type=int, default=32)
    parser.add_argument("--raw-scenes", type=int, default=0, help="Replay this many original scenes per split")
    args = parser.parse_args()
    require(min(args.workers, args.raw_scenes) >= 0 and min(args.probe_views, args.grad_batches) > 0,
            "Invalid probe counts")
    require(torch.cuda.is_available(), "Use the Stage II CUDA environment")
    torch.set_num_threads(1)
    base = args.work / "diagnostics"
    base.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="audit-Context-E-", dir=base))
    result = run(args, out, torch.device("cuda"))
    if result["errors"]:
        raise SystemExit("Partial audit. Check status.json for " + ", ".join(result["errors"]))
    print("Context E audit complete.")


if __name__ == "__main__":
    main()
