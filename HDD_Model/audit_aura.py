"""AURA H and F forensic evaluation. Write only to a new diagnostics directory."""

import argparse
import csv
import gc
import json
import shutil
import sys
import tempfile
import traceback
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .audit_cache import SPLITS, csv_rows, read, require, scan
from .audit_probes import encoder_checks, gradient_report, probe_views
from .audit_scores import PairedSites, evaluate_split
from .compare_thresholds import PREFIX, paired_deltas
from .fast_spconv import FastInputs
from .gradient_probe import checkpoint_settings
from .shards import write_json
from .train import build_spconv, sha256, validation_bce

TAGS = {"H": "H_connected4_ema_pos3p5", "F": "F_zero_wbce_ema_pos3p5"}
EPOCHS = {"H": 29, "F": 10}


def checkpoint(work, name, device, out, *, epoch=None):
    tag = TAGS.get(name, name)
    if epoch is None:
        epoch = EPOCHS[name]
    root = work / (PREFIX + tag) / "models/spconv"
    export = work.parent / "Gianluca" / tag
    choices = (root / "best_in_gate_iou.ckpt", export.with_suffix(".ckpt"), export)
    for path in choices:
        if path.is_file() and path.stat().st_size:
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            if ckpt["epoch"] == epoch:
                break
    else:
        raise FileNotFoundError(f"Missing best EMA {name} epoch {epoch} in {choices}")
    ident, pick = ckpt["identity"], ckpt["iou_selection"]
    require(ident["training"]["ablation"] == name and ckpt.get("weights") == pick.get("weights") == "ema"
            and pick["objective"] == "in_gate" and pick["threshold"] == .5 and pick["epoch"] == ckpt["epoch"],
            f"Wrong experiment, epoch or selection at {path}")
    args = checkpoint_settings(work, ident)
    decoder, cond, net, options, alpha, expected = build_spconv(args, device)
    require(ident == expected, f"Encoder, settings or manifest mismatch at {path}")
    net.load_state_dict(ckpt["model"], strict=True)
    net.eval()
    weights = []
    for key, tensor in net.named_parameters():
        x = tensor.detach()
        require(bool(torch.isfinite(x).all()), f"Nonfinite parameter {key}")
        weights.append(dict(parameter=key, elements=x.numel(), rms=float(x.square().mean().sqrt()),
                            max_abs=float(x.abs().max()), zero_fraction=float((x == 0).float().mean())))
    csv_rows(out / "weights.csv", weights)
    info = dict(checkpoint=str(path), sha256=sha256(path), epoch=ckpt["epoch"], selection=pick, identity=ident)
    write_json(out / "checkpoint.json", info)
    return SimpleNamespace(decoder=decoder, conditioner=FastInputs(cond, batched=True), net=net,
                           alpha=alpha, args=args, options=options, device=device, info=info)


def flatten(d, prefix=""):
    for k, v in d.items():
        key = prefix + k
        if isinstance(v, dict):
            yield from flatten(v, key+".")
        elif isinstance(v, (int, float, str)) or v is None:
            yield key, v


def histories(work, out):
    directory = out / "history"
    directory.mkdir()
    summary, issues = [], []
    for path in sorted(work.glob(PREFIX + "*/models/**/history.jsonl")):
        name = "__".join(path.parent.relative_to(work).parts)
        records = []
        for line_num, line in enumerate(path.read_text().splitlines(), 1):
            try:
                r = json.loads(line)
                records.append(dict(flatten(r)))
            except (ValueError, AttributeError) as exc:
                issues.append(dict(run=name, line=line_num, error=str(exc)))
        if not records:
            continue
        csv_rows(directory / (name+".csv"), records)
        epochs = [r["epoch"] for r in records]
        best_iou = "validation.missing_cell_additions.iou"
        loss = next((k for k in ("validation.wbce", "validation.generated_bce", "validation.total_loss",
                                 "validation.loss") if records[-1].get(k) is not None), None)
        score = next((k for k in (best_iou, "validation.exact_iou", "validation.iou",
                                  "validation.point_f1_0p2m") if records[-1].get(k) is not None), None)
        data = dict(run=name, first=epochs[0], last=epochs[-1], rows=len(epochs),
                    sequential=epochs == list(range(epochs[0], epochs[-1]+1)))
        if score:
            best = max((r for r in records if r.get(score) is not None), key=lambda r:r[score])
            data.update(metric=score, best=best[score], best_epoch=best["epoch"], last_score=records[-1][score],
                        drop_pp=100*(best[score]-records[-1][score]))
        if loss:
            best = min((r for r in records if r.get(loss) is not None), key=lambda r:r[loss])
            data.update(loss=loss, min_loss=best[loss], min_epoch=best["epoch"], last_loss=records[-1][loss])
            if score:
                pairs = [(r[loss], r[score]) for r in records if r.get(loss) is not None and r.get(score) is not None]
                if len(pairs) > 2 and np.all(np.std(pairs, axis=0) > 0):
                    data["loss_score_pearson"] = float(np.corrcoef(pairs, rowvar=False)[0, 1])
        seconds = [r["seconds"] for r in records if r.get("seconds")]
        if seconds:
            data.update(median_epoch_s=float(np.median(seconds)), total_hours=sum(seconds)/3600)
        summary.append(data)
    csv_rows(out / "training_summary.csv", summary)
    csv_rows(out / "history_errors.csv", issues)
    return dict(runs=len(summary), invalid_lines=len(issues))


def compare(out, paired):
    test = {k:read(out / k / "test/summary.json") for k in TAGS}
    h, f = test["H"]["scene_counts"], test["F"]["scene_counts"]
    ids = [read(out / k / "checkpoint.json")["identity"] for k in TAGS]
    for key in ("dataset", "lidar_checkpoint_sha256", "radar_checkpoint_sha256", "faulty_lidar_checkpoint_sha256"):
        require(ids[0][key] == ids[1][key], f"Different {key} across models")
    require(ids[0]["training"]["seed"] == ids[1]["training"]["seed"], "Mismatched seeds")
    result = paired_deltas(f, h)
    result["paired_sites"] = paired.finish(out)
    rows = []
    for scene in h:
        def score(v):
            return v[4] / max(1, v[1]+v[5])
        rows.append(dict(scene=scene, H=score(h[scene]), F=score(f[scene]),
                         H_minus_F_pp=100*(score(h[scene])-score(f[scene])), positives=h[scene][1]))
    csv_rows(out / "paired_test_scenes.csv", sorted(rows, key=lambda x:x["H_minus_F_pp"]))
    result["scenes_H_ahead"] = sum(r["H_minus_F_pp"] > 0 for r in rows)
    write_json(out / "H_minus_F.json", result)
    return result


def percent(x):
    return f"{100*x:.2f}%" if x is not None else "n/a"


def report(out, status):
    lines = ["# AURA reconstruction audit", "", "H predicts the clean latent in four steps. F uses one pass and zero latent input.",
             "Both use saved EMA weights. Only validation chooses cutoffs. The test set is for reporting.",
             "Values are pooled voxel counts unless marked otherwise.", ""]
    if status["settings"]["sites"] == "True":
        lines += ["Per-voxel exports are local in each split's sites/ directory. Each NPZ contains integer XYZ grid "
                  "indices, occupancy probability, non-ground target and ground-only flag at unobserved gate sites.", ""]
    if "cache" in status["ok"]:
        cache = status["ok"]["cache"]
        lines += ["## Cache and gate coverage", "",
                  "|Split|Views|Paired keyframes|Missing non-ground covered|Positive share in gate|Observed sites inside gate|",
                  "|---|---:|---:|---:|---:|---:|"]
        for split, r in cache["splits"].items():
            lines.append(f"|{split}|{r['views']:,}|{r['paired_frames']:,}|{percent(r['coverage'])}|"
                         f"{percent(r['prevalence'])}|{r['observed_in_gate']:,}|")
        lines += ["", "Coverage is the recall ceiling over all missing non-ground voxels for additions restricted to this gate. "
                  "The synthetic fault sector comes from the clean scan and injection seed. Real fault localization is untested.",
                  "Zero overlap means the stride-one faulty-LiDAR encoder has no measured sites to supply within the gate. "
                  "The measured points still remain in the final reconstruction. Sensor masking keeps gate geometry fixed.",
                  "The AURA builder stores zeros in both Doppler fields. Filtering can remove all returns at individual sweep ages.", ""]
        if not all(cache["source_matches"].values()):
            lines += ["**Source metadata is missing or changed since the cache was built.** See cache.json.", ""]
        shared = cache["recording_prefixes_spanning_splits"]
        if shared:
            lines += [f"{len(shared)} recording name prefixes occur in multiple splits. "
                      "Check temporal proximity in cache.json. A shared prefix alone does not establish leakage.", ""]
    if "raw" in status["ok"]:
        r = status["ok"]["raw"]
        lines += [f"Raw replay matched {r['views']} views. {r['partial_lidar']} had fewer LiDAR sensors than configured.",
                  f"Radar returns within 0.5 m of a clean point before and after ego alignment were "
                  f"{percent(r['unaligned_hits']/max(1,r['detections']))} and {percent(r['aligned_hits']/max(1,r['detections']))}. "
                  "This is a proximity check. Moving objects, multipath and asynchronous sensors can change it.", ""]
    if "encoders" in status["ok"]:
        enc = status["ok"]["encoders"]
        lines += ["## Frozen encoders", "",
                  "|Split|Clean voxel IoU|Faulty voxel IoU|Radar voxel IoU|Radar point F1 at 0.2 m|",
                  "|---|---:|---:|---:|---:|"]
        for split in ("val", "test"):
            r = enc["radar_"+split]
            lines.append(f"|{split}|{percent(enc['clean_'+split]['exact_iou'])}|"
                         f"{percent(enc['faulty_'+split]['iou'])}|{percent(r['voxel_iou'])}|"
                         f"{percent(r['point_f1_0p2m'])}|")
        lines += ["", "Self-reconstruction scores can be high when occupied coordinates are already known. "
                  "Check the actual feature coverage and masking tests below before inferring usefulness.", ""]
    lines += ["## Exact in-gate reconstruction", "",
              "|Model|Split|IoU @0.5|Cutoff|IoU|Precision|Recall|WBCE|", "|---|---|---:|---:|---:|---:|---:|---:|"]
    findings = []
    for name in TAGS:
        tables = {}
        for split in SPLITS:
            path = out / name / split / "summary.json"
            if not path.exists():
                continue
            r = read(path)
            tables[split] = r
            m = r["pooled"]
            w = read(out / name / "checkpoint.json")["identity"]["training"]["occupied_weight"]
            lines.append(f"|{name}|{split}|{percent(r['fixed']['iou'])}|{r['threshold']:.3f}|{percent(m['iou'])}|"
                         f"{percent(m['precision'])}|{percent(m['recall'])}|{validation_bce(r['trainer'], w):.5f}|")
        if "val" in tables and "train" in tables:
            gap = tables["train"]["fixed"]["iou"] - tables["val"]["fixed"]["iou"]
            findings.append(f"- {name} train minus validation IoU at 0.5 was {100*gap:+.2f} pp on frozen weights.")
        if "test" in tables:
            m = tables["test"]["pooled"]
            missed = m["missed_outside_gate"]
            t = tables["test"]
            findings.append(f"- {name} test PR-AUC was {t['pr_auc']:.4f}, 20-bin ECE {t['ece_20']:.4f}, "
                            f"Brier score {t['brier']:.5f}. The cutoff from validation changed test IoU by "
                            f"{100 * (m['iou'] - t['fixed']['iou']):+.3f} pp relative to 0.5.")
            findings += [f"- {name} missed {missed:,} non-ground voxels outside the gate and {m['fn']:,} inside. "
                         f"Recall over all missing non-ground voxels was {percent(m['tp']/max(m['positives']+missed,1))}.",
                         f"- {name} produced {m['fp']:,} false positives. {percent(m['ground_fp']/max(1,m['fp']))} "
                         f"were clean ground-only cells. {percent(m['fp_within_0.5m']/max(1,m['fp']))} "
                         "were within 0.5 m of an in-gate target. These categories can overlap."]
            with (out / name / "test/breakdown.csv").open() as stream:
                sides = {r["label"]:r["iou"] for r in csv.DictReader(stream) if r["group"] == "side"}
            for label, iou in sides.items():
                findings.append(f"- {name} {label} test IoU was {percent(float(iou) if iou else None)}.")
        probes = out / name / "probes.json"
        if probes.exists():
            p = read(probes)
            findings.append(f"- {name} sampled validation IoU at the calibrated threshold was {percent(p['baseline']['iou'])}. "
                            f"Zeroing faulty LiDAR gave {percent(p['no_lidar_code_or_flag']['iou'])} "
                            f"({p['no_lidar_code_or_flag']['flips']:,} changed decisions). "
                            f"Zeroing radar gave {percent(p['no_radar_code']['iou'])}. "
                            f"Zeroing both gave {percent(p['no_sensor_codes']['iou'])}.")
            findings.append(f"- {name} nonzero faulty and radar features covered "
                            f"{percent(p['features']['faulty']['nonzero_fraction'])} and "
                            f"{percent(p['features']['radar']['nonzero_fraction'])} of sampled gate sites. "
                            "Keeping the latest 1, 5 and 10 filtered sweeps gave " +
                            ", ".join(percent(p[f"filtered_last_{n}_sweeps"]["iou"]) for n in (1,5,10)) +
                            " IoU with the original 20-sweep gate and filtering held fixed.")
            if name == "H":
                findings.append("- H intermediate x0 predictions decoded at the final cutoff gave " +
                                ", ".join(percent(v["iou"]) for k,v in p.items() if k.startswith("step_")) +
                                " in order. These are intermediate readouts of one four-step run.")
    lines += ["", "Validation breakdowns use 0.5. Train and test breakdowns use the validation-selected cutoff. "
              "WBCE uses the original training mask, which may include measured ground negatives.", "", *findings, ""]
    if "paired" in status["ok"]:
        pair = status["ok"]["paired"]
        v = pair["validation_selected"]
        c = pair["paired_sites"]
        lines += [f"H minus F was {v['delta_pp']:+.3f} pp with scene bootstrap 95% interval {v['ci95_pp']} pp. "
                  f"H led on {pair['scenes_H_ahead']} of {v['scenes']} scenes. This interval excludes variation across training seeds.",
                  f"H alone recovered {c['only_H_occupied']:,} occupied cells and added {c['only_H_empty']:,} false positives. "
                  f"F alone recovered {c['only_F_occupied']:,} and added {c['only_F_empty']:,} false positives. "
                  f"Both missed {c['neither_occupied']:,} in-gate occupied cells at their validation-selected cutoffs.", ""]
    if "gradients" in status["ok"]:
        g = status["ok"]["gradients"]
        lines += [f"H median WBCE/MSE gradient norm ratio was {g['weighted_ratio']:.3g}, "
                  f"median cosine similarity {g['cosine']:.3f}. {percent(g['clipping_fraction'])} "
                  "of sampled combined norms exceeded the clipping threshold.", ""]
    lines += ["## Interpretation", "",
              "Use training_summary.csv and history/ for generalization gaps and EMA versus raw curves. "
              "Check test/breakdown.csv and worst_50.csv for direction, fault severity, range, height and support. "
              "Distances compare voxel centers to the nearest in-gate prediction or target without unique matching.",
              "The validation probes zero encoded features after the gate is formed. They measure dependence conditional "
              "on that gate. Oracle probes use supervision after inference to isolate decoder and projection behavior. "
              "They are excluded from model results. Feature statistics report nonzero site fractions, scale and constant channels.",
              "Gradient measurements use training batches at the selected H weights without updates. "
              "Calibration measures agreement with occupancy frequencies under weighted training.",
              "No object detection, unknown-fault localization or new training seeds are evaluated.", ""]
    if status["errors"]:
        lines += ["## Incomplete checks", ""] + [f"- {k} — {v}" for k,v in status["errors"].items()]
    (out / "REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def run(args, out, device):
    status = dict(ok={}, errors={}, settings={k:str(v) for k,v in vars(args).items()},
                  torch=str(torch.__version__), numpy=np.__version__, gpu=torch.cuda.get_device_name() if device.type=="cuda" else "CPU")
    def check(name, fn):
        print(f"\n--- {name} ---", flush=True)
        try:
            status["ok"][name] = fn()
        except Exception as exc:
            status["errors"][name] = f"{type(exc).__name__} {exc}"
            traceback.print_exc()
            (out / (name+"_error.txt")).write_text(traceback.format_exc(), encoding="utf-8")
        finally:
            write_json(out / "status.json", status)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    work = args.work
    check("history", lambda: histories(work, out))
    check("cache", lambda: scan(work, args.data, out))
    if args.raw_scenes:
        def raw():
            for d in ("python", "python-deps"):
                sys.path.append(str(work / d))
            from .audit_raw import replay
            return replay(work, args.data, out, args.raw_scenes)
        check("raw", raw)
    paired = PairedSites()
    for name in TAGS:
        folder = out / name
        folder.mkdir()
        def infer():
            m = checkpoint(work, name, device, folder)
            print(name, m.info["epoch"], m.info["checkpoint"])
            val = evaluate_split(m, "val", .5, folder / "val", args.workers, args.sites)
            require(abs(val["fixed"]["iou"] - m.info["selection"]["iou"]) < .0001,
                    "Recorded validation IoU did not reproduce. Inspect the cache and checkpoint.")
            cutoff = val["best_grid"]["threshold"]
            print(f"Validation cutoff {cutoff:.3f} | validation IoU {val['best_grid']['iou']:.2%}")
            for split in ("test", "train"):
                callback = getattr(paired, name.lower()) if split == "test" else None
                check(name+"_"+split, lambda: evaluate_split(m, split, cutoff, folder/split, args.workers,
                                                            args.sites, callback)["pooled"])
            check(name+"_probes", lambda: probe_views(m, cutoff, folder, args.probe_views)["baseline"])
            if name == "H":
                check("encoders", lambda: encoder_checks(m, out, args.workers))
            return dict(epoch=m.info["epoch"], threshold=cutoff)
        check(name, infer)
    if all(k+"_test" in status["ok"] for k in TAGS):
        check("paired", lambda: compare(out, paired))
    if args.grad_batches and "H" in status["ok"]:
        path = Path(read(out / "H/checkpoint.json")["checkpoint"])
        check("gradients", lambda: gradient_report(work, path, args.grad_batches, device, out/"H"))
    check("report", lambda: (report(out, status), "REPORT.md")[1])
    with zipfile.ZipFile(out.with_suffix(".zip"), "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(out.rglob("*")):
            if path.is_file() and "sites" not in path.relative_to(out).parts:
                z.write(path, str(path.relative_to(out)))
    print(f"\nReport directory {out}\nMetrics archive {out.with_suffix('.zip')}")
    if status["errors"]:
        print("Incomplete checks", status["errors"])
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--raw-scenes", type=int, default=3, help="Raw replay scenes per split")
    parser.add_argument("--probe-views", type=int, default=128)
    parser.add_argument("--grad-batches", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--sites", action="store_true", help="Require per-site arrays locally, outside the metrics ZIP")
    group.add_argument("--sites-if-space", action="store_true", help="Skip only the large per-site export if space is low")
    args = parser.parse_args()
    require(min(args.raw_scenes, args.grad_batches, args.workers) >= 0 and args.probe_views > 0, "Invalid probe counts")
    require(torch.cuda.is_available(), "Use the Stage II CUDA environment")
    require((args.work / "cache/manifest.json").is_file(), "Missing AURA manifest")
    base = args.work / "diagnostics"
    base.mkdir(exist_ok=True)
    if args.sites or args.sites_if_space:
        size = 0
        index = args.work / "ssd_index" / sha256(args.work/"cache/manifest.json")
        for split in SPLITS:
            for path in (index/split).glob("*.json"):
                size += sum(r["sites"] for r in read(path)["rows"])
        # 3 int16 indices, float32 probability and two masks per voxel per model.
        required = 2 * size * 12 + 2 * 2**30
        free = shutil.disk_usage(base).free
        available = size > 0 and free > required
        print(f"Per-voxel exports {'enabled' if available else 'skipped'} | "
              f"{free/2**30:.1f} GiB free, {required/2**30:.1f} GiB budget including reserve")
        require(available or args.sites_if_space, "Insufficient space or missing index for per-voxel exports")
        args.sites = available
    out = Path(tempfile.mkdtemp(prefix="audit-HF-", dir=base))
    print("Writing results to", out, flush=True)
    torch.set_num_threads(1)
    status = run(args, out, torch.device("cuda"))
    if status["errors"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
