"""Compare trained radar Stage II checkpoints on the same validation gate."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
from tqdm import tqdm

from models.lidar_minkowski_ae import SparseVoxelAutoencoder
from models.radar_lidar_stage1.sparse import encode_keys
from models.radar_lidar_stage2.benchmark_backbones import SHARED_GRID_SPCONV, build_backbone
from models.radar_lidar_stage2.benchmark_conditioning import FrozenConditioning
from models.radar_lidar_stage2.minkowski_completion import voxelize_bxyz
from models.radar_lidar_stage2.parallel_threshold_sweep import (
    BranchSweep, best_full_scene_breakpoint, best_iou_breakpoints,
)
from models.radar_lidar_stage2.sparse_geometry import GRID
from models.radar_lidar_stage2.sparse_residual import cosine_alpha_bars
from models.radar_lidar_stage2.stage2_io import sha256
from scripts.evaluate_parallel_stage2_completion import _verify_manifest, radar_scored_xyz
from scripts.rank_stage2_radar_full_scene_iou import baseline_counts, best_threshold
from scripts.train_ground_lidar_completion import _occupancy
from scripts.train_stage2_minkowski_completion import REVISION, _build_loader


X0_BEST = {
    (4, 1): "radar_scratch_steps4_grad4_mse0.2_x0_shared_grid/radar/best_iou.ckpt",
    (4, 2): "radar_scratch_steps4_grad4_mse0.2_bce2_x0_shared_grid/radar/best_iou.ckpt",
    (8, 2): "radar_scratch_steps8_grad8_mse0.2_bce2_x0_shared_grid/radar/best_iou.ckpt",
}
RUNS = {
    "Original epsilon": "radar_stage2/voxel_voxel/best_iou.ckpt",
    "Epsilon, BCE 1": "radar_scratch_grad32/radar/best_iou.ckpt",
    "Epsilon, BCE 2": "radar_scratch_grad32_bce2/radar/best_iou.ckpt",
    "Direct x0, BCE 2": "radar_scratch_grad32_bce2_x0/radar/best_iou.ckpt",
    "8-step epsilon, MSE 0.2 / BCE 1": "radar_scratch_steps8_grad8_mse0.2/radar/best_iou.ckpt",
    "4-step shared-grid, best": "radar_scratch_steps4_grad4_mse0.2_shared_grid/radar/best_iou.ckpt",
    "4-step shared-grid, final": "radar_scratch_steps4_grad4_mse0.2_shared_grid/radar/last.ckpt",
    "4-step direct x0, shared-grid": X0_BEST[4, 1],
    "4-step direct x0, shared-grid, BCE 2": X0_BEST[4, 2],
    "8-step direct x0, shared-grid, BCE 2": X0_BEST[8, 2],
}
REFERENCE_THRESHOLD = 0.503


def eligible_target(row: dict) -> torch.Tensor:
    """Return unobserved, occupied fine gate cells in single-frame BZYX order."""
    gate = row["fine_zyx"].long()
    gate = torch.cat((gate.new_zeros((len(gate), 1)), gate), dim=1)
    occupied = {}
    for key in ("full_clean_xyz", "faulty_xyz"):
        points = torch.as_tensor(row[key], dtype=torch.float32)
        coords = voxelize_bxyz(points, torch.zeros(len(points), dtype=torch.long))
        occupied[key] = encode_keys(coords[:, [0, 3, 2, 1]].long(), GRID.shape_zyx)
    keys = encode_keys(gate, GRID.shape_zyx)
    return gate[torch.isin(keys, occupied["full_clean_xyz"]) &
                ~torch.isin(keys, occupied["faulty_xyz"])]


def scored_frames(name, loader, model, decoder, conditioner, schedule, device, training, targets, *, minimum):
    options = dict(steps=training["validation_steps"], scale=training["latent_scale"],
                   seed=training["seed"], prediction_type=training.get("prediction_type", "epsilon"),
                   x0_clip=training.get("x0_clip", 2.0))
    for rows in tqdm(loader, desc=f"Generate validation scores | {name}", unit="batch"):
        predictions = radar_scored_xyz(rows, decoder, model, conditioner, schedule, device,
                                       threshold=minimum, **options)
        for row, (xyz, scores) in zip(rows, predictions, strict=True):
            frame_id = row["frame_id"]
            if frame_id not in targets:
                targets[frame_id] = eligible_target(row)
            yield _occupancy(xyz), scores, targets[frame_id]


def collect_scores(name, loader, model, decoder, conditioner, schedule, device, training, targets):
    sweep = BranchSweep(REFERENCE_THRESHOLD, {})
    for coords, scores, target in scored_frames(
            name, loader, model, decoder, conditioner, schedule, device, training, targets,
            minimum=sweep.thresholds[0]):
        sweep.add(coords, scores, target)
    return sweep


def collect_exact_scores(name, loader, model, decoder, conditioner, schedule, device, training, targets):
    probabilities, hits, target_count = [], [], 0
    for coords, scores, target in scored_frames(
            name, loader, model, decoder, conditioner, schedule, device, training, targets, minimum=0.0):
        keys = encode_keys(coords, GRID.shape_zyx).numpy()
        true_keys = encode_keys(target, GRID.shape_zyx).numpy()
        hits.append(np.isin(keys, true_keys))
        probabilities.append(scores)
        target_count += len(target)
    return np.concatenate(probabilities), np.concatenate(hits), target_count


def exact_iou(row: dict) -> float:
    return row["exact_tp"] / max(row["predicted"] + row["eligible_target"] - row["exact_tp"], 1)


def best_matched_iou(comparison: dict, score_at=None) -> tuple[bool, dict | None]:
    """Maximize exact IoU subject to both reference precision floors.

    The first feasible threshold is already known. Existing tolerant scores
    can settle the comparison if every other contender has been measured.
    """
    if "best_matched_exact_iou" in comparison:
        return True, comparison["best_matched_exact_iou"]
    selected = comparison["selected"]
    if selected is None:
        return True, None
    reference = comparison["reference"]
    measured = {row["predicted"]: row for row in (
        *comparison["tolerant_checked"], comparison["at_0p5"], comparison["best_exact_iou"])}
    contenders = (row for row in comparison["exact_sweep"]
                  if row["threshold"] > selected["threshold"] and row["predicted"]
                  and row["precision"] >= reference["precision"]
                  and exact_iou(row) > selected["iou"])
    for row in sorted(contenders, key=exact_iou, reverse=True):
        score = measured.get(row["predicted"])
        if score is None:
            if score_at is None:
                return False, None
            score = score_at(row["threshold"])
            measured[row["predicted"]] = score
        if score["precision_0p2m"] >= reference["precision_0p2m"]:
            return True, dict(score, threshold=row["threshold"])
    return True, selected


def score_thresholds(sweep: BranchSweep, name: str, floors: dict | None) -> tuple[dict, dict]:
    if floors is None:
        reference = sweep.score(REFERENCE_THRESHOLD, name)
        if not reference["predicted"]:
            raise ValueError("The reference checkpoint produced no predictions at threshold 0.503")
        floors = {field: reference[field] for field in ("precision", "precision_0p2m")}
    sweep.reference = floors
    comparison = sweep.select(name)
    best = max(comparison["exact_sweep"], key=exact_iou)
    comparison["at_0p5"] = sweep.score(0.5, name)
    comparison["best_exact_iou"] = sweep.score(best["threshold"], name)
    _, comparison["best_matched_exact_iou"] = best_matched_iou(
        comparison, score_at=lambda threshold: sweep.score(threshold, name))
    return comparison, floors


def markdown(report: dict, *, matched_iou_only: bool = False) -> str:
    title = "Best exact IoU at shared precision floors" if matched_iou_only else "Radar threshold comparison"
    lines = [f'# {title} ({report["frames"]:,} validation frames)', "",
             "Metrics cover unobserved cells inside the radar gate. "
             "Sweep: 0.01 to 1.00 in 0.01 increments, plus the original 0.503 threshold."]
    floors = report.get("precision_floors")
    if floors is not None:
        lines += ["", f'Shared precision floors from the original radar checkpoint at '
                  f'{REFERENCE_THRESHOLD:g} are **{floors["precision"]:.2%} exact** and '
                  f'**{floors["precision_0p2m"]:.2%} within 0.2 m**.']
    lines += ["", "| Model | Epoch | Steps | Threshold policy | Threshold | Exact P / R | "
              "Exact IoU | 0.2 m P / R | 0.2 m IoU | Exact FP |",
              "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    models = report["models"]
    names = RUNS
    if matched_iou_only:
        matches = {name: run["comparison"].get("best_matched_exact_iou")
                   for name, run in models.items() if "comparison" in run}
        names = sorted(RUNS, key=lambda name: (matches.get(name) or {}).get("iou", -1),
                       reverse=True)
    for name in names:
        run = models.get(name, {})
        if "comparison" not in run:
            status = run.get("status", "Pending")
            lines.append(f"| {name} | — | — | {status} | — | — | — | — | — | — |")
            continue
        policies = [("Best exact IoU at shared precision", "best_matched_exact_iou")]
        if not matched_iou_only:
            policies.extend([("Fixed 0.50", "at_0p5"), ("Best exact IoU", "best_exact_iou"),
                             ("Highest recall at shared precision", "selected")])
            if name == next(iter(RUNS)):
                policies.append(("Original threshold", "baseline_replay"))
        for policy, key in policies:
            prefix = f'| {name} | {run["epoch"]} | {run["steps"]} | {policy}'
            if key not in run["comparison"]:
                lines.append(prefix + " · pending | — | — | — | — | — | — |")
                continue
            score = run["comparison"][key]
            if score is None:
                lines.append(prefix + " · no threshold met both floors | — | — | — | — | — | — |")
                continue
            lines.append(prefix + f' | {score["threshold"]:g} | '
                         f'{score["precision"]:.2%} / {score["recall"]:.2%} | {score["iou"]:.2%} | '
                         f'{score["precision_0p2m"]:.2%} / {score["recall_0p2m"]:.2%} | '
                         f'{score["iou_0p2m"]:.2%} | {score["false_positive"]:,} |')
    return "\n".join(lines) + "\n"


def write_report(folder: Path, report: dict) -> None:
    for name, content in (("threshold_comparison.json", json.dumps(report, indent=2) + "\n"),
                          ("threshold_comparison.md", markdown(report)),
                          ("best_matched_iou.md", markdown(report, matched_iou_only=True))):
        path = folder / name
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(path)


def exhaustive_table(results: dict) -> str:
    baseline = results["baseline_tp"] / results["baseline_union"]
    lines = [
        f'# Top three by full-scene exact IoU on {results["frames"]:,} validation frames',
        "",
        f'Faulty-LiDAR baseline **{baseline:.2%}**. '
        "The saved threshold grid selects the shortlist. Every distinct score is then tested.",
        "",
        "| Model | Epoch | Steps | Best threshold | Full-scene IoU | Gain (pp) | Added TP | Added FP |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    completed = sorted(results["models"].items(),
                       key=lambda item: item[1]["full_scene_exact_iou"], reverse=True)
    for name, row in completed:
        score = row["full_scene_exact_iou"]
        threshold = "No additions" if row["threshold"] is None else f'{row["threshold"]:.9g}'
        lines.append(f'| {name} | {row["epoch"]} | {row["steps"]} | {threshold} | '
                     f'{score:.2%} | {(score - baseline) * 100:+.2f} | '
                     f'{row["exact_tp"]:,} | {row["false_positive"]:,} |')
    return "\n".join(lines) + "\n"


def evaluate_top_three(report, output, loader, load_model, schedule, device, targets):
    tp, union = baseline_counts(report)
    ranked = [(best_threshold(run["comparison"]["exact_sweep"], tp, union)[1], name, run)
              for name, run in report["models"].items() if "comparison" in run]
    ranked.sort(key=lambda result: result[0], reverse=True)
    shortlist = []
    selected_runs = set()
    for entry in ranked:
        run_folder = Path(entry[2]["checkpoint"]).parent
        if run_folder in selected_runs:
            continue
        selected_runs.add(run_folder)
        shortlist.append(entry)
        if len(shortlist) == 3:
            break
    if len(shortlist) < 3:
        raise ValueError("At least three scored checkpoints are needed for the exhaustive comparison")
    print("Selected for exhaustive testing: " + ", ".join(name for _, name, _ in shortlist), flush=True)

    result_path = output / "full_scene_iou_top3.json"
    previous = json.loads(result_path.read_text(encoding="utf-8")) if result_path.is_file() else {}
    result = {"frames": report["frames"], "baseline_tp": tp, "baseline_union": union, "models": {}}
    cache_matches = all(previous.get(field) == result[field]
                        for field in ("frames", "baseline_tp", "baseline_union"))
    for coarse_iou, name, run in shortlist:
        checkpoint = Path(run["checkpoint"])
        digest = run["checkpoint_sha256"]
        prior = previous.get("models", {}).get(name, {})
        if sha256(checkpoint) != digest:
            raise ValueError(f"{name} changed after the initial sweep. Rerun the comparison.")
        if cache_matches and prior.get("checkpoint_sha256") == digest:
            row = prior
        else:
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model, decoder, conditioner = load_model(saved)
            probabilities, hits, target_count = collect_exact_scores(
                name, loader, model, decoder, conditioner, schedule, device,
                saved["identity"]["training"], targets)
            expected_targets = run["comparison"]["exact_sweep"][0]["eligible_target"]
            if target_count != expected_targets:
                raise RuntimeError(f"Validation targets changed during the {name} sweep")
            row = best_full_scene_breakpoint(probabilities, hits, baseline_tp=tp, baseline_union=union)
            row.update(epoch=run["epoch"], steps=run["steps"], checkpoint_sha256=digest)
            del probabilities, hits, model, saved
        row["coarse_full_scene_exact_iou"] = float(coarse_iou)
        result["models"][name] = row
        # Keep valid completed runs available if the GPU process is interrupted.
        saved_result = dict(result, models={**(previous.get("models", {}) if cache_matches else {}),
                                            **result["models"]})
        temporary = result_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(saved_result, indent=2) + "\n", encoding="utf-8")
        temporary.replace(result_path)
        (output / "full_scene_iou_top3.md").write_text(exhaustive_table(result), encoding="utf-8")

    # Retain exactly this run's shortlist in the final report.
    temporary = result_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(result_path)
    print("\n" + exhaustive_table(result))
    print(f"Table: {output / 'full_scene_iou_top3.md'}")


def checkpoint_assets(saved, paths, checkpoint):
    identity = saved["identity"]
    if (identity["revision"] != REVISION or identity["grid"] != asdict(GRID) or
            identity["architecture"] not in ("spconv_unet", SHARED_GRID_SPCONV) or
            identity["radar_encoder"] != "voxel" or identity["faulty_lidar_encoder"] != "voxel" or
            identity.get("min_distinct_radar_voxels") != 6):
        raise ValueError(f"Unexpected radar experiment configuration in {checkpoint}")
    _verify_manifest(identity, paths, "val")
    return (identity["lidar_checkpoint_sha256"], identity["radar_checkpoint_sha256"],
            identity["faulty_lidar_checkpoint_sha256"])


def x0_iou_table(report: dict) -> str:
    tp, union = report["baseline_tp"], report["baseline_union"]
    baseline = tp / union
    lines = [
        f'# {report.get("steps", 4)}-step direct x0, BCE {report.get("bce_weight", 1)} '
        f'({report["frames"]:,} validation frames)',
        "",
        f'Faulty-LiDAR full-scene exact IoU **{baseline:.2%}**.',
        "Each checkpoint is tested at every distinct cutoff for both exact-IoU objectives.",
        "",
        "| Objective | Epoch | Best threshold | In-gate exact IoU | Full-scene exact IoU | Full-scene gain (pp) | Added TP | Added FP |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, title in (("gate", "In-gate"), ("full_scene", "Full-scene")):
        ordered = sorted(report["checkpoints"],
                         key=lambda run: run["thresholds"][key]["iou"], reverse=True)
        for run in ordered:
            row = run["thresholds"][key]
            added_tp, added_fp = row["exact_tp"], row["false_positive"]
            gate = added_tp / (run["gate_targets"] + added_fp)
            scene = (tp + added_tp) / (union + added_fp)
            threshold = "No additions" if row["threshold"] is None else f'{row["threshold"]:.9g}'
            lines.append(f'| {title} | {run["epoch"]} | {threshold} | {gate:.2%} | {scene:.2%} | '
                         f'{(scene - baseline) * 100:+.2f} | {added_tp:,} | {added_fp:,} |')
    return "\n".join(lines) + "\n"


def configure_worker_tempdir() -> None:
    if sys.platform != "linux" or len(os.fsencode(tempfile.gettempdir())) <= 64:
        return
    # Worker sockets append a generated directory and filename to this path.
    os.environ["TMPDIR"] = "/tmp"
    tempfile.tempdir = "/tmp"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--lidar-decoder", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=32)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full-scene-top-three", action="store_true",
                      help="Shortlist by full-scene exact IoU, then test every score for the top three")
    mode.add_argument("--x0-iou", "--four-step-x0-iou", dest="x0_iou", action="store_true",
                      help="Test both exact-IoU objectives on saved direct x0 checkpoints")
    parser.add_argument("--x0-steps", type=int, choices=(4, 8),
                        help="Select the direct x0 rollout length (default: 4)")
    parser.add_argument("--x0-bce-weight", type=int, choices=(1, 2),
                        help="Select the BCE-weighted direct x0 run")
    parser.add_argument("--best-only", action="store_true",
                        help="Sweep only the best full-scene direct x0 checkpoint")
    parser.add_argument("--extra-checkpoint", type=Path, action="append", default=[],
                        help="Include another saved checkpoint in direct x0 testing")
    args = parser.parse_args()
    if not args.x0_iou and (args.extra_checkpoint or args.x0_bce_weight is not None
                            or args.x0_steps is not None or args.best_only):
        parser.error("Direct x0 checkpoint options require --x0-iou")
    if args.best_only and args.extra_checkpoint:
        parser.error("--best-only and --extra-checkpoint cannot be combined")
    if args.batch_size < 1 or args.workers < 0:
        parser.error("Batch size must be positive and workers nonnegative")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for radar evaluation")
    if args.workers:
        configure_worker_tempdir()

    data = args.base / "sensor_fusion_outputs/sensor_fusion_outputs"
    source = args.run or data / "stage2_parallel_ground_voxel_radar_6vox_1p6m_radar_plus50"
    output = args.output_root or source / "radar_five_model_thresholds"
    cache = data / "e2e_pointnetpp1024_lpcr_stage2_partial_only_20261124"
    paths = SimpleNamespace(
        vod_root=Path("/mnt/3D10B36523559581/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC"),
        data_cache_root=cache / "fixed_frames", faulty_root=cache / "partial_loss_faults",
        support_cache_root=cache / "radar_support6vox_1p6m", fault_region_root=cache / "fault_regions",
        radar_cache_root=cache / "radar_filtered_cache6vox_1p6m", radar_encoder="voxel",
        min_distinct_radar_voxels=6, workers=args.workers, prefetch_factor=2, seed=3103)
    decoder_rel = "minkowski_lidar_ae_stage2grid_20261125/model/best.ckpt"
    decoder_paths = [args.lidar_decoder] if args.lidar_decoder else [
        args.base / "sensor_fusion_outputs" / decoder_rel, data / decoder_rel]
    radar_checkpoint = source / "radar_assets/best_encoder.ckpt"
    faulty_checkpoint = source / "radar_stage2/faulty_lidar_voxel/best.ckpt"
    device = torch.device("cuda")
    schedule = cosine_alpha_bars(device=device)
    ae_model = conditioner = loader = None
    reference_hashes = None

    def load_model(saved):
        nonlocal ae_model, conditioner
        identity = saved["identity"]
        shared_grid = identity["architecture"] == SHARED_GRID_SPCONV
        if ae_model is None:
            decoder_checkpoint = next((path for path in decoder_paths
                                       if path.is_file() and sha256(path) == reference_hashes[0]), None)
            if (decoder_checkpoint is None or sha256(radar_checkpoint) != reference_hashes[1]
                    or sha256(faulty_checkpoint) != reference_hashes[2]):
                parser.error("Frozen radar, faulty-LiDAR, or decoder checkpoints do not match")
            ae = torch.load(decoder_checkpoint, map_location="cpu", weights_only=True)
            if ae["grid"] != asdict(GRID) or ae["model"] != {"width": 32, "levels": 1}:
                parser.error("Expected the audited stride-2 width-32 Minkowski decoder")
            ae_model = SparseVoxelAutoencoder(width=32, levels=1).to(device)
            ae_model.load_state_dict(ae["model_state"])
            ae_model.eval().requires_grad_(False)
        if conditioner is None or conditioner.shared_grid != shared_grid:
            conditioner = None
            conditioner = FrozenConditioning(
                radar_variant="voxel", lidar_variant="voxel", radar_checkpoint=radar_checkpoint,
                lidar_checkpoint=faulty_checkpoint, device=device, shared_grid=shared_grid,
                expected_decoder_sha256=reference_hashes[0],
                expected_fault_manifests={split: sha256(paths.faulty_root / split / "manifest.json")
                                          for split in ("train", "val")})
        model = build_backbone(identity["architecture"], width=identity["backbone_width"]).to(device)
        model.load_state_dict(saved["model"])
        return model.eval().requires_grad_(False), ae_model, conditioner

    targets = {}
    output.mkdir(parents=True, exist_ok=True)
    if args.x0_iou:
        steps = args.x0_steps or 4
        bce_weight = args.x0_bce_weight or (2 if steps == 8 else 1)
        if (steps, bce_weight) not in X0_BEST:
            parser.error(f"No configured direct x0 run for {steps} steps and BCE {bce_weight}")
        best_path = source / X0_BEST[steps, bce_weight]
        tuned_best = best_path.with_name("best_full_scene_iou.ckpt")
        if tuned_best.is_file():
            best_path = tuned_best
        prefix = "four_step" if steps == 4 else "eight_step"
        bce_suffix = "_bce2" if bce_weight == 2 else ""
        checkpoint_suffix = "_best" if args.best_only else ""
        report_name = f"{prefix}_x0{bce_suffix}{checkpoint_suffix}_iou_thresholds"
        result_path = output / f"{report_name}.json"
        markdown_path = output / f"{report_name}.md"
        final_path = best_path.with_name("last.ckpt")
        if not best_path.is_file():
            parser.error(f"Missing {steps}-step direct x0 best checkpoint: {best_path}")
        checkpoints = [best_path]
        if not args.best_only and final_path.is_file():
            checkpoints.append(final_path)
        checkpoints.extend(args.extra_checkpoint)
        result = {"steps": steps, "bce_weight": bce_weight, "checkpoints": []}
        baseline = None
        seen = set()
        for checkpoint in checkpoints:
            with checkpoint.open("rb") as stream:
                # The trainer can atomically replace the file while evaluation runs.
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
                stream.seek(0)
                saved = torch.load(stream, map_location="cpu", weights_only=True)
            if digest in seen:
                continue
            seen.add(digest)
            identity = saved["identity"]
            training = identity["training"]
            hashes = checkpoint_assets(saved, paths, checkpoint)
            if checkpoint in (best_path, final_path) and training.get("bce_weight") != bce_weight:
                parser.error(f"Expected BCE weight {bce_weight} in {checkpoint}")
            if (identity["architecture"] != SHARED_GRID_SPCONV or
                    training.get("prediction_type") != "x0" or training["validation_steps"] != steps):
                parser.error(f"Expected a {steps}-step shared-grid direct x0 checkpoint: {checkpoint}")
            if loader is None:
                reference_hashes = hashes
                loader, result["frames"] = _build_loader(paths, "val", limit=None, batch_size=args.batch_size)
            if hashes != reference_hashes:
                parser.error(f"Frozen assets in {checkpoint} differ from the run's best checkpoint")
            model, decoder, conditioner = load_model(saved)
            scores, hits, target_count = collect_exact_scores(
                f"{steps}-step direct x0, epoch {saved['epoch']}", loader, model, decoder,
                conditioner, schedule, device, training, targets)
            if baseline is None:
                history_entry = {"epoch": saved["epoch"], "checkpoint": str(best_path),
                                 "comparison": {"exact_sweep": [{"eligible_target": target_count}]}}
                baseline = baseline_counts(
                    {"frames": result["frames"], "models": {"best": history_entry}},
                    allow_other_epochs=True)
                result["baseline_tp"], result["baseline_union"] = baseline
                expected_targets = target_count
            if target_count != expected_targets:
                raise RuntimeError(f"Validation targets changed during the {checkpoint.name} sweep")
            gate, full = best_iou_breakpoints(scores, hits, ((0, target_count), baseline))
            result["checkpoints"].append({
                "epoch": saved["epoch"], "checkpoint": str(checkpoint),
                "checkpoint_sha256": digest, "gate_targets": target_count,
                "thresholds": {"gate": gate, "full_scene": full}})
            del scores, hits, model, saved
            temporary = result_path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            temporary.replace(result_path)
            markdown_path.write_text(x0_iou_table(result), encoding="utf-8")
        print("\n" + x0_iou_table(result))
        print(f"Table: {markdown_path}")
        return

    floors = None
    previous_path = output / "threshold_comparison.json"
    previous = json.loads(previous_path.read_text(encoding="utf-8")) if previous_path.is_file() else {}
    report = {"frames": 0, "models": dict(previous.get("models", {}))}
    for index, (name, relative) in enumerate(RUNS.items()):
        checkpoint = source / relative
        if not checkpoint.is_file():
            if index == 0:
                parser.error(f"Missing original checkpoint needed for matched precision: {checkpoint}")
            report["models"][name] = {"status": "Checkpoint missing", "checkpoint": str(checkpoint)}
            write_report(output, report)
            print(f"Skipping {name}, checkpoint missing: {checkpoint}", flush=True)
            continue
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        identity = saved["identity"]
        frozen_hashes = checkpoint_assets(saved, paths, checkpoint)
        if index == 0:
            reference_hashes = frozen_hashes
            loader, report["frames"] = _build_loader(paths, "val", limit=None, batch_size=args.batch_size)
        if frozen_hashes != reference_hashes:
            parser.error(f"Frozen assets in {checkpoint} differ from the original checkpoint")
        digest = sha256(checkpoint)
        prior = previous.get("models", {}).get(name, {})
        compatible = (prior.get("checkpoint_sha256") == digest and previous.get("frames") == report["frames"]
                      and (index == 0 or previous.get("precision_floors") == floors))
        if compatible and args.full_scene_top_three:
            report["models"][name] = prior
            floors = previous["precision_floors"]
            report["precision_floors"] = floors
            print(f"Reusing saved grid sweep for {name} (epoch {prior['epoch']})", flush=True)
            continue
        if compatible:
            proved, matched = best_matched_iou(prior["comparison"])
            if proved:
                comparison = dict(prior["comparison"], best_matched_exact_iou=matched)
                report["models"][name] = dict(prior, comparison=comparison)
                floors = previous["precision_floors"]
                report["precision_floors"] = floors
                write_report(output, report)
                print(f"Reusing saved sweep for {name} (epoch {prior['epoch']})", flush=True)
                continue
        if index == 0 and not compatible:
            report["models"].clear()
        model, decoder, conditioner = load_model(saved)
        training = identity["training"]
        print(f"Scoring {name}, epoch {saved['epoch']} with {training['validation_steps']} steps", flush=True)
        sweep = collect_scores(name, loader, model, decoder, conditioner, schedule, device, training, targets)
        comparison, floors = score_thresholds(sweep, name, floors)
        if index == 0 and previous.get("precision_floors") != floors:
            report["models"].clear()
        report["precision_floors"] = floors
        report["models"][name] = dict(epoch=saved["epoch"], steps=training["validation_steps"],
                                     checkpoint=str(checkpoint), checkpoint_sha256=digest,
                                     comparison=comparison)
        write_report(output, report)
        del sweep, model, saved

    if args.full_scene_top_three:
        evaluate_top_three(report, output, loader, load_model, schedule, device, targets)
        return
    print("\n" + markdown(report, matched_iou_only=True))
    print(f"Best matched-IoU table: {output / 'best_matched_iou.md'}")
    print(f"Full threshold table: {output / 'threshold_comparison.md'}")


if __name__ == "__main__":
    main()
