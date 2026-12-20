"""Preview the tuned radar checkpoint on a few validation frames."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import torch

from Fault_Localization_Model.hercules_dataset import HerculesSynchronizationError
from Fault_Localization_Model.vod_dataset.vod_io import align_radar_to_lidar
from models.lidar_minkowski_ae import build_lidar_autoencoder
from models.radar_lidar_stage1.sparse import encode_keys
from models.radar_lidar_stage2.benchmark_backbones import FINE_GRID_SPCONV, build_backbone
from models.radar_lidar_stage2.benchmark_conditioning import FrozenConditioning
from models.radar_lidar_stage2.clean_selected_metrics import full_frame_voxels
from models.radar_lidar_stage2.fine_grid_latent import FINE_WIDTHS
from models.radar_lidar_stage2.ground_range_geometry import in_roi, voxel_keys
from models.radar_lidar_stage2.radar_ground_targets import (
    RadarGroundCache, RadarReconstruction, ground_target_mask,
)
from models.radar_lidar_stage2.sparse_geometry import GRID
from models.radar_lidar_stage2.sparse_residual import cosine_alpha_bars
from models.radar_lidar_stage2.stage2_io import sha256
from scripts.evaluate_parallel_stage2_completion import _verify_manifest, _voxel_ids, merge_additions, radar_added_xyz
from scripts.prepare_hercules_stage2 import session_inputs, stacked_radar
from scripts.train_stage2_minkowski_completion import (
    REVISION, TUNED_CHECKPOINTS, _dataset, _prepare, _sample,
)
from scripts.visualize_parallel_stage2_completion import PAGE, _encoded
from scripts.visualize_stage2_five_backbones_legacy import select_frames


def validation_summary(selection):
    if selection.get("preview_threshold_override"):
        return "validation samples"
    if selection["objective"] == "full_scene":
        baseline = selection["iou"] - selection["gain"]
        return (f"validation full-scene exact IoU {baseline:.2%} → {selection['iou']:.2%}"
                f" ({100 * selection['gain']:+.2f} pp)")
    return f"validation in-gate exact IoU {selection['iou']:.2%}"


def order_radar_sweeps(returns, sweep_count=20):
    """Sort radar points newest first and count each prefix of the stack."""
    sweep = returns[:, 6]
    age = -sweep.astype(np.int32)
    if not np.all((sweep == -age) & (age >= 0) & (age < sweep_count)):
        raise ValueError(f"Expected integer radar sweep indices from {1 - sweep_count} through 0")
    order = np.argsort(age, kind="stable")
    counts = np.bincount(age, minlength=sweep_count).cumsum().tolist()
    return returns[order, :3], sweep[order].astype(np.int8), counts


def add_radar_sweep_slider(page, sweep_count):
    page = page.replace(
        '  <div id="layers"',
        f'''  <div class="toolbar">
    <label for="radar-sweeps">Latest radar sweeps</label>
    <input id="radar-sweeps" type="range" min="1" max="{sweep_count}" value="{sweep_count}" step="1">
    <output id="radar-sweep-count" for="radar-sweeps"></output>
  </div>
  <div id="layers"''',
    )
    page = page.replace(
        "radarUnique: data.radar_unique};",
        """radarUnique: data.radar_unique, radarSweepCounts: sample.radar_sweep_counts};
    showRadarSweepCount();""",
    )
    page = page.replace(
        """    const end = id === 'radar' && checks.ground.checked ? 3 * active.radarUnique : points.length;""",
        """    let end = id === 'radar' && checks.ground.checked ? 3 * active.radarUnique : points.length;
    if (id === 'radar_input') end = 3 * active.radarSweepCounts[Number($('radar-sweeps').value) - 1];""",
    )
    return page.replace(
        "function redraw() {",
        """function showRadarSweepCount() {
  const slider = $('radar-sweeps'), sweeps = Number(slider.value);
  const points = active ? active.radarSweepCounts[sweeps - 1] : 0;
  $('radar-sweep-count').textContent = sweeps + ' / ' + slider.max + ' · ' + points.toLocaleString() + ' radar points';
}
$('radar-sweeps').addEventListener('input', () => {
  showRadarSweepCount();
  redraw();
});

function redraw() {""",
    )


def extended_hercules_history(vod, frames, available, faults, sweep_count, *, allow_substitutions):
    plan_path = vod / "dataset_plan.json"
    if not plan_path.is_file():
        raise ValueError(f"--hercules-sweeps requires the HeRCULES pair plan at {plan_path}")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    raw = Path(plan["dataset"])
    timestamps = {}
    for recording, split in plan["sessions"].items():
        if split != "val":
            continue
        receipt = json.loads((vod / "recordings" / f"{recording}.json").read_text(encoding="utf-8"))
        timestamps.update({frame: (recording, timestamp) for frame, timestamp in receipt["frames"]})

    @lru_cache(maxsize=4)
    def inputs(recording):
        return session_inputs(raw / recording)[1:]

    history, selected = {}, []
    reserved = set(frames)
    for frame in frames:
        candidates = [frame]
        if allow_substitutions:
            candidates.extend(other for other in available
                              if other not in reserved and faults[other] == faults[frame])
        for candidate in candidates:
            if candidate in history:
                continue
            recording, timestamp = timestamps[candidate]
            data = inputs(recording)
            try:
                stack = stacked_radar(timestamp, *data, plan["doppler_sign"], sweeps=sweep_count)
            except HerculesSynchronizationError as error:
                if not allow_substitutions:
                    raise ValueError(f"Frame {candidate} cannot supply {sweep_count} sweeps: {error}") from error
                print(f"Skipping preview frame {candidate}: {error}", flush=True)
                continue
            aligned = align_radar_to_lidar(stack, data[-1])
            history[candidate] = aligned[in_roi(aligned[:, :3])]
            selected.append(candidate)
            break
        else:
            raise ValueError(f"No {sweep_count}-sweep preview available for fault {faults[frame]}")
    return selected, history


def write_preview(output, selection, samples, *, fusion_summary=None, show_ground_head=False):
    title = ("Radar-conditioned LiDAR completion" if fusion_summary is None and not show_ground_head else
             "Combined LiDAR ground and radar reconstruction")
    summary = (f"Epoch {selection['epoch']} · {validation_summary(selection)}"
               f" · threshold {selection['threshold']:.9g}" if fusion_summary is None else
               fusion_summary)
    page = PAGE.replace("Stage II reconstruction samples", title)
    page = page.replace(
        f"<h1>{title}</h1>", f"<h1>{title}</h1><p>{summary}</p>",
    )
    page = page.replace("Test frame", "Validation frame")
    page = page.replace("'Radar diffusion'", "'Radar-conditioned additions'")
    if fusion_summary is None and not show_ground_head:
        page = page.replace("  $('layers').append(control);",
                            "  if (id !== 'ground') $('layers').append(control);")
    else:
        page = page.replace("'Ground diffusion'", "'LiDAR ground additions'")
    marker = "  ['clean', 'Clean LiDAR', '#cfdae5', false],"
    extra_layers = []
    stack_slider = "radar_sweep_counts" in samples[0]
    extended_history = samples[0].get("aligned_radar_history", False)
    if "ground_truth" in samples[0]["points"]:
        extra_layers.append("""
  ['ground_truth', 'Clean ground', '#a8de73', false],
  ['non_ground_truth', 'Clean non-ground', '#a598ff', false],
  ['radar_leakage', 'Radar ground leakage', '#ff596e', true],""")
    if "radar_input" in samples[0]["points"]:
        shown = "true" if stack_slider else "false"
        radar_label = "Aligned radar history" if extended_history else "Filtered radar input"
        extra_layers.append(f"\n  ['radar_input', '{radar_label}', '#43d8e7', {shown}],")
    if "combined" in samples[0]["points"]:
        label = "Combined reconstruction" if show_ground_head or fusion_summary else "Faulty + radar"
        extra_layers.append(f"\n  ['combined', '{label}', '#e8e7a2', false],")
    if "shared_xyz" in samples[0]["points"]:
        extra_layers.append("\n  ['shared_xyz', 'Shared radar and LiDAR voxels', '#ff66ed', true],")
    page = page.replace(marker, marker + "".join(extra_layers))
    page = page.replace(
        """    const response = await fetch(sample.file);
    if (!response.ok) throw new Error('HTTP ' + response.status);
    const data = await response.json();""",
        "    const data = sample.points;",
    )
    start = page.index("    $('status').textContent = [")
    end = page.index("    $('download').href", start)
    page = page[:start] + """    $('status').textContent = sample.summary;
""" + page[end:]
    if stack_slider:
        page = add_radar_sweep_slider(page, len(samples[0]["radar_sweep_counts"]))
    if extended_history:
        page = page.replace(
            '<label for="radar-sweeps">Latest radar sweeps</label>',
            '<label for="radar-sweeps">Latest radar sweeps</label>'
            '<span>The reconstruction uses the trained 20-sweep input.</span>',
        )
    output.write_text(page.replace("__CATALOG__", json.dumps(samples).replace("<", "\\u003c")),
                      encoding="utf-8")


def exact_iou(cells, reference):
    hits = int(torch.isin(encode_keys(cells, GRID.shape_zyx), reference).sum())
    union = len(cells) + len(reference) - hits
    return hits / union if union else 0.0


def ground_preview_layers(cache, row, radar, union):
    clean, faulty = np.asarray(row["full_clean_xyz"]), np.asarray(row["faulty_xyz"])
    ground = ground_target_mask(cache.load(row["frame_id"])).numpy()
    inside = in_roi(clean)
    ground_truth = clean[inside & ground]
    non_ground = clean[inside & ~ground]
    ground_keys = np.setdiff1d(_voxel_ids(ground_truth), _voxel_ids(non_ground))
    leakage = radar[np.isin(_voxel_ids(radar), ground_keys)]
    return {"ground_truth": ground_truth, "non_ground_truth": non_ground,
            "radar_input": np.asarray(row["filtered_radar"])[:, :3],
            "radar_leakage": leakage,
            "combined": np.concatenate((faulty[in_roi(faulty)], union))}


def describe_overlap(ground, radar, union):
    """Keep the original LiDAR point when showing a voxel predicted by both heads."""
    ground_keys, radar_keys = _voxel_ids(ground), _voxel_ids(radar)
    shared = ground[np.isin(ground_keys, radar_keys)]
    radar_unique = ~np.isin(radar_keys, ground_keys)
    counts = {"lidar_ground": len(ground), "radar": len(radar),
              "shared": len(shared), "union": len(union)}
    return shared, radar_unique, counts


def export_ground_samples(project, base, cache, output, frames, *, device="cuda"):
    project = project.resolve()
    run_name = "lidar_ground_completion_estimated_centroids"
    subset = ["--frame-ids", *frames] if frames is not None else []
    subprocess.run(
        [sys.executable, "-u", "-m", "scripts.export_lidar_ground_additions",
         "--cache", str(cache / run_name), "--stage2-cache", str(cache),
         "--best-run-root", str(base / "sensor_fusion_outputs" / run_name),
         "--output", str(output.resolve()), "--device", device, *subset],
        cwd=project, env={**os.environ, "PYTHONPATH": str(project)}, check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--vod-root", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--expected-checkpoint-epoch", type=int)
    parser.add_argument("--threshold", type=float, help="Override the saved threshold for the preview")
    parser.add_argument("--objective", choices=tuple(TUNED_CHECKPOINTS))
    parser.add_argument("--autoencoders", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--frame-ids", nargs="+")
    parser.add_argument("--ground-layers", action="store_true",
                        help="Overlay cached clean ground/non-ground, radar input and ground leakage")
    parser.add_argument("--radar-stack-slider", action="store_true",
                        help="Show the latest 1–20 sweeps of the saved radar input")
    parser.add_argument("--hercules-sweeps", type=int, choices=(20, 40),
                        help="Build an aligned raw radar history for the selected HeRCULES samples")
    parser.add_argument("--radar-ground-cache-root", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--latent-audit", action="store_true",
                       help="Measure the actual normalized latents and noise contributions")
    group.add_argument("--ground-predictions", type=Path,
                       help="Score both heads and their voxel union on all validation frames")
    group.add_argument("--fusion-preview", type=Path,
                       help="Preview scored samples from a completed two-head evaluation folder")
    group.add_argument("--preview-ground-root", type=Path,
                       help="Preview samples with existing validation ground predictions")
    group.add_argument("--ground-project", type=Path,
                       help="Generate matching samples from the best compatible LiDAR ground checkpoint")
    parser.add_argument("--score-overall", action="store_true",
                        help="Evaluate both heads on all validation frames using --ground-project")
    parser.add_argument("--low-memory", action="store_true",
                        help="Export ground predictions on CPU and score one radar frame at a time")
    args = parser.parse_args()
    if args.hercules_sweeps is not None:
        args.radar_stack_slider = True
    if args.threshold is not None and (not 0 <= args.threshold <= 1 or
            args.score_overall or args.ground_predictions or args.fusion_preview or args.latent_audit):
        parser.error("--threshold must be between 0 and 1 and is supported for sample previews")
    if args.score_overall and (not args.ground_project or args.frame_ids):
        parser.error("--score-overall requires --ground-project and uses the entire validation split")
    full_score = bool(args.ground_predictions) or args.score_overall
    if args.radar_stack_slider and (args.fusion_preview or args.latent_audit or full_score):
        parser.error("--radar-stack-slider requires a sample preview")
    base = args.base
    run = base / "sensor_fusion_outputs/stage2_fine_grid_256"
    recorded_checkpoint = None
    if args.fusion_preview:
        report_path = args.fusion_preview / "fault_area_iou.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        recorded_checkpoint = Path(report["radar_checkpoint"])
        if args.objective is None:
            args.objective = report["radar_selection"]["objective"]
    args.objective = args.objective or "in_gate"
    checkpoint_name = TUNED_CHECKPOINTS[args.objective]
    checkpoint = (args.checkpoint or recorded_checkpoint or
                  run / "spconv_3level_mse0.5_bce1.5" / checkpoint_name)
    autoencoders = args.autoencoders or run / "autoencoders"
    mode = ("latent_audit" if args.latent_audit else
            "fusion_metrics" if full_score else "preview")
    output = args.output or (args.fusion_preview / "preview" if args.fusion_preview else
                             run / f"radar_{args.objective}_{mode}")
    cache = args.cache or base / "Cache"
    vod = args.vod_root or (base.parent /
        "View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC")
    if not checkpoint.is_file():
        parser.error(f"Checkpoint missing at {checkpoint}. Supply its saved path with --checkpoint.")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if args.expected_checkpoint_epoch is not None and saved["epoch"] != args.expected_checkpoint_epoch:
        parser.error(f"Expected epoch {args.expected_checkpoint_epoch}, "
                     f"found epoch {saved['epoch']} in {checkpoint}")
    identity, selection = saved["identity"], saved.get("iou_selection", {})
    if (identity["revision"] != REVISION or identity["grid"] != asdict(GRID)
            or identity["architecture"] != FINE_GRID_SPCONV or identity.get("spconv_levels") != 3
            or selection.get("objective") != args.objective):
        parser.error(f"Provide the three-level fine-grid {checkpoint_name}")
    if args.radar_stack_slider and identity["radar_encoder"] != "voxel":
        parser.error("--radar-stack-slider requires the per-sweep VoxelNet radar cache")
    if args.threshold is not None and args.threshold != selection["threshold"]:
        selection = {**selection, "threshold": args.threshold, "preview_threshold_override": True}
    training = identity["training"]
    paths = SimpleNamespace(
        vod_root=vod, data_cache_root=cache / "fixed_frames",
        support_cache_root=cache / "radar_support6vox_1p6m",
        faulty_root=cache / "partial_loss_faults", fault_region_root=cache / "fault_regions",
        radar_cache_root=cache / "radar_filtered_cache6vox_1p6m",
        radar_encoder=identity["radar_encoder"],
        min_distinct_radar_voxels=identity["min_distinct_radar_voxels"],
        lidar_checkpoint=autoencoders / "clean_lidar/best.ckpt",
        faulty_lidar_checkpoint=autoencoders / "faulty_lidar_voxel/best.ckpt",
        radar_checkpoint=autoencoders / "radar_voxel/best.ckpt",
    )
    ground_cache = None
    valid_ground_frames = None
    if args.ground_layers:
        paths.radar_ground_cache_root = args.radar_ground_cache_root or cache / "radar_ground_targets"
        config = training.get("radar_reconstruction")
        # A previous checkpoint can also be inspected with the new clean ground labels.
        config = RadarReconstruction.from_mapping(config) if config else RadarReconstruction()
        ground_cache = RadarGroundCache(paths, "val", config)
        manifest = ground_cache.manifest()
        recorded = identity.get("ground_target_manifests", {}).get("val")
        if recorded and sha256(ground_cache.manifest_path) != recorded:
            parser.error("Cached preview labels differ from the checkpoint's training run")
        valid_ground_frames = set(manifest["labelled_frames"])
    for name in ("lidar_checkpoint", "faulty_lidar_checkpoint", "radar_checkpoint"):
        if sha256(getattr(paths, name)) != identity[name + "_sha256"]:
            parser.error(f"{name} differs from the frozen checkpoint used by the run")
    _verify_manifest(identity, paths, "val")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for Stage II SpConv inference")
    dataset = _dataset(paths, "val", limit=None)
    indices = {frame.frame_id: i for i, frame in enumerate(dataset.dataset.frames)}
    ground_root = args.preview_ground_root
    available = [frame for frame in indices if valid_ground_frames is None or frame in valid_ground_frames]
    if ground_root:
        supplied = json.loads((ground_root / "manifest.json").read_text(encoding="utf-8"))
        supplied_frames = set(supplied["frame_ids"])
        available = [frame for frame in available if frame in supplied_frames]
    frames = args.frame_ids
    if frames is None:
        frames = (list(indices) if full_score else
                  select_frames(available, dataset.fault_kinds,
                                count=args.count, seed=training["seed"]))
    if not frames or len(set(frames)) != len(frames) or any(frame not in indices for frame in frames):
        parser.error("Provide unique frame IDs belonging to the validation split")
    if ground_cache and not full_score and not set(frames).issubset(valid_ground_frames):
        parser.error("Every preview frame needs valid cached ground labels")
    radar_history = {}
    if args.hercules_sweeps is not None:
        frames, radar_history = extended_hercules_history(
            vod, frames, available, dataset.fault_kinds, args.hercules_sweeps,
            allow_substitutions=args.frame_ids is None)
    output.mkdir(parents=True, exist_ok=True)
    if args.ground_project:
        ground_root = output / "ground"
        if not args.score_overall or not (ground_root / "manifest.json").is_file():
            ground_device = "cpu" if args.low_memory else "cuda"
            print(f"Exporting LiDAR ground predictions on {ground_device.upper()}", flush=True)
            export_ground_samples(args.ground_project, base.resolve(), cache.resolve(), ground_root,
                                  None if args.score_overall else frames, device=ground_device)
    ground_meta = None
    if ground_root:
        ground_meta = json.loads((ground_root / "manifest.json").read_text(encoding="utf-8"))
        if (ground_meta["split"] != "val" or not set(frames).issubset(ground_meta["frame_ids"]) or
                ground_meta["fault_manifest_sha256"] != identity["manifests"]["val"]["faulty"]):
            parser.error("Ground predictions must cover the selected validation frames and faults")
    device = torch.device("cuda")
    decoder_spec = {"width": FINE_WIDTHS[0], "levels": 0}
    decoder = build_lidar_autoencoder(**decoder_spec).to(device)
    decoder_payload = torch.load(paths.lidar_checkpoint, map_location="cpu", weights_only=True)
    decoder.load_state_dict(decoder_payload["model_state"])
    decoder.eval().requires_grad_(False)
    model = build_backbone(identity["architecture"], width=identity["backbone_width"],
                           spconv_levels=identity["spconv_levels"],
                           spconv_one_downsample=identity.get("spconv_one_downsample", False),
                           radar_only=identity.get("radar_only_features", False),
                           lidar_adapter=identity.get("lidar_feature_adapter", False),
                           spconv_wide=identity.get("spconv_wide", False),
                           spconv_initial_width=identity.get("spconv_initial_width"),
                           diffusion_channels=identity.get("diffusion_channels"),
                           point_offsets=training.get("point_offset_weight", 0) > 0).to(device)
    model.load_state_dict(saved["model"])
    model.eval().requires_grad_(False)
    fault_manifests = (None if identity.get("pretrained_faulty_lidar") else {
        split: sha256(paths.faulty_root / split / "manifest.json") for split in ("train", "val")})
    conditioner = FrozenConditioning(
        radar_variant=paths.radar_encoder, lidar_variant=identity["faulty_lidar_encoder"],
        radar_checkpoint=paths.radar_checkpoint, lidar_checkpoint=paths.faulty_lidar_checkpoint,
        device=device, shared_grid=True, fine_grid=True,
        lidar_presence_only=identity.get("radar_only_features", False),
        expected_decoder_sha256=identity["lidar_checkpoint_sha256"],
        expected_fault_manifests=fault_manifests,
    )
    schedule = cosine_alpha_bars(device=device)
    if args.latent_audit:
        from models.radar_lidar_stage2.latent_audit import LatentAudit

        audit = LatentAudit(output, schedule, training)
        for frame in frames:
            row = dataset[indices[frame]]
            prepared = _prepare([row], decoder, device, training_target=True,
                                conditioner=conditioner)
            if prepared is not None:
                print(f"Auditing {frame} · {len(prepared[1]):,} latent sites", flush=True)
                audit.add(frame, prepared, model, _sample)
        audit.finish(checkpoint, saved["epoch"])
        return

    def predict_radar(rows):
        return radar_added_xyz(
            rows, decoder, model, conditioner, schedule, device,
            scale=training["latent_scale"], steps=training["validation_steps"],
            seed=training["seed"], threshold=selection["threshold"],
            prediction_type=training.get("prediction_type", "epsilon"),
            x0_clip=training.get("x0_clip", 2.0),
        )

    print(f"Radar epoch {saved['epoch']} · threshold {selection['threshold']:.9g}", flush=True)
    if ground_meta:
        print(f"LiDAR ground epoch {ground_meta['epoch']} · threshold {ground_meta['threshold']:.9g} "
              f"· {ground_meta['checkpoint']}", flush=True)
    else:
        print(validation_summary(selection), flush=True)
    if args.fusion_preview:
        from scripts.view_stage2_head_union import make_preview_samples

        samples, summary = make_preview_samples(
            dataset, indices, frames, args.fusion_preview, output, predict_radar,
            checkpoint, identity["manifests"]["val"]["faulty"],
            ground_layers=(lambda row, radar, union: ground_preview_layers(ground_cache, row, radar, union))
            if ground_cache else None,
        )
        viewer = output / "index.html"
        write_preview(viewer, selection, samples, fusion_summary=summary)
        print(f"Open {viewer.resolve().as_uri()}", flush=True)
        return
    if full_score:
        from scripts.measure_stage2_head_union import score

        batch_size = 1 if args.low_memory else training["batch_size"]
        print(f"Radar validation batch size {batch_size}", flush=True)
        score(dataset, indices, frames, args.ground_predictions or ground_root, predict_radar, output,
              batch_size, selection, checkpoint,
              identity["manifests"]["val"]["faulty"])
        return

    samples, overlap_rows = [], []
    for frame in frames:
        row = dataset[indices[frame]]
        added, = predict_radar([row])
        clean, faulty = row["full_clean_xyz"], row["faulty_xyz"]
        ground = np.empty((0, 3), dtype=np.float32)
        union = added
        if ground_root:
            with np.load(ground_root / f"{frame}.npz", allow_pickle=False) as archive:
                ground, added, union, _ = merge_additions(
                    np.asarray(faulty), archive["xyz"], added, dataset.fault_regions.get(frame), None, None)
        shared, unique, counts = describe_overlap(ground, added, union)
        if ground_root:
            overlap_rows.append({"frame": frame, **counts})
            summary = (f"{counts['lidar_ground']:,} LiDAR ground · {counts['radar']:,} radar · "
                       f"{counts['shared']:,} shared voxels · {counts['union']:,} combined additions")
        else:
            predicted = torch.from_numpy(np.column_stack(
                (np.zeros(len(union), dtype=np.int64), voxel_keys(union)[:, ::-1])))
            reference, observed, completed = full_frame_voxels(clean, faulty, predicted)
            reference_keys = encode_keys(reference, GRID.shape_zyx)
            before, after = exact_iou(observed, reference_keys), exact_iou(completed, reference_keys)
            summary = (f"{len(added):,} radar-conditioned additions · "
                       f"frame full-scene exact IoU {before:.2%} → {after:.2%}"
                       f" ({100 * (after - before):+.2f} pp)")
        print(f"{frame} · {summary}", flush=True)
        clean, faulty = clean.numpy(), faulty.numpy()
        clean, faulty = clean[in_roi(clean)], faulty[in_roi(faulty)]
        filename = f"{frame}.npz"
        extras = ground_preview_layers(ground_cache, row, added, union) if ground_cache else {}
        sweep_meta, sweep_arrays = {}, {}
        if args.radar_stack_slider:
            displayed = radar_history[frame] if radar_history else np.asarray(row["filtered_radar"])
            extras["radar_input"], scan_index, counts = order_radar_sweeps(
                displayed, args.hercules_sweeps or 20)
            sweep_meta["radar_sweep_counts"] = counts
            if radar_history:
                sweep_meta["aligned_radar_history"] = True
            sweep_arrays["radar_sweep_index"] = scan_index
        if ground_root:
            extras.update(shared_xyz=shared, combined=np.concatenate((faulty, union)))
        radar_view = np.concatenate((added[unique], added[~unique]))
        np.savez_compressed(output / filename, clean_xyz=clean, faulty_xyz=faulty,
                            radar_added_xyz=added, ground_added_xyz=ground,
                            combined_added_xyz=union, **extras, **sweep_arrays)
        fault = row["fault_kind"].rsplit("_", 1)[-1] + "% partial loss"
        samples.append(dict(frame=frame, fault=fault, npz=filename, summary=summary,
                            **sweep_meta,
                            points=dict(clean=_encoded(clean), faulty=_encoded(faulty),
                                        radar=_encoded(radar_view), ground=_encoded(ground),
                                        radar_unique=int(unique.sum()),
                                        **{key: _encoded(xyz) for key, xyz in extras.items()})))
    viewer = output / "index.html"
    summary = None
    if ground_meta:
        summary = (f"Radar epoch {saved['epoch']} · threshold {selection['threshold']:.9g} · "
                   f"LiDAR ground epoch {ground_meta['epoch']} · threshold {ground_meta['threshold']:.9g}")
        report = {"radar_checkpoint": str(checkpoint), "radar_epoch": saved["epoch"],
                  "radar_threshold": selection["threshold"], "ground_checkpoint": ground_meta["checkpoint"],
                  "ground_epoch": ground_meta["epoch"], "ground_threshold": ground_meta["threshold"],
                  "frames": overlap_rows}
        report_path = output / "overlap.json"
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Sample overlap: {report_path}", flush=True)
    write_preview(viewer, selection, samples, fusion_summary=summary, show_ground_head=bool(ground_root))
    print(f"Open {viewer.resolve().as_uri()}", flush=True)


if __name__ == "__main__":
    main()
