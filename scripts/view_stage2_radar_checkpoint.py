"""Preview the tuned radar checkpoint on a few validation frames."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from models.lidar_minkowski_ae import build_lidar_autoencoder
from models.radar_lidar_stage1.sparse import encode_keys
from models.radar_lidar_stage2.benchmark_backbones import FINE_GRID_SPCONV, build_backbone
from models.radar_lidar_stage2.benchmark_conditioning import FrozenConditioning
from models.radar_lidar_stage2.clean_selected_metrics import full_frame_voxels
from models.radar_lidar_stage2.fine_grid_latent import FINE_WIDTHS
from models.radar_lidar_stage2.ground_range_geometry import in_roi, voxel_keys
from models.radar_lidar_stage2.sparse_geometry import GRID
from models.radar_lidar_stage2.sparse_residual import cosine_alpha_bars
from models.radar_lidar_stage2.stage2_io import sha256
from scripts.evaluate_parallel_stage2_completion import _verify_manifest, radar_added_xyz
from scripts.train_stage2_minkowski_completion import (
    REVISION, TUNED_CHECKPOINTS, _dataset, _prepare, _sample,
)
from scripts.visualize_parallel_stage2_completion import PAGE, _encoded
from scripts.visualize_stage2_five_backbones_legacy import select_frames


def validation_summary(selection):
    if selection["objective"] == "full_scene":
        baseline = selection["iou"] - selection["gain"]
        return (f"validation full-scene exact IoU {baseline:.2%} → {selection['iou']:.2%}"
                f" ({100 * selection['gain']:+.2f} pp)")
    return f"validation in-gate exact IoU {selection['iou']:.2%}"


def write_preview(output, selection, samples, *, fusion_summary=None):
    title = ("Radar-conditioned LiDAR completion" if fusion_summary is None else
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
    if fusion_summary is None:
        page = page.replace("  $('layers').append(control);",
                            "  if (id !== 'ground') $('layers').append(control);")
    else:
        page = page.replace("'Ground diffusion'", "'LiDAR ground additions'")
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
    output.write_text(page.replace("__CATALOG__", json.dumps(samples).replace("<", "\\u003c")),
                      encoding="utf-8")


def exact_iou(cells, reference):
    hits = int(torch.isin(encode_keys(cells, GRID.shape_zyx), reference).sum())
    union = len(cells) + len(reference) - hits
    return hits / union if union else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--vod-root", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--objective", choices=tuple(TUNED_CHECKPOINTS))
    parser.add_argument("--autoencoders", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--frame-ids", nargs="+")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--latent-audit", action="store_true",
                       help="Measure the actual normalized latents and noise contributions")
    group.add_argument("--ground-predictions", type=Path,
                       help="Score both heads and their voxel union on all validation frames")
    group.add_argument("--fusion-preview", type=Path,
                       help="Preview scored samples from a completed two-head evaluation folder")
    args = parser.parse_args()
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
            "fusion_metrics" if args.ground_predictions else "preview")
    output = args.output or (args.fusion_preview / "preview" if args.fusion_preview else
                             run / f"radar_{args.objective}_{mode}")
    cache = args.cache or base / "Cache"
    vod = args.vod_root or (base.parent /
        "View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC")
    if not checkpoint.is_file():
        parser.error(f"Checkpoint missing at {checkpoint}. Supply its saved path with --checkpoint.")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    identity, selection = saved["identity"], saved.get("iou_selection", {})
    if (identity["revision"] != REVISION or identity["grid"] != asdict(GRID)
            or identity["architecture"] != FINE_GRID_SPCONV or identity.get("spconv_levels") != 3
            or selection.get("objective") != args.objective):
        parser.error(f"Provide the three-level fine-grid {checkpoint_name}")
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
    for name in ("lidar_checkpoint", "faulty_lidar_checkpoint", "radar_checkpoint"):
        if sha256(getattr(paths, name)) != identity[name + "_sha256"]:
            parser.error(f"{name} differs from the frozen checkpoint used by the run")
    _verify_manifest(identity, paths, "val")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for Stage II SpConv inference")
    device = torch.device("cuda")
    decoder_spec = {"width": FINE_WIDTHS[0], "levels": 0}
    decoder = build_lidar_autoencoder(**decoder_spec).to(device)
    decoder_payload = torch.load(paths.lidar_checkpoint, map_location="cpu", weights_only=True)
    decoder.load_state_dict(decoder_payload["model_state"])
    decoder.eval().requires_grad_(False)
    model = build_backbone(identity["architecture"], width=identity["backbone_width"],
                           spconv_levels=identity["spconv_levels"],
                           point_offsets=training.get("point_offset_weight", 0) > 0).to(device)
    model.load_state_dict(saved["model"])
    model.eval().requires_grad_(False)
    conditioner = FrozenConditioning(
        radar_variant=paths.radar_encoder, lidar_variant=identity["faulty_lidar_encoder"],
        radar_checkpoint=paths.radar_checkpoint, lidar_checkpoint=paths.faulty_lidar_checkpoint,
        device=device, shared_grid=True, fine_grid=True,
        expected_decoder_sha256=identity["lidar_checkpoint_sha256"],
        expected_fault_manifests={split: sha256(paths.faulty_root / split / "manifest.json")
                                  for split in ("train", "val")},
    )
    schedule = cosine_alpha_bars(device=device)
    dataset = _dataset(paths, "val", limit=None)
    indices = {frame.frame_id: i for i, frame in enumerate(dataset.dataset.frames)}
    frames = args.frame_ids
    if frames is None:
        frames = (list(indices) if args.ground_predictions else
                  select_frames(list(indices), dataset.fault_kinds,
                                count=args.count, seed=training["seed"]))
    if not frames or len(set(frames)) != len(frames) or any(frame not in indices for frame in frames):
        parser.error("Provide unique frame IDs belonging to the validation split")
    output.mkdir(parents=True, exist_ok=True)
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

    print(f"Epoch {saved['epoch']} · {validation_summary(selection)}"
          f" · threshold {selection['threshold']:.9g}", flush=True)
    if args.fusion_preview:
        from scripts.view_stage2_head_union import make_preview_samples

        samples, summary = make_preview_samples(
            dataset, indices, frames, args.fusion_preview, output, predict_radar,
            checkpoint, identity["manifests"]["val"]["faulty"],
        )
        viewer = output / "index.html"
        write_preview(viewer, selection, samples, fusion_summary=summary)
        print(f"Open {viewer.resolve().as_uri()}", flush=True)
        return
    if args.ground_predictions:
        from scripts.measure_stage2_head_union import score

        score(dataset, indices, frames, args.ground_predictions, predict_radar, output,
              training["batch_size"], selection, checkpoint,
              identity["manifests"]["val"]["faulty"])
        return

    samples = []
    for frame in frames:
        row = dataset[indices[frame]]
        added, = predict_radar([row])
        clean, faulty = row["full_clean_xyz"], row["faulty_xyz"]
        predicted = torch.from_numpy(np.column_stack(
            (np.zeros(len(added), dtype=np.int64), voxel_keys(added)[:, ::-1])))
        reference, observed, completed = full_frame_voxels(clean, faulty, predicted)
        reference_keys = encode_keys(reference, GRID.shape_zyx)
        before = exact_iou(observed, reference_keys)
        after = exact_iou(completed, reference_keys)
        summary = (f"{len(added):,} radar-conditioned additions · "
                   f"frame full-scene exact IoU {before:.2%} → {after:.2%}"
                   f" ({100 * (after - before):+.2f} pp)")
        print(f"{frame} · {summary}", flush=True)
        clean, faulty = clean.numpy(), faulty.numpy()
        clean, faulty = clean[in_roi(clean)], faulty[in_roi(faulty)]
        filename = f"{frame}.npz"
        np.savez_compressed(output / filename, clean_xyz=clean, faulty_xyz=faulty,
                            radar_added_xyz=added)
        fault = row["fault_kind"].rsplit("_", 1)[-1] + "% partial loss"
        samples.append(dict(frame=frame, fault=fault, npz=filename, summary=summary,
                            points=dict(clean=_encoded(clean), faulty=_encoded(faulty),
                                        radar=_encoded(added), ground="", radar_unique=len(added))))
    viewer = output / "index.html"
    write_preview(viewer, selection, samples)
    print(f"Open {viewer.resolve().as_uri()}", flush=True)


if __name__ == "__main__":
    main()
