"""Read-only, held-out latent and coordinate ablations for the radar AE.

This diagnostic never loads LiDAR, trains, writes checkpoints, or changes the
model. It uses the checkpoint's own validation cache hash and an independent
tuple-set occupancy counter. Set --limit to zero to audit all frames.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from scripts.audit_autoencoder_reference import aggregate, counts
from scripts.official_dpcc_radar_data import GRID_MAX, GRID_MIN, GRID_SIZE, reconstruction_counts
from scripts.pointnetpp_stage2_radar_data import Stage2RadarFrames, Stage2RadarScale
from scripts.radar_encoder_ablation import farthest_points, gather
from scripts.train_pointnetpp_stage2_radar import FixedRadarInput, build_model


def xyz_indices(points: np.ndarray) -> np.ndarray:
    xyz = np.asarray(points, dtype=np.float64)[:, :3]
    # Keep out-of-grid predictions: they are false positives, not invisible.
    return np.floor((xyz - GRID_MIN) / GRID_SIZE).astype(np.int32)


def _rates(rows: list[dict]) -> dict:
    result = aggregate(rows)
    return {key: result[key] for key in (
        "frames", "tp", "fp", "fn", "predicted", "target", "iou",
        "precision", "recall", "f1", "macro_iou", "empty_union_frames")}


def evaluate(checkpoint: Path, cache: Path, *, limit: int, seed: int) -> dict:
    source_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    identity = saved["identity"]
    frames = Stage2RadarFrames(cache, "val")
    if frames.sha256() != identity["val_manifest"]:
        raise ValueError("Validation cache hash differs from the saved checkpoint")
    scale = Stage2RadarScale.from_json(identity["scale"])
    dataset = FixedRadarInput(frames, scale, identity["input_points"], training=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    model = build_model(identity).to(device).eval()
    model.load_state_dict(saved["model"])
    fresh = build_model(identity).to(device).eval()
    np.random.seed(seed)
    entries = []
    with torch.inference_mode():
        for i in range(len(dataset)):
            if limit and len(entries) >= limit:
                break
            sample = dataset[i]
            if not sample["usable"]:
                continue
            x = sample["input"][None].to(device)
            physical_xyz = (x[..., :3] + 1) * ((model.maximum[:3] - model.minimum[:3]) / 2) + model.minimum[:3]
            index = farthest_points(physical_xyz.detach(), model.anchors)
            centers = gather(x[..., :3], index)
            features = model.encoder(physical_xyz, x[..., 3:], index)
            entries.append({"frame_id": frames.ids[i], "centers": centers.cpu(),
                            "features": features.cpu(), "input": x.cpu(),
                            "truth": sample["raw"].numpy()})
    if not entries:
        raise ValueError("No nonempty validation frames selected")
    if len(entries) < 2:
        raise ValueError("Cross-scene replacement requires at least two usable frames")

    scenarios = ["trained", "zero_features", "one_features", "gaussian_standard",
                 "gaussian_matched", "shuffle_sites", "cross_scene_features",
                 "permute_channels", "untrained_encoder", "untrained_model",
                 "zero_centers", "shuffle_centers", "anchor_only"]
    scenarios += [f"corrupt_{percent}pct" for percent in (10, 25, 50, 75, 100)]
    results: dict[str, list[dict]] = {name: [] for name in scenarios}
    original_reference_mismatches = []
    out_of_grid = {name: 0 for name in scenarios}
    chamfer = {name: {"sum": 0.0, "paired_frames": 0,
                      "predicted_points": 0, "target_points": 0}
               for name in scenarios}
    frame_stats = []
    for i, entry in enumerate(entries):
        centers = entry["centers"].to(device)
        features = entry["features"].to(device)
        truth = entry["truth"]
        reference_target = xyz_indices(truth)
        frame_stats.append({"frame_id": entry["frame_id"],
                            "input_returns": len(truth),
                            "target_voxels": len(set(map(tuple, reference_target))),
                            "anchor_voxels": len(set(map(tuple, xyz_indices(
                                scale.decode(torch.cat((centers[0].cpu(),
                                  torch.zeros((len(centers[0]), 4))), -1)).numpy()))))})
        generator = torch.Generator(device="cpu").manual_seed(seed + i)
        with torch.inference_mode():
            for name in scenarios:
                current_centers, current_features, decoder = centers, features, model.decoder
                if name == "zero_features":
                    current_features = torch.zeros_like(features)
                elif name == "one_features":
                    current_features = torch.ones_like(features)
                elif name == "gaussian_standard":
                    current_features = torch.randn(features.shape, generator=generator).to(device)
                elif name == "gaussian_matched":
                    noise = torch.randn(features.shape, generator=generator).to(device)
                    current_features = noise * features.std().clamp_min(1e-8) + features.mean()
                elif name == "shuffle_sites":
                    order = torch.randperm(features.shape[1], generator=generator).to(device)
                    current_features = features[:, order]
                elif name == "cross_scene_features":
                    current_features = entries[(i + 1) % len(entries)]["features"].to(device)
                elif name == "permute_channels":
                    order = torch.randperm(features.shape[2], generator=generator).to(device)
                    current_features = features[:, :, order]
                elif name == "untrained_encoder":
                    x = entry["input"].to(device)
                    xyz = (x[..., :3] + 1) * ((model.maximum[:3] - model.minimum[:3]) / 2) + model.minimum[:3]
                    anchor_index = farthest_points(xyz.detach(), model.anchors)
                    current_features = fresh.encoder(xyz, x[..., 3:], anchor_index)
                elif name == "untrained_model":
                    x = entry["input"].to(device)
                    xyz = (x[..., :3] + 1) * ((model.maximum[:3] - model.minimum[:3]) / 2) + model.minimum[:3]
                    anchor_index = farthest_points(xyz.detach(), model.anchors)
                    current_features = fresh.encoder(xyz, x[..., 3:], anchor_index)
                    decoder = fresh.decoder
                elif name == "zero_centers":
                    current_centers = torch.zeros_like(centers)
                elif name == "shuffle_centers":
                    order = torch.randperm(centers.shape[1], generator=generator).to(device)
                    current_centers = centers[:, order]
                elif name.startswith("corrupt_"):
                    percent = int(name.split("_")[1][:-3])
                    mask = torch.rand(features.shape, generator=generator).to(device) < percent / 100
                    noise = torch.randn(features.shape, generator=generator).to(device)
                    current_features = torch.where(mask, noise * features.std() + features.mean(), features)

                if name == "anchor_only":
                    predicted = scale.decode(torch.cat((centers[0].cpu(),
                                       torch.zeros_like(centers[0].cpu()[:, :1]).expand(-1, 4)), -1)).numpy()
                else:
                    decoded = decoder(current_centers, current_features)
                    predicted = scale.decode(decoded[0].cpu()).numpy()
                out_of_grid[name] += int(np.count_nonzero(
                    ~((predicted[:, :3] >= GRID_MIN) &
                      (predicted[:, :3] < GRID_MAX)).all(1)))
                reference = counts(xyz_indices(predicted), reference_target)
                results[name].append(reference)
                chamfer[name]["predicted_points"] += len(predicted)
                chamfer[name]["target_points"] += len(truth)
                if len(predicted) and len(truth):
                    left = cKDTree(predicted[:, :3])
                    right = cKDTree(truth[:, :3])
                    chamfer[name]["sum"] += float(
                        np.square(right.query(predicted[:, :3])[0]).mean() +
                        np.square(left.query(truth[:, :3])[0]).mean())
                    chamfer[name]["paired_frames"] += 1
                if name == "trained":
                    original = reconstruction_counts(predicted, truth)
                    if (reference["tp"] != original["voxel_tp"] or
                            reference["predicted"] != original["predicted_voxels"] or
                            reference["target"] != original["target_voxels"]):
                        original_reference_mismatches.append({
                            "frame_id": entry["frame_id"],
                            "reference": reference,
                            "original": {"tp": original["voxel_tp"],
                                         "predicted": original["predicted_voxels"],
                                         "target": original["target_voxels"]}})

    summarized = {name: _rates(rows) for name, rows in results.items()}
    baseline = summarized["trained"]["iou"]
    for value in summarized.values():
        value["delta_iou_pp"] = (value["iou"] - baseline) * 100 if value["iou"] is not None else None
    for name, value in summarized.items():
        value["out_of_grid_predicted_points_excluded_by_original_metric"] = out_of_grid[name]
        value["predicted_points"] = chamfer[name]["predicted_points"]
        value["target_points"] = chamfer[name]["target_points"]
        value["chamfer_squared_m2"] = (
            chamfer[name]["sum"] / chamfer[name]["paired_frames"]
            if chamfer[name]["paired_frames"] else None)
        value["chamfer_paired_frames"] = chamfer[name]["paired_frames"]
    return {"checkpoint": str(checkpoint), "checkpoint_sha256": source_sha,
            "checkpoint_epoch": saved["epoch"], "split": "val",
            "manifest_sha256": frames.sha256(), "frame_ids": [e["frame_id"] for e in entries],
            "seed": seed, "voxel_origin_xyz": GRID_MIN.tolist(),
            "voxel_size_xyz": GRID_SIZE.tolist(), "input_points": identity["input_points"],
            "anchors": identity["anchors"], "feature_channels": identity["width"],
            "original_reference_mismatches": original_reference_mismatches,
            "frame_stats": frame_stats, "scenarios": summarized}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=16)
    parser.add_argument("--seed", type=int, default=3103)
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be nonnegative")
    report = evaluate(args.checkpoint, args.cache_root, limit=args.limit, seed=args.seed)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, row in report["scenarios"].items():
        print(f"{name}: IoU={row['iou']:.4f}, TP={row['tp']}, FP={row['fp']}, FN={row['fn']}")
    print(f"Report: {args.output_json}")


if __name__ == "__main__":
    main()
