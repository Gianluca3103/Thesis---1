"""Compare radar density rules inside the current partial-loss Stage II area.

This is a geometry diagnostic. It uses the same fixed 20-sweep frames,
partial-loss injector footprints, and observed-voxel exclusion as Stage II.
It does not run an encoder, decoder, or diffusion model.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import html
import json
from pathlib import Path
import random

import numpy as np
from scipy.spatial import cKDTree
import torch
from tqdm import tqdm

from models.radar_lidar_crossmodal_v1.hierarchical_gate import missing_target, quantize
from models.radar_lidar_crossmodal_v1.pipeline_data import paired_dataset
from models.radar_lidar_crossmodal_v1.radar_pruner import unique_radar_voxel_centers
from models.radar_lidar_crossmodal_v1.radar_pruner_cache import (
    RadarSupportCache, identity as support_identity)
from models.radar_lidar_crossmodal_v1.radar_voxel_gate import filter_radar_valid
from models.radar_lidar_stage2.fault_data import load_faulty
from models.radar_lidar_stage2.fault_only_gate import fault_only_coordinates
from models.radar_lidar_stage2.fault_region import FaultRegionCache, cache_identity
from models.radar_lidar_stage2.mild_fault_data import PARTIAL_ONLY_TYPES, PARTIAL_ONLY_VERSION
from models.radar_lidar_stage2.sparse_geometry import GRID
from scripts.compare_radar_geometry_radii import CENTERS, SHAPE
from scripts.compare_radar_support_rules import _viewer_html, _xyz, flat_indices


RADAR_VARIANT = "radar_20frames_verified_doppler_radial"
RULES = ((12, 1.6), (12, 2.0), (8, 1.6), (6, 1.6),
         (14, 2.0), (16, 2.0), (16, 2.2), (18, 2.2))
RULE_NAMES = tuple(f"{count}@{radius:.1f}m" for count, radius in RULES)
COUNTS = tuple(sorted({count for count, _ in RULES}))
COUNT_COLUMN = {count: i for i, count in enumerate(COUNTS)}
MAX_RADIUS = max(radius for _, radius in RULES)
FULL_FAULT_MASK = np.ones(SHAPE, dtype=np.bool_)


def fault_cell_indices(region: dict) -> np.ndarray:
    """The same inward-margin partial-loss footprint used by Stage II."""
    return flat_indices(fault_only_coordinates(FULL_FAULT_MASK, region))


def nearest_distances(radar: torch.Tensor, candidate_index: np.ndarray,
                      *, workers: int = 4) -> np.ndarray:
    """Distances to the required distinct radar voxel ranks for fault cells."""
    result = np.full((len(candidate_index), len(COUNTS)), np.inf, dtype=np.float64)
    if not len(candidate_index):
        return result
    centers = unique_radar_voxel_centers(radar)
    if not len(centers):
        return result
    tree = cKDTree(centers)
    for start in range(0, len(candidate_index), 32768):
        stop = min(start + 32768, len(candidate_index))
        result[start:stop], _ = tree.query(
            CENTERS[candidate_index[start:stop]], k=COUNTS,
            distance_upper_bound=MAX_RADIUS + 1e-9, workers=workers)
    return result


def rule_mask(distances: np.ndarray, count: int, radius: float) -> np.ndarray:
    if (count, radius) not in RULES:
        raise ValueError(f"Unknown radar rule: {count}@{radius}m")
    return distances[:, COUNT_COLUMN[count]] <= radius + 1e-9


def positions_inside(sorted_candidates: np.ndarray,
                     selected_indices: np.ndarray) -> np.ndarray:
    """Map sorted voxel indices to the current fault footprint."""
    if not len(sorted_candidates) or not len(selected_indices):
        return np.empty(0, dtype=np.int64)
    positions = np.searchsorted(sorted_candidates, selected_indices)
    matches = ((positions < len(sorted_candidates)) &
               (sorted_candidates[np.minimum(positions, len(sorted_candidates) - 1)]
                == selected_indices))
    return positions[matches]


def encoder_retained_counts(radar: torch.Tensor) -> tuple[int, dict[str, int]]:
    """Apply each rule before cropping, matching the current encoder-input order."""
    if radar.ndim != 2 or radar.shape[1] != 7:
        raise ValueError("Expected the aligned seven-column radar frame")
    minimum = radar.new_tensor(GRID.minimum_xyz)
    maximum = radar.new_tensor(GRID.maximum_xyz)
    in_roi = ((radar[:, :3] >= minimum) & (radar[:, :3] < maximum)).all(1)
    valid = torch.ones((1, len(radar)), dtype=torch.bool)
    retained = {}
    for (count, radius), name in zip(RULES, RULE_NAMES):
        keep = filter_radar_valid(radar[None], valid,
                                  radius_m=radius,
                                  min_radar_voxels=count)[0]
        retained[name] = int((keep & in_roi).sum())
    return int(in_roi.sum()), retained


def _blank() -> dict[str, int]:
    return {key: 0 for key in (
        "frames", "active_cells", "observed_in_active", "addition_candidates",
        "missing_clean_cells", "eligible_missing_cells", "radar_returns_in_roi",
        "retained_radar_returns")}


def _summarize(counts: dict[str, int]) -> dict:
    frames = max(counts["frames"], 1)
    candidates = counts["addition_candidates"]
    missing = counts["missing_clean_cells"]
    eligible = counts["eligible_missing_cells"]
    radar = counts["radar_returns_in_roi"]
    return {**counts,
            "active_cells_per_frame": counts["active_cells"] / frames,
            "addition_candidates_per_frame": candidates / frames,
            "eligible_missing_per_frame": eligible / frames,
            "missing_recall_ceiling": eligible / missing if missing else 1.0,
            "positive_fraction_if_all_candidates_kept": (
                eligible / candidates if candidates else 0.0),
            "radar_input_retention": (
                counts["retained_radar_returns"] / radar if radar else 1.0)}


def write_viewer(path: Path, *, frame_id: str, fault: str,
                 candidate_index: np.ndarray, distances: np.ndarray,
                 observed_index: np.ndarray, missing_index: np.ndarray,
                 faulty: torch.Tensor, missing: torch.Tensor,
                 radar: torch.Tensor) -> None:
    """Export every qualifying fault-area voxel, with eight independent toggles."""
    masks = [rule_mask(distances, count, radius) for count, radius in RULES]
    union = np.logical_or.reduce(masks)
    indices = candidate_index[union]
    membership = np.zeros(len(indices), dtype=np.uint32)
    rules = []
    observed_positions = positions_inside(candidate_index, observed_index)
    missing_positions = positions_inside(candidate_index, missing_index)
    for bit, ((count, radius), mask) in enumerate(zip(RULES, masks)):
        membership |= mask[union].astype(np.uint32) << bit
        active = int(mask.sum())
        observed = int(mask[observed_positions].sum())
        eligible = int(mask[missing_positions].sum())
        rules.append({"label": f"≥{count} radar voxels within {radius:.1f} m",
                      "raw_cells": active, "candidates": active - observed,
                      "missing_recall": round(100 * eligible / max(len(missing_index), 1), 2)})
    observed_bit = 1 << len(RULES)
    membership |= (np.isin(indices, observed_index, assume_unique=True)
                   .astype(np.uint32) << len(RULES))
    packed = np.empty(len(indices), dtype=[("index", "<u4"), ("membership", "<u4")])
    packed["index"], packed["membership"] = indices, membership
    payload = {
        "frame_id": frame_id, "fault": fault, "rules": rules,
        "description": ("Every blue square is a complete Stage II voxel inside the "
                        "synthetic missing-sector footprint that satisfies a checked "
                        "radar rule. No voxel is display-sampled and no model was run."),
        "exclude_observed_default": True,
        "candidate_count": len(indices), "observed_bit": observed_bit,
        "packed_candidates": base64.b64encode(packed.tobytes()).decode("ascii"),
        "grid": {"minimum": GRID.minimum_xyz, "size": GRID.voxel_xyz,
                 "shape": GRID.shape_zyx},
        "faulty": np.round(_xyz(faulty), 2).tolist(),
        "missing": np.round(_xyz(missing), 2).tolist(),
        "radar": np.round(unique_radar_voxel_centers(radar), 2).tolist(),
    }
    path.write_text(_viewer_html(payload), encoding="utf-8")


def _index_page(viewers: list[dict]) -> str:
    links = "".join(
        f'<li><a href="{html.escape(row["file"], quote=True)}">'
        f'{html.escape(row["frame_id"])} · {html.escape(row["fault"])}</a></li>'
        for row in viewers)
    return ("<!doctype html><html lang='en'><meta charset='utf-8'>"
            "<title>Stage II radar density rules</title><style>body{background:#101820;"
            "color:#eaf3f8;font:16px system-ui;padding:24px}a{color:#9dcafb}"
            f"li{{margin:10px}}</style><h1>{len(RULES)} fault-area radar rules</h1>"
            "<p>Select a frame to toggle complete eligible voxels.</p><ul>" +
            links + "</ul></html>")


def evaluate(dataset, indices: list[int], faulty_root: Path,
             regions: FaultRegionCache, frame_faults: dict[str, str],
             support: RadarSupportCache, *, viewer_root: Path | None,
             per_fault: int, seed: int, query_workers: int) -> tuple[dict, list[dict]]:
    groups = {group: {name: _blank() for name in RULE_NAMES}
              for group in ("all", *PARTIAL_ONLY_TYPES)}
    viewer_ids = set()
    if viewer_root is not None:
        rng = random.Random(seed)
        for fault in PARTIAL_ONLY_TYPES:
            matches = [dataset.frames[i].frame_id for i in indices
                       if frame_faults[dataset.frames[i].frame_id] == fault]
            viewer_ids.update(rng.sample(matches, min(per_fault, len(matches))))
        viewer_root.mkdir(parents=True, exist_ok=True)
    viewers = []
    for index in tqdm(indices, desc="Stage II radar-rule geometry", unit="frame"):
        row = dataset[index]
        frame_id = row["frame_id"]
        fault = frame_faults[frame_id]
        radar = row["radar"]
        faulty = load_faulty(faulty_root, "val", frame_id)
        missing = missing_target(row["clean_lidar"][:, :3], faulty)
        observed = quantize(faulty, 1)
        candidate_index = fault_cell_indices(regions.get(frame_id))
        distances = nearest_distances(radar, candidate_index,
                                      workers=query_workers)
        observed_index = flat_indices(observed)
        missing_index = flat_indices(missing)
        observed_positions = positions_inside(candidate_index, observed_index)
        missing_positions = positions_inside(candidate_index, missing_index)
        cached_baseline = support.load(frame_id).ravel()[candidate_index]
        if not np.array_equal(rule_mask(distances, 12, 1.6), cached_baseline):
            raise RuntimeError(f"Rule 12@1.6m differs from the training gate: {frame_id}")
        roi_returns, retained = encoder_retained_counts(radar)
        for (count, radius), name in zip(RULES, RULE_NAMES):
            mask = rule_mask(distances, count, radius)
            active = int(mask.sum())
            observed_active = int(mask[observed_positions].sum())
            eligible = int(mask[missing_positions].sum())
            for group in ("all", fault):
                record = groups[group][name]
                record["frames"] += 1
                record["active_cells"] += active
                record["observed_in_active"] += observed_active
                record["addition_candidates"] += active - observed_active
                record["missing_clean_cells"] += len(missing)
                record["eligible_missing_cells"] += eligible
                record["radar_returns_in_roi"] += roi_returns
                record["retained_radar_returns"] += retained[name]
        if frame_id in viewer_ids:
            filename = f"{frame_id}_{fault}.html"
            write_viewer(viewer_root / filename, frame_id=frame_id, fault=fault,
                         candidate_index=candidate_index, distances=distances,
                         observed_index=observed_index,
                         missing_index=missing_index, faulty=observed,
                         missing=missing, radar=radar)
            viewers.append({"frame_id": frame_id, "fault": fault,
                            "file": filename})
    if viewer_root is not None:
        (viewer_root / "index.html").write_text(_index_page(viewers), encoding="utf-8")
    return ({group: {name: _summarize(values)
                    for name, values in by_rule.items()}
             for group, by_rule in groups.items()}, viewers)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vod-root", type=Path, required=True)
    parser.add_argument("--data-cache-root", type=Path, required=True)
    parser.add_argument("--faulty-root", type=Path, required=True)
    parser.add_argument("--fault-region-root", type=Path, required=True)
    parser.add_argument("--support-cache-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--per-fault", type=int, default=1)
    parser.add_argument("--query-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=3103)
    parser.add_argument("--limit", type=int, help="Smoke only; default uses all validation frames")
    parser.add_argument("--no-viewer", action="store_true")
    args = parser.parse_args()
    if (args.per_fault < 1 or args.query_workers < 1 or
            args.limit is not None and args.limit < 1):
        parser.error("Frame and worker counts must be positive")
    dataset = paired_dataset(args.vod_root, "val", RADAR_VARIANT,
                             include_clean=True, data_cache_root=args.data_cache_root)
    ids = [frame.frame_id for frame in dataset.frames]
    faulty_manifest = args.faulty_root / "val" / "manifest.json"
    fault_info = json.loads(faulty_manifest.read_text(encoding="utf-8"))
    if (fault_info.get("version") != PARTIAL_ONLY_VERSION or
            fault_info.get("radar_variant") != RADAR_VARIANT or
            fault_info.get("frame_ids") != ids or
            set(fault_info.get("frame_faults", {}).values()) != set(PARTIAL_ONLY_TYPES)):
        parser.error("Expected the current aligned partial-loss validation cache")
    regions = FaultRegionCache(
        args.fault_region_root / "val",
        cache_identity("val", ids, faulty_manifest,
                       args.data_cache_root / "val" / "manifest.json"))
    support = RadarSupportCache(
        args.support_cache_root / "val",
        support_identity("val", ids, RADAR_VARIANT,
                         data_cache_root=args.data_cache_root,
                         radius_m=1.6, min_radar_voxels=12))
    support.check_complete()
    indices = list(range(min(len(dataset), args.limit or len(dataset))))
    viewer_root = None if args.no_viewer else args.output_root / "viewer"
    results, viewers = evaluate(
        dataset, indices, args.faulty_root, regions, fault_info["frame_faults"],
        support, viewer_root=viewer_root, per_fault=args.per_fault,
        seed=args.seed, query_workers=args.query_workers)
    report = {
        "frame_count": len(indices),
        "frame_ids": [dataset.frames[i].frame_id for i in indices],
        "rules": [{"name": name, "min_distinct_radar_voxels": count,
                   "radius_m": radius} for name, (count, radius)
                  in zip(RULE_NAMES, RULES)],
        "scope": "partial-loss inward injector footprint, then exclude observed faulty LiDAR voxels",
        "radar_input": "filter original aligned 20-sweep radar, then crop to Stage II ROI",
        "metric_note": "Geometry ceilings only; no model IoU or reconstruction predictions",
        "source_manifest_sha256": {
            key: hashlib.sha256(path.read_bytes()).hexdigest()
            for key, path in {
                "fixed": args.data_cache_root / "val" / "manifest.json",
                "faulty": faulty_manifest,
                "regions": args.fault_region_root / "val" / "manifest.json",
                "support": args.support_cache_root / "val" / "manifest.json",
            }.items()},
        "results": results, "viewer_frames": viewers,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "geometry_rules.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    fields = ("fault", "rule", "frames", "active_cells_per_frame",
              "addition_candidates_per_frame", "eligible_missing_per_frame",
              "missing_recall_ceiling", "positive_fraction_if_all_candidates_kept",
              "radar_input_retention")
    with (args.output_root / "geometry_rules.csv").open("w", newline="",
                                                     encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for group, by_rule in results.items():
            for name, values in by_rule.items():
                writer.writerow({"fault": group, "rule": name,
                                 **{key: values[key] for key in fields[2:]}})
    for group, by_rule in results.items():
        print(f"\n{group}: {by_rule[RULE_NAMES[0]]['frames']} frames")
        print("Rule       Active/frame  Candidates/frame  Missing recall ceiling  "
              "Positive if all kept  Radar returns retained")
        for name in RULE_NAMES:
            values = by_rule[name]
            print(f"{name:10s} {values['active_cells_per_frame']:12,.0f} "
                  f"{values['addition_candidates_per_frame']:17,.0f} "
                  f"{values['missing_recall_ceiling']:21.2%} "
                  f"{values['positive_fraction_if_all_candidates_kept']:20.2%} "
                  f"{values['radar_input_retention']:22.2%}")
    print(f"Report: {args.output_root / 'geometry_rules.json'}")
    print(f"CSV: {args.output_root / 'geometry_rules.csv'}")
    if viewer_root is not None:
        print(f"Viewer: {viewer_root / 'index.html'}")


if __name__ == "__main__":
    main()
