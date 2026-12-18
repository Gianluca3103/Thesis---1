"""Merge independent LiDAR-ground and radar Stage II diffusion additions."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

from models.lidar_minkowski_ae import build_lidar_autoencoder
from models.radar_lidar_stage1.sparse import encode_keys
from models.radar_lidar_stage2.benchmark_backbones import (
    FINE_GRID_SPCONV, SHARED_GRID_SPCONV, build_backbone, diffusion_to_lidar,
)
from models.radar_lidar_stage2.benchmark_conditioning import FrozenConditioning
from models.radar_lidar_stage2.clean_selected_metrics import empty_accumulator, summarize, voxel_centers
from models.radar_lidar_stage2.eligible_occupancy_metrics import occupancy_counts
from models.radar_lidar_stage2.fine_grid_latent import FINE_WIDTHS
from models.radar_lidar_stage2.ground_range_diffusion import alpha_schedule, build_ground_model
from models.radar_lidar_stage2.ground_range_geometry import (
    RangeView, fault_sector, ground_condition, in_roi, one_per_voxel, voxel_keys)
from models.radar_lidar_stage2.mild_fault_data import PARTIAL_ONLY_TYPES
from models.radar_lidar_stage2.minkowski_completion import decode_codes, gather_logits
from models.radar_lidar_stage2.parallel_threshold_sweep import BranchSweep
from models.radar_lidar_stage2.point_offsets import offset_point_xyz
from models.radar_lidar_stage2.sparse_geometry import GRID
from models.radar_lidar_stage2.sparse_residual import cosine_alpha_bars
from models.radar_lidar_stage2.stage2_io import sha256
from scripts.train_ground_lidar_completion import (
    VERSION as GROUND_VERSION, _occupancy, _rows, _stack, sample_added_ground, sample_ground_candidates)
from scripts.train_stage2_minkowski_completion import REVISION, _dataset, _prepare, _sample


VARIANTS = ("faulty", "ground_only", "radar_only", "combined")


class ParallelFrames(Dataset):
    def __init__(self, base: Dataset, view: RangeView, seed: int):
        self.base, self.view, self.seed = base, view, seed
        self.directions = view.directions()

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        radar_input = self.base[index]
        clean = radar_input.pop("full_clean_xyz")
        frame_id = radar_input["frame_id"]
        faulty = radar_input["faulty_xyz"].numpy()
        region = self.base.fault_regions.get(frame_id)
        ground_input = ground_condition(
            faulty, region, self.view, self.directions, seed=self.seed + int(frame_id))
        ground_input.update(frame_id=frame_id, faulty=faulty, region=region)
        return radar_input, ground_input, clean


@torch.no_grad()
def radar_added_xyz(rows, decoder, model, conditioner, schedule, device, *,
                    scale, steps, seed, threshold, prediction_type="epsilon",
                    x0_clip=2.0) -> list[np.ndarray]:
    """Run the saved radar branch with its original gate and decoder."""
    return [xyz for xyz, _ in radar_scored_xyz(
        rows, decoder, model, conditioner, schedule, device,
        scale=scale, steps=steps, seed=seed, threshold=threshold,
        prediction_type=prediction_type, x0_clip=x0_clip)]


@torch.no_grad()
def radar_scored_xyz(rows, decoder, model, conditioner, schedule, device, *,
                     scale, steps, seed, threshold, prediction_type="epsilon", x0_clip=2.0):
    prepared = _prepare(rows, decoder, device, training_target=False, conditioner=conditioner)
    if prepared is None:
        return [(np.empty((0, 3), dtype=np.float32), np.empty(0, dtype=np.float32))
                for _ in rows]
    fine, parents, _, _, lidar, present, radar, _, observed = prepared
    correction = _sample(model, parents, lidar / scale, present, radar, schedule,
                         [row["frame_id"] for row in rows], steps=steps,
                         seed=seed, gradient_steps=0, prediction_type=prediction_type,
                         x0_clip=x0_clip)
    decoded = decode_codes(decoder, parents, diffusion_to_lidar(model, correction) * scale)
    logits = gather_logits(decoded.coordinates, decoded.logits, fine)
    if not bool(torch.isfinite(logits).all()):
        raise RuntimeError(f"Radar branch produced nonfinite scores for {rows[0]['frame_id']}")
    probability = logits.sigmoid()
    keep = ~observed & (probability >= threshold)
    cells = fine[keep]
    selected = cells.cpu().numpy()
    scores = probability[keep].cpu().numpy()
    if hasattr(model, "point_offset_head"):
        xyz = offset_point_xyz(cells, model.point_offset_head(correction[keep])).cpu().numpy()
    else:
        xyz = (np.asarray(GRID.minimum_xyz) +
               (selected[:, 1:] + 0.5) * np.asarray(GRID.voxel_xyz)).astype(np.float32)
    frames = []
    for index in range(len(rows)):
        mask = selected[:, 0] == index
        frames.append((xyz[mask], scores[mask]))
    return frames


def _voxel_ids(xyz: np.ndarray) -> np.ndarray:
    return np.ravel_multi_index(voxel_keys(xyz).T, GRID.shape_zyx[::-1])


def _unobserved_mask(points, occupied, region):
    allowed = in_roi(points) & np.isfinite(points).all(1)
    inside = points[allowed]
    allowed[allowed] = (fault_sector(inside, region, voxel_margin=True) &
                        ~np.isin(_voxel_ids(inside), occupied))
    return allowed


def _radar_height_mask(radar, plane, radar_min_height):
    if plane is None or radar_min_height is None:
        return np.ones(len(radar), dtype=bool)
    height = radar[:, 2] - radar[:, :2] @ plane[:2] - plane[2]
    return height > radar_min_height


def merge_additions(faulty: np.ndarray, ground: np.ndarray, radar: np.ndarray,
                    region: dict, plane: np.ndarray | None, radar_min_height: float | None):
    """Give LiDAR offsets priority when both branches choose the same voxel."""
    occupied = _voxel_ids(faulty[in_roi(faulty)])

    def unobserved(points):
        inside = points[_unobserved_mask(points, occupied, region)]
        return inside[one_per_voxel(inside, np.zeros(len(inside)))]

    ground, radar = unobserved(ground), unobserved(radar)
    keep = _radar_height_mask(radar, plane, radar_min_height)
    rejected = int((~keep).sum())
    radar = radar[keep]
    unique_radar = radar[~np.isin(_voxel_ids(radar), _voxel_ids(ground))]
    combined = np.concatenate((ground, unique_radar), axis=0)
    return ground, radar, combined, rejected


def _cells(xyz: np.ndarray) -> torch.Tensor:
    xyz = xyz[in_roi(xyz)]
    return _occupancy(xyz[one_per_voxel(xyz, np.zeros(len(xyz)))])


def _fault_targets(targets: torch.Tensor, observed: torch.Tensor, region: dict) -> torch.Tensor:
    inside = torch.from_numpy(fault_sector(voxel_centers(targets), region, voxel_margin=True))
    targets = targets[inside]
    shape = GRID.shape_zyx
    return targets[~torch.isin(encode_keys(targets, shape), encode_keys(observed, shape))]


def _accumulate(accumulator: dict, frame: dict) -> None:
    accumulator["frames"] += 1
    for key, value in frame.items():
        accumulator[key] += value


def _verify_manifest(identity: dict, args, split: str) -> None:
    if args.radar_encoder == "pointnet2":
        name, path = "radar_features", args.radar_feature_root
    else:
        name, path = "filtered_radar", args.radar_cache_root
    for label, root in (("fixed", args.data_cache_root),
                        ("support", args.support_cache_root),
                        ("faulty", args.faulty_root),
                        ("regions", args.fault_region_root), (name, path)):
        if root is None or identity["manifests"][split][label] != sha256(
                root / split / "manifest.json"):
            raise ValueError(f"{split} {label} cache differs from radar checkpoint")


def _loader(split, args, view, seed):
    source = _dataset(args, split, limit=args.limit)
    dataset = ParallelFrames(source, view, seed)
    selected = dataset
    if args.frame_ids:
        indices = {frame.frame_id: i for i, frame in enumerate(source.dataset.frames)}
        missing_ids = [frame for frame in args.frame_ids if frame not in indices]
        if missing_ids:
            raise ValueError(f"Frames absent from the {split} split: {', '.join(missing_ids)}")
        selected = Subset(dataset, [indices[frame] for frame in args.frame_ids])
    loader = DataLoader(selected, batch_size=args.batch_size, num_workers=args.workers,
                        shuffle=False, collate_fn=_rows)
    return dataset.directions, loader


def sweep_thresholds(args, view, ground_model, ground_settings, decoder, radar_model,
                     conditioner, radar_settings, device, reference):
    directions, loader = _loader("val", args, view, ground_settings["seed"])
    sweeps = {name: BranchSweep(settings["threshold"], reference[f"{name}_only"])
              for name, settings in (("ground", ground_settings), ("radar", radar_settings))}
    ground_options = dict(ground_settings, threshold=sweeps["ground"].thresholds[0])
    radar_options = dict(radar_settings, threshold=sweeps["radar"].thresholds[0])
    ground_schedule, radar_schedule = alpha_schedule(device), cosine_alpha_bars(device=device)
    for batch in tqdm(loader, desc="Generate validation scores once", unit="batch"):
        radar_rows, ground_rows, clean_targets = map(list, zip(*batch))
        ground_predictions = sample_ground_candidates(
            ground_model, ground_rows, view, directions,
            _stack(ground_rows, "condition", device),
            _stack(ground_rows, "candidate", device, channel=True), ground_schedule, **ground_options)
        radar_predictions = radar_scored_xyz(radar_rows, decoder, radar_model, conditioner,
                                             radar_schedule, device, **radar_options)
        for row, clean, (ground, g_scores), (radar, r_scores) in zip(
                ground_rows, clean_targets, ground_predictions, radar_predictions):
            faulty = row["faulty"]
            region = row["region"]
            missing = _fault_targets(_cells(clean.numpy()), _cells(faulty), region)
            occupied = _voxel_ids(faulty[in_roi(faulty)])
            keep = _unobserved_mask(radar, occupied, region)
            keep &= _radar_height_mask(radar, row["plane"], args.radar_min_height)
            sweeps["ground"].add(_occupancy(ground), g_scores, missing)
            sweeps["radar"].add(_occupancy(radar[keep]), r_scores[keep], missing)
    for name, sweep in sweeps.items():
        expected = reference[f"{name}_only"]
        if len(sweep.frames) != expected["frames"] or sweep.target_count != expected["eligible_target"]:
            raise RuntimeError(f"Validation references differ from the original fusion report for {name}")
    return {name: sweep.select(name) for name, sweep in sweeps.items()}


def evaluate(split, args, view, ground_model, ground_settings, decoder, radar_model,
             conditioner, radar_settings, device):
    directions, loader = _loader(split, args, view, ground_settings["seed"])
    groups = {name: {"scene": {variant: empty_accumulator() for variant in VARIANTS},
                     "additions": {variant: empty_accumulator() for variant in VARIANTS[1:]},
                     "radar_voxels_removed_near_ground": 0,
                     "duplicate_voxels": 0, "frames_without_ground_plane": 0}
              for name in ("all", *PARTIAL_ONLY_TYPES)}
    ground_schedule, radar_schedule = alpha_schedule(device), cosine_alpha_bars(device=device)
    examples = args.output_root / split / "samples"
    if args.export_limit:
        examples.mkdir(parents=True, exist_ok=True)
    exported = []
    for batch in tqdm(loader, desc=f"Parallel ground and radar {split}", unit="batch"):
        radar_rows, ground_rows, clean_targets = map(list, zip(*batch))
        ground_predictions = sample_added_ground(
            ground_model, ground_rows, view, directions,
            _stack(ground_rows, "condition", device),
            _stack(ground_rows, "candidate", device, channel=True),
            ground_schedule, **ground_settings)
        radar_predictions = radar_added_xyz(
            radar_rows, decoder, radar_model, conditioner, radar_schedule,
            device, **radar_settings)
        for radar_row, ground_row, clean, ground, radar in zip(
                radar_rows, ground_rows, clean_targets, ground_predictions, radar_predictions):
            faulty = ground_row["faulty"]
            plane, region = ground_row["plane"], ground_row["region"]
            ground, radar, combined, rejected = merge_additions(
                faulty, ground, radar, region, plane, args.radar_min_height)
            if not fault_sector(combined, region, voxel_margin=True).all():
                raise RuntimeError(f"Addition outside the fault region in {ground_row['frame_id']}")
            targets = _cells(clean.numpy())
            observed = _cells(faulty)
            missing = _fault_targets(targets, observed, region)
            fault = radar_row["fault_kind"]
            if fault not in PARTIAL_ONLY_TYPES:
                raise ValueError(f"Expected partial-loss fault, got {fault}")
            scene_counts = {"faulty": occupancy_counts(observed, targets)}
            addition_counts = {}
            for name, additions in zip(VARIANTS[1:], (ground, radar, combined)):
                new_cells = _occupancy(additions)
                scene_counts[name] = occupancy_counts(torch.cat((observed, new_cells)), targets)
                addition_counts[name] = occupancy_counts(new_cells, missing)
            for group_name in ("all", fault):
                group = groups[group_name]
                group["radar_voxels_removed_near_ground"] += rejected
                group["duplicate_voxels"] += len(ground) + len(radar) - len(combined)
                group["frames_without_ground_plane"] += int(plane is None)
                for name, counts in scene_counts.items():
                    _accumulate(group["scene"][name], counts)
                for name, counts in addition_counts.items():
                    _accumulate(group["additions"][name], counts)
            if len(exported) < args.export_limit:
                path = examples / f"{ground_row['frame_id']}.npz"
                np.savez_compressed(path, faulty_xyz=faulty, ground_added_xyz=ground,
                                    radar_added_xyz=radar, combined_added_xyz=combined,
                                    completed_xyz=np.concatenate((faulty, combined), axis=0),
                                    clean_xyz=clean.numpy())
                exported.append(str(path.relative_to(args.output_root)))
    for group in groups.values():
        for name in ("scene", "additions"):
            group[name] = {variant: summarize(counter)
                           for variant, counter in group[name].items()}
    return {"by_fault": groups, "samples": exported}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("vod-root", "data-cache-root", "support-cache-root", "faulty-root",
                 "fault-region-root", "radar-checkpoint", "lidar-checkpoint",
                 "stage2-checkpoint", "ground-checkpoint", "output-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("radar-feature-root", "radar-cache-root", "faulty-lidar-checkpoint",
                 "stage2-report"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--split", choices=("val", "test", "both"), default="both")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--frame-ids", nargs="+", help="Evaluate and export specific frames in one split")
    parser.add_argument("--threshold-sweep-reference", type=Path,
                        help="Select new validation thresholds at the precision in this fusion report")
    parser.add_argument("--export-limit", type=int, default=5)
    parser.add_argument("--ground-steps", type=int)
    parser.add_argument("--radar-steps", type=int)
    parser.add_argument("--ground-threshold", type=float)
    parser.add_argument("--radar-threshold", type=float)
    parser.add_argument("--radar-min-height", type=float, default=0.15,
                        help="Minimum radar voxel center height above the fitted terrain in metres")
    parser.add_argument("--unfiltered-radar-output", action="store_true",
                        help="Merge the original radar outputs without a ground height filter")
    args = parser.parse_args()
    if (args.batch_size < 1 or args.workers < 0 or args.export_limit < 0 or
            (args.limit is not None and args.limit < 1) or
            not math.isfinite(args.radar_min_height) or args.radar_min_height < 0):
        parser.error("Invalid batch, worker, export, or height settings")
    if args.frame_ids and (args.split == "both" or args.limit is not None or
                           len(set(args.frame_ids)) != len(args.frame_ids)):
        parser.error("--frame-ids requires a single split, unique frame IDs, and no --limit")
    if args.threshold_sweep_reference and (args.split != "val" or args.limit is not None or args.frame_ids):
        parser.error("The precision-preserving sweep uses the complete validation split")
    if args.unfiltered_radar_output:
        args.radar_min_height = None
    if not torch.cuda.is_available():
        parser.error("The frozen radar Stage II branch requires CUDA")
    device = torch.device("cuda")
    radar_hash = sha256(args.stage2_checkpoint)
    radar = torch.load(args.stage2_checkpoint, map_location="cpu", weights_only=True)
    identity = radar["identity"]
    if identity.get("revision") != REVISION or identity.get("grid") != asdict(GRID):
        parser.error("Expected a trained radar-seeded Stage II checkpoint on the shared grid")
    args.radar_encoder = identity["radar_encoder"]
    args.min_distinct_radar_voxels = identity.get("min_distinct_radar_voxels", 12)
    decoder_hash = sha256(args.lidar_checkpoint)
    encoder_hash = sha256(args.radar_checkpoint)
    if (identity["lidar_checkpoint_sha256"] != decoder_hash or
            identity["radar_checkpoint_sha256"] != encoder_hash):
        parser.error("Frozen radar encoder or LiDAR decoder differs from the Stage II checkpoint")

    ground = torch.load(args.ground_checkpoint, map_location="cpu", weights_only=True)
    ground_identity = ground["identity"]
    if ground_identity.get("version") != GROUND_VERSION:
        parser.error("Expected a trained LiDAR ground diffusion checkpoint")
    for split in ("train", "val"):
        expected = ground_identity[split]
        for key, path in (("fixed", args.data_cache_root / split / "manifest.json"),
                          ("fault", args.faulty_root / split / "manifest.json"),
                          ("regions", args.fault_region_root / split / "regions.json")):
            if expected[key] != sha256(path):
                parser.error(f"{split} {key} cache differs from ground checkpoint")
    splits = ("val", "test") if args.split == "both" else (args.split,)
    for split in splits:
        _verify_manifest(identity, args, split)

    if args.radar_threshold is None and args.stage2_report is None and "iou_selection" in radar:
        args.radar_threshold = radar["iou_selection"]["threshold"]
    if args.radar_threshold is None:
        report_path = args.stage2_report or args.stage2_checkpoint.with_name("selected_val_test.json")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report["checkpoint_sha256"] != radar_hash or report["checkpoint_epoch"] != radar["epoch"]:
            parser.error("The radar threshold report belongs to a different checkpoint")
        args.radar_threshold = report["threshold_sweep"]["threshold"]
    config = ground_identity["configuration"]
    radar_train = identity["training"]
    ground_settings = {
        "threshold": config["threshold"] if args.ground_threshold is None else args.ground_threshold,
        "steps": config["steps"] if args.ground_steps is None else args.ground_steps,
        "seed": config["seed"]}
    radar_settings = {
        "threshold": args.radar_threshold, "scale": radar_train["latent_scale"],
        "steps": radar_train["validation_steps"] if args.radar_steps is None else args.radar_steps,
        "seed": radar_train["seed"]}
    if radar_train.get("prediction_type", "epsilon") != "epsilon":
        radar_settings["prediction_type"] = radar_train["prediction_type"]
    if "x0_clip" in radar_train:
        radar_settings["x0_clip"] = radar_train["x0_clip"]
    if (not 0 <= ground_settings["threshold"] <= 1 or
            not 0 <= radar_settings["threshold"] <= 1.001 or
            not 2 <= ground_settings["steps"] <= 1000 or
            not 1 <= radar_settings["steps"] <= 1000 or
            (radar_settings["steps"] == 1 and radar_settings.get("prediction_type") != "x0")):
        parser.error("Invalid diffusion steps or occupancy threshold")
    view = RangeView(**ground_identity["view"])
    ground_model = build_ground_model(
        config.get("backbone", "dense"), config["width"],
        spconv_levels=config.get("spconv_levels", 4)).to(device)
    ground_model.load_state_dict(ground["model"])
    ground_model.eval().requires_grad_(False)
    radar_model = build_backbone(
        identity["architecture"], width=identity["backbone_width"],
        spconv_levels=identity.get("spconv_levels", 4),
        spconv_one_downsample=identity.get("spconv_one_downsample", False),
        radar_only=identity.get("radar_only_features", False),
        lidar_adapter=identity.get("lidar_feature_adapter", False),
        spconv_wide=identity.get("spconv_wide", False),
        spconv_initial_width=identity.get("spconv_initial_width"),
        diffusion_channels=identity.get("diffusion_channels"),
        point_offsets=identity["training"].get("point_offset_weight", 0) > 0).to(device)
    radar_model.load_state_dict(radar["model"])
    radar_model.eval().requires_grad_(False)
    fine_grid = identity["architecture"] == FINE_GRID_SPCONV
    expected_ae = {"width": FINE_WIDTHS[0], "levels": 0} if fine_grid else {"width": 32, "levels": 1}
    ae = torch.load(args.lidar_checkpoint, map_location="cpu", weights_only=True)
    if ae.get("grid") != asdict(GRID) or ae.get("model") != expected_ae:
        parser.error(f"{identity['architecture']} requires the Stage II LiDAR decoder with {expected_ae}")
    decoder = build_lidar_autoencoder(**expected_ae).to(device)
    decoder.load_state_dict(ae["model_state"])
    decoder.eval().requires_grad_(False)
    conditioner = None
    lidar_variant = identity["faulty_lidar_encoder"]
    shared_grid = fine_grid or identity["architecture"] == SHARED_GRID_SPCONV
    if lidar_variant != "minkowski":
        if (args.faulty_lidar_checkpoint is None or identity["faulty_lidar_checkpoint_sha256"]
                != sha256(args.faulty_lidar_checkpoint)):
            parser.error("Provide the original structural faulty-LiDAR checkpoint")
        conditioner = FrozenConditioning(
            radar_variant=args.radar_encoder, lidar_variant=lidar_variant,
            radar_checkpoint=args.radar_checkpoint, lidar_checkpoint=args.faulty_lidar_checkpoint,
            device=device, expected_decoder_sha256=decoder_hash, shared_grid=shared_grid,
            fine_grid=fine_grid,
            lidar_presence_only=identity.get("radar_only_features", False),
            expected_fault_manifests={split: sha256(args.faulty_root / split / "manifest.json")
                                      for split in ("train", "val")})

    args.output_root.mkdir(parents=True, exist_ok=True)
    result = {"ground_epoch": ground["epoch"], "radar_epoch": radar["epoch"],
              "ground_sha256": sha256(args.ground_checkpoint), "radar_sha256": radar_hash,
              "radar_encoder": {"variant": args.radar_encoder, "sha256": encoder_hash,
                                "width": identity["radar_width"] if shared_grid or args.radar_encoder != "voxel"
                                else conditioner.radar_model.encoder_width},
              "ground": ground_settings, "radar": radar_settings,
              "radar_gate": {"min_distinct_radar_voxels": args.min_distinct_radar_voxels,
                             "radius_m": 1.6},
              "addition_scope": "unobserved voxels wholly inside the partial-loss sector",
              "radar_min_height": args.radar_min_height, "limit": args.limit, "splits": {}}
    if args.frame_ids:
        result["frame_ids"] = args.frame_ids
    print(f"Ground epoch {ground['epoch']}, radar epoch {radar['epoch']}; "
          f"thresholds {ground_settings['threshold']:g} / {radar_settings['threshold']:g}")
    if args.threshold_sweep_reference:
        reference = json.loads(args.threshold_sweep_reference.read_text(encoding="utf-8"))
        for key in ("ground_sha256", "radar_sha256", "radar_encoder", "ground", "radar",
                    "radar_gate", "radar_min_height", "addition_scope"):
            if reference[key] != result[key]:
                parser.error(f"Sweep input differs from the original fusion report: {key}")
        baseline = reference["splits"]["val"]["by_fault"]["all"]["additions"]
        branches = sweep_thresholds(args, view, ground_model, ground_settings, decoder,
                                    radar_model, conditioner, radar_settings, device, baseline)
        result["split"] = "val"
        result["threshold_sweep"] = branches
        path = args.output_root / "precision_recall_sweep.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
        for name, branch in branches.items():
            for label, score in (("baseline", branch["baseline_replay"]), ("selected", branch["selected"])):
                if score is None:
                    print(f"{name}: no tested threshold met both original precision floors")
                    continue
                print(f"{name} {label} @ {score['threshold']:.8g}: "
                      f"exact P/R {score['precision']:.2%} / {score['recall']:.2%}; "
                      f"P/R@0.2m {score['precision_0p2m']:.2%} / {score['recall_0p2m']:.2%}; "
                      f"exact false positives {score['false_positive']:,}")
        print(f"Report: {path}", flush=True)
        return
    for split in splits:
        report = evaluate(split, args, view, ground_model, ground_settings, decoder,
                          radar_model, conditioner, radar_settings, device)
        result["splits"][split] = report
        path = args.output_root / "parallel_completion.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
        for group, metrics in report["by_fault"].items():
            baseline = metrics["scene"]["faulty"]
            if not baseline["frames"]:
                continue
            print(f"{split} {group} | {baseline['frames']} frames")
            for variant, score in metrics["scene"].items():
                exact_gain = 100 * (score["iou"] - baseline["iou"])
                near_gain = 100 * (score["iou_0p2m"] - baseline["iou_0p2m"])
                print(f"  {variant}: IoU {score['iou']:.2%} ({exact_gain:+.2f} pp), "
                      f"IoU@0.2m {score['iou_0p2m']:.2%} ({near_gain:+.2f} pp)")
                if variant in metrics["additions"]:
                    added = metrics["additions"][variant]
                    print(f"    fault-area missing IoU {added['iou']:.2%}, "
                          f"IoU@0.2m {added['iou_0p2m']:.2%}, "
                          f"additions {added['predicted']:,}")
        print(f"{split}: 0 added voxels outside the fault region", flush=True)
        print(f"Report: {path}", flush=True)


if __name__ == "__main__":
    main()
