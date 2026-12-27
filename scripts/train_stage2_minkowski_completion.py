"""Train radar-seeded latent diffusion with a frozen Minkowski LiDAR decoder.

The synthetic injector footprint defines the reconstruction area in this
diagnostic. It is not an inferred fault mask and is unavailable on real faults.
Clean LiDAR is used only for supervision, never to choose decoder coordinates.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import gc
import hashlib
from itertools import islice
import json
import math
import os
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader
from tqdm import tqdm

from scripts.validation_early_stop import advance, halve_lr_on_plateau, message, restore

from models.lidar_minkowski_ae import build_lidar_autoencoder, _keys
from models.radar_lidar_crossmodal_v1.pipeline_data import paired_dataset
from models.radar_lidar_crossmodal_v1.fixed_frame_cache import fixed_radar_variant, load_fixed_clean
from models.radar_lidar_crossmodal_v1.radar_pruner_cache import RadarSupportCache, identity as support_identity
from models.radar_lidar_stage2.clean_selected_metrics import (
    add_frame, add_occupancy_frame, completion_summary, empty_accumulator, full_frame_voxels,
    summarize)
from models.radar_lidar_stage2.fault_region import FaultRegionCache, cache_identity
from models.radar_lidar_stage2.minkowski_completion import (
    SparseLatentDenoiser, decode_codes, gather_codes, gather_logits,
    radar_anchor_features, radar_parent_sites, voxelize_bxyz)
from models.radar_lidar_stage2.benchmark_backbones import (
    ARCHITECTURES, FINE_GRID_SPCONV, SHARED_GRID_SPCONV, build_backbone, diffusion_to_lidar,
)
from models.radar_lidar_stage2.benchmark_conditioning import FrozenConditioning
from models.radar_lidar_stage2.fine_grid_latent import FINE_CHANNELS, FINE_WIDTHS
from models.radar_lidar_stage2.point_offsets import voxel_centers_and_scale
from models.radar_lidar_stage2.radar_ground_metrics import RadarGroundFrame, radar_ground_summary
from models.radar_lidar_stage2.radar_ground_targets import (
    RadarGroundCache, RadarGroundRows, RadarReconstruction, ground_only, ground_penalty,
)
from models.radar_lidar_stage2.sparse_batch import voxelize_means_batched
from models.radar_lidar_stage2.sparse_geometry import GRID
from models.radar_lidar_stage2.sparse_residual import cosine_alpha_bars
from models.radar_lidar_stage2.stage2_io import sha256
from scripts import aura_ij
from models.radar_lidar_stage2.validation_thresholds import ExactValidationThresholdSweep, TunedOccupancyValidation
from scripts.cache_pointnetpp_stage2_features import (
    RadarFeatureCache, feature_ids_cover_limit)
from scripts.pointnetpp_stage2_radar_data import Stage2RadarFrames
from scripts.stage2_geometric_augmentation import MIRROR_YAW_AUGMENTATION, Stage2MirrorYaw
from scripts.train_stage2_clean_denoiser import _CleanRows, _rows


REVISION = "stage2_minkowski_decoder_pointnetpp768_partial_only_v1"


class _CleanOnlyFixedFrames:
    """Use the validated fixed cache without loading its unused raw radar file."""

    def __init__(self, base):
        self.base = base
        self.frames = base.frames

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        frame_id = self.frames[index].frame_id
        points = load_fixed_clean(self.base.clean_source(frame_id), frame_id)
        return {"frame_id": frame_id, "clean_lidar": points}


def _atomic_save(path: Path, payload: dict) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


TUNED_CHECKPOINTS = {
    "full_scene": "best_full_scene_iou.ckpt",
    "in_gate": "best_in_gate_iou.ckpt",
}


def _transfer_identity(identity: dict) -> dict:
    model = {key: value for key, value in identity.items()
             if key not in ("manifests", "ground_target_manifests", "pretrained_faulty_lidar", "training")}
    model["training"] = {key: value for key, value in identity["training"].items()
                         if key not in ("batch_size", "lr", "forward_timestep", "geometric_augmentation")}
    return model


def _initialize_weights(path: Path, model, identity: dict, expected_epoch: int | None) -> dict:
    source = torch.load(path, map_location="cpu", weights_only=True)
    epoch = int(source["epoch"])
    if expected_epoch is not None and epoch != expected_epoch:
        raise ValueError(f"Expected source epoch {expected_epoch}, found epoch {epoch} in {path}")
    current = _transfer_identity(identity)
    prior = _transfer_identity(source["identity"])
    mismatches = sorted(key for key in current.keys() | prior.keys() if current.get(key) != prior.get(key))
    if mismatches:
        raise ValueError(f"Fine-tuning needs the same model, frozen encoders and diffusion settings: "
                         f"{', '.join(mismatches)}")
    model.load_state_dict(source["model"], strict=True)
    initialization = {"checkpoint": str(path.resolve()), "sha256": sha256(path), "epoch": epoch}
    if "iou_selection" in source:
        initialization["selection"] = source["iou_selection"]
    print(f"Initialized model weights from epoch {epoch} at {path} | new optimizer", flush=True)
    return initialization


def _restore_tuned_checkpoints(output: Path, identity: dict, objectives=TUNED_CHECKPOINTS) -> dict:
    best = {}
    for objective in objectives:
        name = TUNED_CHECKPOINTS[objective]
        path = output / name
        if not path.is_file():
            continue
        saved = torch.load(path, map_location="meta", weights_only=True)
        selection = saved["iou_selection"]
        if saved["identity"] != identity or selection["objective"] != objective:
            raise ValueError(f"Tuned checkpoint belongs to a different experiment: {path}")
        best[objective] = selection
    return best


def _consider_tuned_checkpoints(output: Path, best: dict, payload: dict, tuned: dict) -> None:
    for objective, report in tuned.items():
        name = TUNED_CHECKPOINTS[objective]
        if objective == "full_scene":
            score = report["full_scene"]["completed"]["iou"]
            gain = report["full_scene"]["improvement"]["iou"]
        else:
            score = report["missing_cell_additions"]["iou"]
            gain = score  # The observed-only baseline adds zero missing gate voxels.
        if objective in best and gain <= best[objective]["gain"]:
            continue
        selection = {"objective": objective, "epoch": payload["epoch"], "threshold": report["threshold"],
                     "iou": score, "gain": gain}
        _atomic_save(output / name, dict(payload, iou_selection=selection))
        best[objective] = selection
        print(f"  New best {objective.replace('_', ' ')} checkpoint, epoch {payload['epoch']} "
              f"at {selection['threshold']:.9g} | IoU={score:.2%} "
              f"gain={100 * gain:+.2f} pp", flush=True)


def _seed_tuned_checkpoints(output, best, saved, identity, score_model, *, include_legacy=True):
    candidates = {int(saved["epoch"]): saved}
    legacy_best = output / "best_iou.ckpt"
    if include_legacy and legacy_best.is_file():
        prior = torch.load(legacy_best, map_location="cpu", weights_only=True)
        if prior["identity"] != identity:
            raise ValueError(f"Existing checkpoint belongs to a different experiment: {legacy_best}")
        candidates.setdefault(int(prior["epoch"]), prior)
    for epoch, checkpoint in sorted(candidates.items()):
        print(f"Scoring existing radar checkpoint from epoch {epoch} before resuming.", flush=True)
        _consider_tuned_checkpoints(output, best, checkpoint, score_model(checkpoint)["tuned"])


def _dataset(args, split: str, *, limit: int | None, targets_only: bool = False):
    min_radar_voxels = getattr(args, "min_distinct_radar_voxels", 12)
    radar_variant = fixed_radar_variant(args.data_cache_root, split)
    base = paired_dataset(args.vod_root, split, radar_variant,
                          include_clean=True, data_cache_root=args.data_cache_root)
    ids = [frame.frame_id for frame in base.frames]
    base = _CleanOnlyFixedFrames(base)
    support = RadarSupportCache(
        args.support_cache_root / split,
        support_identity(split, ids, radar_variant,
                         data_cache_root=args.data_cache_root,
                         radius_m=1.6, min_radar_voxels=min_radar_voxels))
    support.check_complete()
    regions = FaultRegionCache(
        args.fault_region_root / split,
        cache_identity(split, ids,
                       args.faulty_root / split / "manifest.json",
                       args.data_cache_root / split / "manifest.json"))
    if regions.regions is None:
        raise FileNotFoundError(f"Missing {split} injector footprints")
    features = None
    filtered_radar = None
    if not targets_only and args.radar_encoder == "pointnet2":
        features = RadarFeatureCache(args.radar_feature_root, split,
                                     sha256(args.radar_checkpoint))
        if (features.feature_channels != 768 or not feature_ids_cover_limit(
                features.manifest["frame_ids"], ids, limit)):
            raise ValueError(f"{split} radar features are not width-768 aligned frames")
    elif not targets_only:
        filtered_radar = Stage2RadarFrames(args.radar_cache_root, split,
                                          min_radar_voxels=min_radar_voxels,
                                          radar_variant=radar_variant)
        if filtered_radar.ids != ids:
            raise ValueError(f"{split} filtered radar does not match fixed frames")
    config = getattr(args, "ground_reconstruction", None)
    geometry = None
    if split == "train" and not targets_only and getattr(args, "mirror_yaw_augmentation", False):
        geometry = Stage2MirrorYaw(seed=args.seed, min_radar_voxels=min_radar_voxels)
    rows = _CleanRows(base, support, None if config else limit, args.faulty_root, split,
                      include_full_clean=True, fault_regions=regions,
                      radar_features=features, filtered_radar=filtered_radar,
                      stage2_compact=True, geometric_augmentation=geometry)
    return RadarGroundRows(rows, RadarGroundCache(args, split, config), limit) if config else rows


def _batch_xyz(rows: list[dict], name: str, device: torch.device):
    points = [torch.as_tensor(row[name], dtype=torch.float32, device=device)
              for row in rows]
    xyz = torch.cat(points)
    batch = torch.cat([torch.full((len(point),), i, dtype=torch.long,
                                  device=device) for i, point in enumerate(points)])
    return xyz, batch


def _clouds(rows: list[dict], name: str, device: torch.device):
    return voxelize_bxyz(*_batch_xyz(rows, name, device))


def _clean_centroid_offsets(rows, cells, device):
    xyz, batch = _batch_xyz(rows, _target_name(rows), device)
    occupied, centroids = voxelize_means_batched(xyz, batch)
    target, present = gather_codes(occupied[:, [0, 3, 2, 1]], centroids, cells)
    if not bool(present.all()):
        raise RuntimeError("Missing clean LiDAR centroid for an occupied radar voxel")
    centers, scale = voxel_centers_and_scale(cells)
    return (target - centers) / scale, scale


def _target_name(rows):
    return "radar_target_xyz" if "radar_target_xyz" in rows[0] else "full_clean_xyz"


def _clean_target_codes(rows, autoencoder, clean, parents):
    if not all("radar_target_latent" in row for row in rows):
        latent = autoencoder.encode(clean)
        return gather_codes(latent.C, latent.F, parents)
    cells, codes = [], []
    for batch, row in enumerate(rows):
        xyz, features = row["radar_target_latent"]
        xyz = xyz.to(parents.device)
        cells.append(torch.cat((torch.full_like(xyz[:, :1], batch), xyz), dim=1))
        codes.append(features.to(parents.device))
    return gather_codes(torch.cat(cells), torch.cat(codes), parents)


def _occupied_at_gate(rows, fine, device, name):
    return torch.isin(_keys(fine), _keys(_clouds(rows, name, device)))


def _prepare(rows: list[dict], autoencoder, device: torch.device,
             *, training_target: bool, conditioner=None):
    if hasattr(conditioner, "prepare_fine_batch"):
        return conditioner.prepare_fine_batch(rows, autoencoder, device, training_target)
    fine, parents = radar_parent_sites(
        [torch.as_tensor(row["fine_zyx"]) for row in rows], device,
        stride=getattr(autoencoder, "latent_stride", 2))
    if not len(fine):
        return None
    faulty = _clouds(rows, "faulty_xyz", device)
    if not len(faulty):
        raise RuntimeError("This trial requires nonempty faulty LiDAR")
    with torch.no_grad():
        if conditioner is None:
            faulty_latent = autoencoder.encode(faulty)
            condition, faulty_present = gather_codes(
                faulty_latent.C, faulty_latent.F, parents)
        else:
            radar, condition, faulty_present = conditioner(
                rows, parents, [row["faulty_xyz"] for row in rows])
        if training_target:
            clean = _clouds(rows, _target_name(rows), device)
            if not len(clean) and "radar_target_xyz" not in rows[0]:
                raise RuntimeError("Training requires nonempty clean LiDAR")
            target, clean_present = _clean_target_codes(rows, autoencoder, clean, parents)
            clean_at_gate = torch.isin(_keys(fine), _keys(clean))
        else:
            target = clean_present = clean_at_gate = None
    if conditioner is None:
        anchors = [(row["learned_radar_xyz"].to(device, non_blocking=True),
                    row["learned_radar_features"].to(
                        device=device, dtype=torch.float32, non_blocking=True))
                   for row in rows]
        radar = radar_anchor_features(parents, anchors)
    observed_at_gate = torch.isin(_keys(fine), _keys(faulty))
    return (fine, parents, target, clean_present, condition, faulty_present,
            radar, clean_at_gate, observed_at_gate)


def _h_start_steps(frame_ids, seed, minimum=700):
    """Reproducible per-view mixture, independent of batch order and the Gaussian draw."""
    if not 3 <= minimum < 999:
        raise ValueError("Four-step training needs a minimum start in [3,998]")
    steps = []
    for frame_id in frame_ids:
        digest = hashlib.blake2b(f"start:{seed}:{frame_id}".encode(), digest_size=8).digest()
        draw = int.from_bytes(digest, "little")
        # One bit chooses pure noise. The remaining bits choose the cosine timestep.
        steps.append(999 if draw & 1 else minimum + (draw >> 1) % (999 - minimum))
    return steps


def _frame_noise(model, parents, faulty, frame_ids, seed, site_counts):
    channels = getattr(model, "diffusion_channels", faulty.shape[1])
    noise = faulty.new_empty((len(faulty), channels))
    start = 0
    if site_counts is not None and (len(site_counts) != len(frame_ids) or sum(site_counts) != len(parents)):
        raise ValueError("Frame sizes differ from the fine-grid sites")
    for batch, frame_id in enumerate(frame_ids):
        digest = hashlib.blake2b(f"{seed}:{frame_id}".encode(), digest_size=8).digest()
        generator = torch.Generator(device=faulty.device).manual_seed(
            int.from_bytes(digest, "little") % 2**63)
        if site_counts is None:
            selected = parents[:, 0] == batch
            count = int(selected.sum())
        else:
            # Fine-grid sites are concatenated in frame order.
            count = site_counts[batch]
            selected = slice(start, start + count)
            start += count
        noise[selected] = torch.randn((count, channels), generator=generator, device=faulty.device)
    return noise


def _scene_maps(model, conditioner, rows, device):
    if not hasattr(model, "scene_residuals"):
        return None
    return conditioner.scene_maps(rows, device)


def _sample(model, parents, faulty, present, radar, alpha_bars,
            frame_ids, *, steps: int, seed: int, gradient_steps: int,
            activation_checkpoint: bool = False, prediction_type: str = "epsilon",
            x0_clip: float = 2.0, site_counts=None, zero_latent=False,
            training_latent=None, training_min_timestep=700, scene_maps=None, intermediate_x0=None):
    """DDIM, direct occupancy, or repeated zero-start refinement with shared weights."""
    refine = getattr(model, "deterministic_refinement", False)
    if intermediate_x0 is not None and (steps != 4 or prediction_type != "x0" or refine or zero_latent):
        raise ValueError("Per-step x0 supervision requires four DDIM x0 predictions")
    if refine and (steps != 4 or prediction_type != "x0" or zero_latent or training_latent is not None):
        raise ValueError("Deterministic refinement requires four x0 passes without a clean input")
    if hasattr(model, "scene_residuals") != (scene_maps is not None):
        raise ValueError("Full-scene model and context must be used together")
    if scene_maps is not None and hasattr(model.scene_residuals, "prepare_radar"):
        radar, scene_maps = model.scene_residuals.prepare_radar(radar, scene_maps, len(frame_ids))
    if training_latent is not None and (steps != 4 or gradient_steps != 4 or
                                        prediction_type != "x0" or zero_latent):
        raise ValueError("H requires four differentiable x0 predictions")
    if prediction_type not in ("epsilon", "x0"):
        raise ValueError(f"Unknown Stage II prediction type: {prediction_type}")
    if steps < 1 or (steps == 1 and prediction_type != "x0"):
        raise ValueError("A single denoising step requires direct x0 prediction")
    if zero_latent and steps != 1:
        raise ValueError("Zero latent requires a single pass")
    # The one-step WBCE path only uses the endpoint time embedding. It needs no alpha table.
    if refine:
        # Same pass identifiers as Context C at inference. They only feed the
        # embedding. No alpha table, clean input, random noise or DDIM update.
        schedule = parents.new_tensor([999, 666, 333, 0], dtype=torch.long)[:, None].expand(-1, len(frame_ids))
        view = parents[:, 0].long()
    elif training_latent is None:
        schedule = ((parents.new_full((), 999, dtype=torch.long),) if steps == 1 else
                    torch.linspace(999, 0, steps, device=parents.device).round().long())
        if steps > 1 and not bool((schedule[:-1] > schedule[1:]).all()):
            raise ValueError("Sampling steps must be distinct")
    xt = (faulty.new_zeros((len(parents), model.diffusion_channels)) if zero_latent or refine
          else _frame_noise(model, parents, faulty, frame_ids, seed, site_counts))
    if training_latent is not None:
        noise = xt
        # Columns are views. For a pure start these are 999, 666, 333, 0,
        # exactly the four inference times. Other columns start lower.
        starts = parents.new_tensor(_h_start_steps(frame_ids, seed, training_min_timestep),
                                    dtype=torch.long)
        schedule = torch.stack((starts, (2 * starts + 1) // 3, (starts + 1) // 3,
                                torch.zeros_like(starts)))
        view = parents[:, 0].long()
        with torch.no_grad():
            projected = model.latent_compressor(training_latent)
            a = alpha_bars[starts][view, None]
            mixed = a.sqrt() * projected + (1 - a).sqrt() * noise
            # The cosine endpoint still has a tiny clean component. Exclude it entirely.
            xt = torch.where((starts == 999)[view, None], noise, mixed)
            del projected, mixed, a
    four_pass_train = training_latent is not None or (refine and gradient_steps > 0)
    reuse = four_pass_train and getattr(model, "k_reuse", False)
    recompute = getattr(model, "k_recompute", steps) if four_pass_train else steps
    if reuse:
        times, static, compact = model.prepare_radar_rollout(
            parents, xt, faulty, radar, present, schedule)
    for index, step in enumerate(schedule):
        retain_grad = index >= steps - gradient_steps
        with torch.set_grad_enabled(retain_grad):
            if reuse:
                denoise = model.radar_step
                inputs = (parents, xt, view, times[index], static, compact)
            else:
                denoise = model
                inputs = (parents, xt, faulty, radar, present, step.expand(len(frame_ids)))
            if scene_maps is not None:
                inputs += (scene_maps,)
            # Retain all four gradients. Only the storage of intermediate activations varies.
            if retain_grad and activation_checkpoint and index < recompute:
                prediction = checkpoint(denoise, *inputs, use_reentrant=False)
            else:
                prediction = denoise(*inputs)
            if steps == 1:
                return prediction.clamp(-x0_clip, x0_clip)
            if refine:
                # The entire clamped prediction feeds the next pass, with gradients.
                xt = prediction.clamp(-x0_clip, x0_clip)
                if index + 1 == steps:
                    return xt
                continue
            alpha = alpha_bars[step]
            if training_latent is not None:
                alpha = alpha[view, None]
            if prediction_type == "x0":
                x0 = prediction.clamp(-x0_clip, x0_clip)
            else:
                x0 = ((xt - (1 - alpha).sqrt() * prediction) / alpha.sqrt()).clamp(-x0_clip, x0_clip)
            if index + 1 == steps:
                return x0
            if intermediate_x0 is not None:
                # The clamped clean estimate, before the next DDIM update. Keep its graph.
                intermediate_x0.append(x0)
            epsilon = ((xt - alpha.sqrt() * x0) / (1 - alpha).sqrt()
                       if prediction_type == "x0" else prediction)
            next_alpha = alpha_bars[schedule[index + 1]]
            if training_latent is not None:
                next_alpha = next_alpha[view, None]
            xt = next_alpha.sqrt() * x0 + (1 - next_alpha).sqrt() * epsilon
    raise AssertionError("Empty sampling schedule")


def _per_step_mse(model, intermediate_x0, final_latent, target, batch_counts=None,
                  activation_checkpoint=False):
    """Context E shares the 128->256 projection for all four latent targets."""
    if len(intermediate_x0) != 3:
        raise ValueError("Expected three intermediate estimates and one final prediction")

    def intermediate_loss(estimate):
        return F.mse_loss(diffusion_to_lidar(model, estimate), target)

    # Keep only the 128-channel estimates between forward and backward when checkpointing.
    losses = [checkpoint(intermediate_loss, estimate, use_reentrant=False)
              if activation_checkpoint else intermediate_loss(estimate) for estimate in intermediate_x0]
    losses.append(F.mse_loss(final_latent, target))
    values = torch.stack(losses)
    if batch_counts is not None:
        # A microbatch contributes its fraction of the full batch's latent sites.
        values = values * (len(target) / batch_counts[0])
    return values


def _occupancy_bce(logits, targets, occupied_weight, reduction):
    # Mean divides by the eligible site count, never by the sum of weights.
    # Microbatches use sum and the caller divides by the full batch site count.
    positive = logits.new_full((), occupied_weight) if occupied_weight != 1. else None
    return F.binary_cross_entropy_with_logits(
        logits, targets.float(), pos_weight=positive, reduction=reduction)


def _diffusion_regression(rows, model, alpha_bars, device, parents, target, faulty, radar,
                          faulty_present, *, deterministic_noise, seed, forward_min_timestep,
                          forward_timestep, latent_scale, activation_checkpoint, prediction_type,
                          reduction, batch_counts):
    generator = None
    if deterministic_noise:
        digest = hashlib.blake2b(
            f"{seed}:".encode() +
            ",".join(row["frame_id"] for row in rows).encode(),
            digest_size=8).digest()
        generator = torch.Generator(device=device).manual_seed(
            int.from_bytes(digest, "little") % 2**63)
    if not 0 <= forward_min_timestep < 1000 or (forward_min_timestep and forward_timestep is not None):
        raise ValueError("Choose a fixed forward timestep or a random lower bound in [0, 999]")
    if forward_timestep is None:
        batch_time = torch.randint(forward_min_timestep, 1000, (len(rows),), device=device,
                                   generator=generator)
    else:
        batch_time = torch.full((len(rows),), forward_timestep, dtype=torch.long, device=device)
    alpha = alpha_bars[batch_time[parents[:, 0].long()], None]
    clean_latent = target / latent_scale
    compressor = getattr(model, "latent_compressor", None)
    diffusion_target = compressor(clean_latent) if compressor is not None else clean_latent
    epsilon = torch.randn(diffusion_target.shape, device=device, dtype=target.dtype,
                          generator=generator)
    xt = alpha.sqrt() * diffusion_target + (1 - alpha).sqrt() * epsilon
    inputs = (parents, xt, faulty / latent_scale, radar,
              faulty_present, batch_time)
    predicted = (checkpoint(model, *inputs, use_reentrant=False)
                 if activation_checkpoint and torch.is_grad_enabled()
                 else model(*inputs))
    expected = clean_latent if prediction_type == "x0" else epsilon
    if prediction_type == "x0":
        # Keep the MSE target in the frozen encoder's space even when the bottleneck is learned.
        predicted = diffusion_to_lidar(model, predicted)
    mse = F.mse_loss(predicted, expected, reduction=reduction)
    if batch_counts is not None:
        mse = mse / (batch_counts[0] * predicted.shape[1])
    return mse, predicted, expected, batch_time


def _losses(rows, autoencoder, model, alpha_bars, device, *, latent_scale,
            rollout_steps, gradient_steps, seed, generated_bce,
            deterministic_noise: bool, conditioner=None,
            forward_timestep: int | None = None, forward_min_timestep: int = 0,
            occupied_weight: float = 1., zero_latent: bool = False, occupancy_only: bool = False,
            connected: bool = False, ij_plan=None,
            diagnostics: bool = False, activation_checkpoint: bool = False,
            batch_counts: tuple[int, int, int, int] | None = None, prediction_type: str = "epsilon",
            x0_clip: float = 2.0, point_offset_weight: float = 0.0,
            remove_ground: bool = False, ground_penalty_weight: float = 0.0, prepared=None):
    fast = hasattr(conditioner, "prepare_fine_batch")
    occupancy_only = occupancy_only or zero_latent
    if prepared is None:
        prepared = _prepare(rows, autoencoder, device, training_target=not occupancy_only,
                            conditioner=conditioner)
    if prepared is None:
        return None
    (fine, parents, target, clean_present, faulty, faulty_present, radar,
     clean_at_gate, observed_at_gate) = prepared
    reduction = "sum" if batch_counts is not None else "mean"
    ij = connected and prediction_type in ("epsilon", "velocity")
    intermediate = [] if getattr(model, "supervise_each_x0", False) else None
    if intermediate is not None and (not connected or ij or gradient_steps != 4):
        raise ValueError("Context E needs gradients on four connected x0 predictions")
    if connected:
        if (occupancy_only or not generated_bce or diagnostics or point_offset_weight
                or ground_penalty_weight or forward_timestep is not None):
            raise ValueError("Connected AURA training requires both diffusion and occupancy losses")
        expected = target / latent_scale
    elif occupancy_only:
        if (not generated_bce or diagnostics or point_offset_weight or ground_penalty_weight
                or rollout_steps != 1 or gradient_steps != 1 or prediction_type != "x0"):
            raise ValueError("AURA F/G require one differentiable occupancy pass and no other loss")
        # No clean encoding, no forward corruption, no auxiliary regression.
        mse = faulty.new_zeros(())
    else:
        mse, predicted, expected, batch_time = _diffusion_regression(
            rows, model, alpha_bars, device, parents, target, faulty, radar, faulty_present,
            deterministic_noise=deterministic_noise, seed=seed, forward_min_timestep=forward_min_timestep,
            forward_timestep=forward_timestep, latent_scale=latent_scale,
            activation_checkpoint=activation_checkpoint, prediction_type=prediction_type,
            reduction=reduction, batch_counts=batch_counts)
    if ij:
        if rollout_steps != aura_ij.STEPS or gradient_steps != rollout_steps:
            raise ValueError("I/J require four differentiable reverse steps")
        times, sites = ij_plan if ij_plan is not None else aura_ij.training_plan(rows, seed)
        noise = _frame_noise(model, parents, faulty, [r["frame_id"] for r in rows], seed,
                             [len(r["fine_zyx"]) for r in rows] if fast else None)
        x0, mse = aura_ij.rollout(
            model, parents, faulty / latent_scale, faulty_present, radar, alpha_bars, noise, times,
            prediction_type=prediction_type, x0_clip=x0_clip, target=expected, supervised_sites=sites,
            activation_checkpoint=activation_checkpoint)
    elif generated_bce or point_offset_weight or ground_penalty_weight:
        corrupt_target = connected and not getattr(model, "deterministic_refinement", False)
        x0 = _sample(model, parents, faulty / latent_scale, faulty_present,
                     radar, alpha_bars, [row["frame_id"] for row in rows],
                     steps=rollout_steps, seed=seed,
                     gradient_steps=gradient_steps,
                     activation_checkpoint=activation_checkpoint,
                     prediction_type=prediction_type, x0_clip=x0_clip,
                     zero_latent=zero_latent,
                     intermediate_x0=intermediate,
                     training_latent=expected if corrupt_target else None,
                     training_min_timestep=forward_min_timestep,
                     scene_maps=_scene_maps(model, conditioner, rows, device),
                     site_counts=[len(row["fine_zyx"]) for row in rows] if fast else None)
    if connected and not ij:
        # Reuse the final expansion for both losses.
        predicted = diffusion_to_lidar(model, x0)
        if intermediate is not None:
            step_mse = _per_step_mse(model, intermediate, predicted, expected, batch_counts,
                                     activation_checkpoint)
            mse = step_mse.mean()
        else:
            mse = F.mse_loss(predicted, expected, reduction=reduction)
            if batch_counts is not None:
                mse = mse / (batch_counts[0] * predicted.shape[1])
    bce = mse.new_zeros(())
    allowed = ~observed_at_gate
    logits_needed = generated_bce or ground_penalty_weight
    if logits_needed:
        decoder_latent = predicted if connected and not ij else diffusion_to_lidar(model, x0)
        decoded = decode_codes(autoencoder, parents, decoder_latent * latent_scale)
        gate_logits = (decoded.logits if fast and decoded.coordinates is fine else
                       gather_logits(decoded.coordinates, decoded.logits, fine))
        occupied = conditioner.occupied if fast else _occupied_at_gate
        if occupancy_only:
            clean_at_gate = occupied(rows, fine, device, _target_name(rows))
        if remove_ground:
            is_ground = ground_only(clean_at_gate, occupied(rows, fine, device, "full_clean_xyz"))
            bce_allowed = allowed | is_ground
        else:
            bce_allowed = allowed
        if generated_bce and bool(bce_allowed.any()):
            bce = _occupancy_bce(gate_logits[bce_allowed], clean_at_gate[bce_allowed],
                                 occupied_weight, reduction)
            if batch_counts is not None:
                bce = bce / max(batch_counts[1], 1)
        elif occupancy_only:
            # An entirely observed microbatch contributes no gradient.
            bce = gate_logits.sum() * 0.
    step_wbce = None
    if getattr(model, "progressive_wbce", False):
        from HDD_Model.context_e_losses import PROGRESSIVE
        if intermediate is None or not generated_bce:
            raise ValueError("Progressive occupancy requires all four Context E estimates")

        def auxiliary(estimate):
            latent = diffusion_to_lidar(model, estimate)
            output = decode_codes(autoencoder, parents, latent * latent_scale)
            scores = (output.logits if fast and output.coordinates is fine else
                      gather_logits(output.coordinates, output.logits, fine))
            loss = _occupancy_bce(scores[bce_allowed], clean_at_gate[bce_allowed],
                                  occupied_weight, reduction)
            return loss if batch_counts is None else loss / max(batch_counts[1], 1)

        if bool(bce_allowed.any()):
            aux = [checkpoint(auxiliary, x, use_reentrant=False) if activation_checkpoint
                   else auxiliary(x) for x in intermediate[1:]]
            step_wbce = torch.stack([*aux, bce])
            bce = step_wbce @ step_wbce.new_tensor(PROGRESSIVE[1:])
        else:
            step_wbce = bce.new_zeros(3)
    detail = {} if logits_needed and remove_ground else None
    if detail is not None:
        detail["ground_suppression_loss"] = ground_penalty(
            gate_logits, is_ground, count=batch_counts[3] if batch_counts is not None else None)
    if diagnostics:
        site_error = (predicted.detach() - expected).square().mean(1)
        site_time = batch_time[parents[:, 0].long()]
        bins = torch.div(site_time, 200, rounding_mode="floor").clamp(max=4)
        detail = {"timestep_error": torch.bincount(
                      bins, weights=site_error, minlength=5).cpu().tolist(),
                  "timestep_sites": torch.bincount(bins, minlength=5).cpu().tolist(),
                  "occupied_error": float(site_error[clean_present].sum()),
                  "occupied_sites": int(clean_present.sum()),
                  "empty_error": float(site_error[~clean_present].sum()),
                  "empty_sites": int((~clean_present).sum()),
                  "by_fault": {}}
        for frame, row in enumerate(rows):
            selected = parents[:, 0] == frame
            fault = row.get("fault_kind") or "unknown"
            value = detail["by_fault"].setdefault(fault, [0.0, 0])
            value[0] += float(site_error[selected].sum())
            value[1] += int(selected.sum())
    if point_offset_weight:
        offset_loss = mse.new_zeros(())
        positive = allowed & clean_at_gate
        cells = fine[positive]
        if len(cells):
            expected_offsets, _ = _clean_centroid_offsets(rows, cells, device)
            predicted_offsets = model.point_offset_head(x0[positive])
            offset_loss = F.smooth_l1_loss(
                predicted_offsets, expected_offsets, beta=0.2, reduction=reduction)
            if batch_counts is not None:
                offset_loss = offset_loss / (max(batch_counts[2], 1) * 3)
        if detail is None:
            detail = {}
        detail["point_offset_loss"] = offset_loss
    if intermediate is not None:
        detail = dict(detail or {}, x0_mse_steps=step_mse.detach())
    if step_wbce is not None:
        detail["wbce_steps_234"] = step_wbce.detach()
    return mse, bce, detail


def _backward_batch(rows, autoencoder, model, alpha_bars, device, *,
                    mse_weight, bce_weight, microbatch_size, loss_options, gradnorm=None):
    offset_weight = loss_options.get("point_offset_weight", 0.0)
    ground_weight = loss_options.get("ground_penalty_weight", 0.0)
    ground_active = loss_options.get("remove_ground", False) and (
        loss_options["generated_bce"] or ground_weight > 0)
    batch_counts = None
    if microbatch_size < len(rows):
        fine, parents = radar_parent_sites(
            [torch.as_tensor(row["fine_zyx"]) for row in rows], device,
            stride=getattr(autoencoder, "latent_stride", 2))
        if not len(parents):
            return None
        allowed_count = offset_count = ground_count = 0
        if loss_options["generated_bce"] or offset_weight or ground_weight:
            faulty = _clouds(rows, "faulty_xyz", device)
            allowed = ~torch.isin(_keys(fine), _keys(faulty))
            if offset_weight or ground_active:
                clean = _occupied_at_gate(rows, fine, device, _target_name(rows))
            if offset_weight:
                offset_count = int((allowed & clean).sum())
            if ground_active:
                is_ground = ground_only(
                    clean, _occupied_at_gate(rows, fine, device, "full_clean_xyz"))
                ground_count = int(is_ground.sum())
                allowed |= is_ground
                del is_ground
            allowed_count = int(allowed.sum())
            if offset_weight or ground_active:
                del clean
            del faulty, allowed
        batch_counts = len(parents), allowed_count, offset_count, ground_count
        del fine, parents

    mse_total = bce_total = offset_total = ground_total = 0.0
    step_totals = None
    occupancy_totals = None
    processed = False
    ij = loss_options.get("connected") and loss_options.get("prediction_type") in ("epsilon", "velocity")
    if ij:
        times, supervised_sites = aura_ij.training_plan(rows, loss_options["seed"])
    for start in range(0, len(rows), microbatch_size):
        if ij:
            loss_options = dict(loss_options, ij_plan=(times[start:start + microbatch_size], supervised_sites))
        result = _losses(rows[start:start + microbatch_size], autoencoder, model, alpha_bars, device,
                         **loss_options, batch_counts=batch_counts)
        if result is None:
            continue
        mse, bce, detail = result
        loss = mse_weight * mse + bce_weight * bce
        if detail is not None and "x0_mse_steps" in detail:
            steps = detail["x0_mse_steps"]
            step_totals = steps if step_totals is None else step_totals + steps
        if detail is not None and "wbce_steps_234" in detail:
            parts = detail["wbce_steps_234"]
            occupancy_totals = parts if occupancy_totals is None else occupancy_totals + parts
        if offset_weight:
            offset = detail["point_offset_loss"]
            loss = loss + offset_weight * offset
            offset_total += float(offset.detach())
            del offset
        if ground_active:
            ground = detail["ground_suppression_loss"]
            if ground_weight:
                loss = loss + ground_weight * ground
            ground_total += float(ground.detach())
            del ground
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite Stage II loss on {rows[start]['frame_id']}")
        if gradnorm is not None:
            gradnorm.collect(model.latent_expander.weight, mse, bce)
        loss.backward()
        processed = True
        mse_total += float(mse.detach())
        bce_total += float(bce.detach())
        del result, mse, bce, loss, detail
    if not processed:
        return None
    metrics = {}
    if step_totals is not None:
        metrics["x0_mse_steps"] = step_totals
    if occupancy_totals is not None:
        metrics["wbce_steps_234"] = occupancy_totals
    if offset_weight:
        metrics["point_offset_loss"] = offset_total
    if ground_active:
        metrics["ground_suppression_loss"] = ground_total
    return mse_total, bce_total, metrics or None


def _train_batch(rows, autoencoder, model, optimizer, alpha_bars, device, args, loss_options):
    configured_size = args.train_microbatch_size
    gradnorm = getattr(args, "loss_balancer", None)
    size = min(configured_size or len(rows), len(rows))
    while True:
        optimizer.zero_grad(set_to_none=True)
        weights = gradnorm.begin() if gradnorm is not None else (args.mse_weight, args.bce_weight)
        try:
            result = _backward_batch(rows, autoencoder, model, alpha_bars, device,
                                     mse_weight=weights[0], bce_weight=weights[1],
                                     microbatch_size=size,
                                     loss_options=loss_options, gradnorm=gradnorm)
        except (MemoryError, RuntimeError) as error:
            message_text = str(error).lower()
            cuda_oom = isinstance(error, torch.cuda.OutOfMemoryError) or (
                "cuda" in message_text and "out of memory" in message_text)
            faster_k = getattr(model, "k_reuse", False) or getattr(model, "k_recompute", 4) < 4
            if configured_size is None or (size == 1 and not faster_k) or not cuda_oom:
                raise
        else:
            break
        # Release the failed graph before retrying and discard its partial gradients.
        optimizer.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        if faster_k:
            model.k_reuse, model.k_recompute = False, 4
            print("CUDA memory limit reached. Retrying this batch with standard K checkpointing.",
                  flush=True)
            continue
        size = max(1, size // 2)
        print(f"CUDA memory allocation failed for batch starting {rows[0]['frame_id']}. "
              f"Retrying with at most {size} frames at a time.", flush=True)
    if result is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=gradnorm is not None)
        if gradnorm is not None:
            gradnorm.advance(result[0], result[1])
            result[2]["task_weights"] = weights
        optimizer.step()
    return result


def _epoch(loader, autoencoder, model, optimizer, alpha_bars, device, args,
           epoch, *, label, conditioner=None, batch_total=None, timing_limit=None):
    model.train(optimizer is not None)
    # Reset the sampler for this epoch. Resuming at epoch N then sees exactly
    # the same frames, batches, timesteps and Gaussian noise
    # as an uninterrupted run, independent of backbone initialization.
    if args.configuration_id is not None and optimizer is not None:
        loader.generator.manual_seed(args.seed + epoch)
    total = mse_total = bce_total = offset_total = ground_total = frames = 0
    step_sum = None
    occupancy_sum = None
    task_totals = [0., 0.]
    detail_total = {"timestep_error": [0.0] * 5,
                    "timestep_sites": [0] * 5,
                    "occupied_error": 0.0, "occupied_sites": 0,
                    "empty_error": 0.0, "empty_sites": 0,
                    "by_fault": {}}
    if timing_limit is None:
        timing_limit = int(os.environ.get("STAGE2_TIMING_BATCHES", "0")) if epoch == 1 else 0
    timing_active = optimizer is not None and timing_limit > 0
    first_wait = steady_wait = compute_time = 0.0
    timed_batches = 0
    previous_end = time.perf_counter()
    description = f"Stage II {args.architecture} {label}"
    if batch_total is None:
        description += f" {epoch:03d}"
    prediction_type = getattr(args, "prediction_type", "epsilon")
    mse_prefix = aura_ij.MSE_KEYS[prediction_type].removesuffix("_mse")
    offset_weight = getattr(args, "point_offset_weight", 0.0) if optimizer is not None else 0.0
    ground_config = getattr(args, "ground_reconstruction", None) if optimizer is not None else None
    ground_weight = ground_config.active_penalty if ground_config else 0.0
    loss_options = dict(
        latent_scale=args.latent_scale, rollout_steps=args.rollout_steps,
        forward_timestep=getattr(args, "forward_timestep", None),
        forward_min_timestep=getattr(args, "forward_min_timestep", 0),
        occupied_weight=getattr(args, "occupied_weight", 1.),
        zero_latent=getattr(args, "zero_latent", False),
        occupancy_only=getattr(args, "occupancy_only", False),
        connected=getattr(args, "connected", False),
        gradient_steps=args.gradient_steps if optimizer is not None else 0,
        seed=args.seed + epoch if optimizer is not None else args.seed,
        generated_bce=optimizer is not None and args.bce_weight > 0,
        deterministic_noise=optimizer is None or args.configuration_id is not None,
        conditioner=conditioner, diagnostics=optimizer is None,
        activation_checkpoint=optimizer is not None and args.activation_checkpoint,
        prediction_type=prediction_type,
        x0_clip=getattr(args, "x0_clip", 2.0),
        point_offset_weight=offset_weight,
        remove_ground=bool(ground_config and ground_config.remove_ground_from_target),
        ground_penalty_weight=ground_weight,
    )
    for batch_index, rows in enumerate(tqdm(
            loader, desc=description,
            unit="batch", total=batch_total, dynamic_ncols=True)):
        timed = timing_active and batch_index < timing_limit
        if timed:
            torch.cuda.synchronize(device)
            compute_start = time.perf_counter()
            if batch_index == 0:
                first_wait = compute_start - previous_end
            else:
                steady_wait += compute_start - previous_end
        if optimizer is None:
            with torch.no_grad():
                result = _losses(rows, autoencoder, model, alpha_bars, device, **loss_options)
        else:
            with torch.enable_grad():
                result = _train_batch(rows, autoencoder, model, optimizer, alpha_bars, device, args, loss_options)
        if result is None:
            if timed:
                torch.cuda.synchronize(device)
                compute_time += time.perf_counter() - compute_start
                previous_end = time.perf_counter()
                timed_batches += 1
            continue
        mse, bce, detail = result
        mse, bce = float(mse), float(bce)
        if detail is not None and "x0_mse_steps" in detail:
            weighted = detail["x0_mse_steps"].double() * len(rows)
            step_sum = weighted if step_sum is None else step_sum + weighted
        if detail is not None and "wbce_steps_234" in detail:
            weighted = detail["wbce_steps_234"].double() * len(rows)
            occupancy_sum = weighted if occupancy_sum is None else occupancy_sum + weighted
        wm, wb = (detail or {}).get("task_weights", (args.mse_weight, args.bce_weight))
        task_totals[0] += wm * len(rows)
        task_totals[1] += wb * len(rows)
        loss = wm * mse + wb * bce
        if offset_weight:
            offset = detail["point_offset_loss"]
            loss += offset_weight * offset
            offset_total += offset * len(rows)
        if detail is not None and "ground_suppression_loss" in detail:
            ground = detail["ground_suppression_loss"]
            loss += ground_weight * ground
            ground_total += ground * len(rows)
        if optimizer is None and not math.isfinite(loss):
            raise RuntimeError(f"Nonfinite Stage II loss on {rows[0]['frame_id']}")
        frames += len(rows)
        mse_total += mse * len(rows)
        bce_total += bce * len(rows)
        total += loss * len(rows)
        if optimizer is None and detail is not None:
            for name in ("timestep_error", "timestep_sites"):
                detail_total[name] = [a + b for a, b in
                                      zip(detail_total[name], detail[name])]
            for name in ("occupied_error", "occupied_sites", "empty_error", "empty_sites"):
                detail_total[name] += detail[name]
            for name, value in detail["by_fault"].items():
                target = detail_total["by_fault"].setdefault(name, [0.0, 0])
                target[0] += value[0]
                target[1] += value[1]
        if timed:
            torch.cuda.synchronize(device)
            compute_time += time.perf_counter() - compute_start
            previous_end = time.perf_counter()
            timed_batches += 1
    if frames == 0:
        raise RuntimeError(f"No radar-gated partial-loss frames in {label}")
    result = {"frames": frames, "generated_bce": bce_total / frames, "total_loss": total / frames}
    if step_sum is not None:
        result["x0_mse_steps"] = (step_sum / frames).tolist()
    if occupancy_sum is not None:
        result["wbce_steps_234"] = (occupancy_sum / frames).tolist()
    if getattr(args, "loss_balancer", None) is not None:
        result["task_weights"] = [v / frames for v in task_totals]
    if not (loss_options["occupancy_only"] or loss_options["zero_latent"]):
        result[f"{mse_prefix}_mse"] = mse_total / frames
    if offset_weight:
        result["point_offset_loss"] = offset_total / frames
    if ground_config and ground_config.remove_ground_from_target:
        result["ground_suppression_loss"] = ground_total / frames
    if optimizer is None:
        result[f"{mse_prefix}_by_timestep"] = [
            error / max(sites, 1) for error, sites in
            zip(detail_total["timestep_error"], detail_total["timestep_sites"])]
        result[f"{mse_prefix}_occupied_mse"] = (detail_total["occupied_error"] /
                                               max(detail_total["occupied_sites"], 1))
        result[f"{mse_prefix}_empty_mse"] = (detail_total["empty_error"] /
                                            max(detail_total["empty_sites"], 1))
        result[f"{mse_prefix}_by_fault"] = {key: value[0] / max(value[1], 1)
                                            for key, value in detail_total["by_fault"].items()}
    if timing_active and timed_batches:
        result["timing"] = {
            "first_batch_data_wait_seconds": first_wait,
            "steady_data_wait_seconds_per_batch": steady_wait / max(timed_batches - 1, 1),
            "compute_seconds_per_batch": compute_time / timed_batches,
            "timed_batches": timed_batches}
        print("Stage II timing: first data wait "
              f"{first_wait:.3f}s; steady data wait "
              f"{result['timing']['steady_data_wait_seconds_per_batch']:.3f}s/batch; "
              f"compute {result['timing']['compute_seconds_per_batch']:.3f}s/batch "
              f"over {timed_batches} batches", flush=True)
    return result


def _to_bzyx(coords: torch.Tensor) -> torch.Tensor:
    return coords[:, [0, 3, 2, 1]].long().cpu()


def _evaluate(loader, autoencoder, model, alpha_bars, device, args,
              *, threshold: float | None, split: str, conditioner=None,
              compute_chamfer: bool = False, loss_only: bool = False,
              include_bce: bool = True, tune_iou: bool = False, include_forward_mse=False,
              collect_additions=None, collect_views=None) -> dict:
    """Evaluate generated occupancy losses, metrics, or a calibration sweep."""
    zero_latent = getattr(args, "zero_latent", False)
    connected = getattr(args, "connected", False)
    ij = connected and args.prediction_type in ("epsilon", "velocity")
    if (zero_latent or getattr(args, "occupancy_only", False)) and include_forward_mse:
        raise ValueError("Forward MSE is disabled for AURA F/G")
    if loss_only and (threshold is None or compute_chamfer or not include_bce):
        raise ValueError("Loss-only validation requires BCE, a fixed threshold, and no Chamfer scoring")
    if tune_iou and (threshold is None or loss_only or compute_chamfer):
        raise ValueError("Tuned IoU requires a validation reference threshold and occupancy metrics")
    exact_in_gate_only = getattr(args, "exact_in_gate_only", False)
    fast = hasattr(conditioner, "prepare_fine_batch")
    if include_forward_mse and not ((fast or connected) and exact_in_gate_only and include_bce and
                                    (args.prediction_type == "x0" or ij) and not loss_only):
        raise ValueError("Joint loss evaluation requires fine-grid validation")
    mse_sum = 0.0
    mse_frames = 0
    step_sum = None
    score_steps = include_forward_mse and getattr(model, "supervise_each_x0", False)
    if exact_in_gate_only and (threshold is None or compute_chamfer or tune_iou):
        raise ValueError("Exact in-gate validation requires a fixed occupancy threshold")
    validation = TunedOccupancyValidation() if tune_iou else None
    exact_sweep = (ExactValidationThresholdSweep()
                   if threshold is None and getattr(args, "validation_threshold_sweep", False)
                   else None)
    score_bce = threshold is not None and include_bce
    offset_head = getattr(model, "point_offset_head", None) if threshold is not None else None
    ground_config = getattr(args, "ground_reconstruction", None)
    score_ground = (ground_config is not None and threshold is not None and
                    (not exact_in_gate_only or score_bce))
    ground_loss_sum = 0.0
    ground_loss_sites = 0
    radar_ground_counts = Counter()
    offset_loss = centroid_error = center_error = 0.0
    offset_sites = 0
    if exact_in_gate_only:
        exact_counts = torch.zeros(3, dtype=torch.long, device=device)
        exact_frames = 0
    model.eval()
    if threshold is not None:
        missing = empty_accumulator()
        faulty_total = empty_accumulator()
        completed_total = empty_accumulator()
        occupied_bce_sum = empty_bce_sum = 0.0
        occupied_sites = empty_sites = validation_frames = 0
        by_fault = {}
        sample_seconds = conditioning_seconds = 0.0
        latent_squared = latent_absolute = latent_cosine = latent_values = latent_sites = 0
    else:
        bins = {name: {"all": torch.zeros(1001, dtype=torch.long),
                       "true": torch.zeros(1001, dtype=torch.long),
                       "baseline_tp": 0, "baseline_predicted": 0,
                       "target": 0, "frames": 0}
                for name in ("calibration", "heldout")}
    if loss_only:
        phase = "occupancy BCE"
    elif exact_in_gate_only:
        phase = "exact in-gate IoU"
    else:
        phase = "sweep" if threshold is None else "metrics"
    with torch.no_grad():
        for rows in tqdm(loader, desc=f"Stage II {args.architecture} {split}"
                         f" {phase}",
                         unit="batch", dynamic_ncols=True):
            if score_bce:
                validation_frames += len(rows)
            if compute_chamfer:
                torch.cuda.synchronize(device)
                phase_start = time.perf_counter()
            prepared = _prepare(rows, autoencoder, device,
                                training_target=False, conditioner=conditioner)
            if compute_chamfer:
                torch.cuda.synchronize(device)
                conditioning_seconds += time.perf_counter() - phase_start
            if prepared is None:
                fine = torch.empty((0, 4), dtype=torch.int32, device=device)
                probability = torch.empty(0, dtype=torch.float32, device=device)
                clean_at_gate = observed_at_gate = torch.empty(
                    0, dtype=torch.bool, device=device)
                full_at_gate = non_ground_at_gate = is_ground = clean_at_gate
            else:
                (fine, parents, _, _, faulty, present, radar,
                 _, observed_at_gate) = prepared
                if compute_chamfer:
                    phase_start = time.perf_counter()
                frame_ids = [row["frame_id"] for row in rows]
                site_counts = [len(row["fine_zyx"]) for row in rows] if fast else None
                intermediate = [] if score_steps else None
                if ij:
                    noise = _frame_noise(model, parents, faulty, frame_ids, args.seed, site_counts)
                    x0, _ = aura_ij.rollout(
                        model, parents, faulty / args.latent_scale, present, radar, alpha_bars,
                        noise, [aura_ij.PURE] * len(rows), prediction_type=args.prediction_type,
                        x0_clip=args.x0_clip)
                else:
                    x0 = _sample(model, parents, faulty / args.latent_scale, present,
                                 radar, alpha_bars, frame_ids, steps=args.validation_steps,
                                 seed=args.seed, gradient_steps=0,
                                 prediction_type=getattr(args, "prediction_type", "epsilon"),
                                 x0_clip=getattr(args, "x0_clip", 2.0),
                                 scene_maps=_scene_maps(model, conditioner, rows, device),
                                 intermediate_x0=intermediate,
                                 zero_latent=zero_latent, site_counts=site_counts)
                if compute_chamfer:
                    torch.cuda.synchronize(device)
                    sample_seconds += time.perf_counter() - phase_start
                decoder_latent = diffusion_to_lidar(model, x0)
                decoded = decode_codes(autoencoder, parents, decoder_latent * args.latent_scale)
                gate_logits = (decoded.logits if fast and decoded.coordinates is fine else
                               gather_logits(decoded.coordinates, decoded.logits, fine))
                if not bool(torch.isfinite(gate_logits).all()):
                    raise RuntimeError(f"Nonfinite generated logits on {rows[0]['frame_id']}")
                if not loss_only:
                    probability = gate_logits.sigmoid()
                # Ground truth enters only after all model scores are fixed.
                if include_forward_mse:
                    clean = (conditioner.clean_cells(rows, device) if fast else
                             _clouds(rows, _target_name(rows), device))
                    target, clean_at_gate = _clean_target_codes(rows, autoencoder, clean, parents)
                    if ij:
                        # The pure generation starts above have no diffusion target.
                        # Measure held-out denoising with fixed t and noise after scoring.
                        _, mse = aura_ij.rollout(
                            model, parents, faulty / args.latent_scale, present, radar, alpha_bars,
                            noise, aura_ij.forward_times(frame_ids, args.seed, mixed=False),
                            prediction_type=args.prediction_type, x0_clip=args.x0_clip,
                            target=target / args.latent_scale, supervised_sites=len(parents), mse_only=True)
                    elif score_steps:
                        step_mse = _per_step_mse(model, intermediate, decoder_latent, target / args.latent_scale)
                        mse = step_mse.mean()
                        weighted = step_mse.double() * len(rows)
                        step_sum = weighted if step_sum is None else step_sum + weighted
                    elif connected:
                        # Score the same final latent used for occupancy and IoU.
                        mse = F.mse_loss(decoder_latent, target / args.latent_scale)
                    else:
                        mse, _, _ = _losses(
                            rows, autoencoder, model, alpha_bars, device, latent_scale=args.latent_scale,
                            rollout_steps=args.rollout_steps, gradient_steps=0, seed=args.seed,
                            deterministic_noise=True, generated_bce=False, conditioner=conditioner,
                            forward_timestep=args.forward_timestep, prediction_type=args.prediction_type,
                            forward_min_timestep=getattr(args, "forward_min_timestep", 0),
                            prepared=(fine, parents, target, clean_at_gate, faulty, present, radar,
                                      clean_at_gate, observed_at_gate))
                    value = float(mse)
                    if not math.isfinite(value):
                        raise RuntimeError(f"Nonfinite validation MSE on {rows[0]['frame_id']}")
                    mse_sum += value * len(rows)
                    mse_frames += len(rows)
                    del target, mse
                elif fast:
                    clean_at_gate = conditioner.occupied(rows, fine, device, _target_name(rows))
                else:
                    clean = _clouds(rows, _target_name(rows), device)
                    clean_at_gate = torch.isin(_keys(fine), _keys(clean))
                full_at_gate = clean_at_gate
                if (ground_config and ground_config.remove_ground_from_target and
                        (score_ground or not exact_in_gate_only)):
                    occupied = conditioner.occupied if fast else _occupied_at_gate
                    full_at_gate = occupied(rows, fine, device, "full_clean_xyz")
                if score_ground:
                    if ground_config.remove_ground_from_target:
                        non_ground_at_gate = clean_at_gate
                    else:
                        non_ground_at_gate = _occupied_at_gate(rows, fine, device, "non_ground_xyz")
                    is_ground = ground_only(non_ground_at_gate, full_at_gate)
                    ground_logits = gate_logits[is_ground]
                    ground_loss_sum += float(F.softplus(ground_logits).sum())
                    ground_loss_sites += len(ground_logits)
                if offset_head is not None:
                    positive = clean_at_gate & ~observed_at_gate
                    cells = fine[positive]
                    if len(cells):
                        expected_offsets, scale = _clean_centroid_offsets(rows, cells, device)
                        offsets = offset_head(x0[positive])
                        offset_loss += float(F.smooth_l1_loss(
                            offsets, expected_offsets, beta=0.2, reduction="sum"))
                        centroid_error += float(((offsets - expected_offsets) * scale).norm(dim=1).sum())
                        center_error += float((expected_offsets * scale).norm(dim=1).sum())
                        offset_sites += len(cells)
                if compute_chamfer:
                    reference = autoencoder.encode(clean)
                    clean_codes, _ = gather_codes(reference.C, reference.F,
                                                  parents)
                    errors = decoder_latent * args.latent_scale - clean_codes
                    latent_squared += float(errors.square().sum())
                    latent_absolute += float(errors.abs().sum())
                    latent_cosine += float(F.cosine_similarity(
                        decoder_latent, clean_codes, dim=1, eps=1e-8).sum())
                    latent_values += errors.numel()
                    latent_sites += len(parents)
                if score_bce:
                    allowed = ~observed_at_gate
                    if ground_config and ground_config.remove_ground_from_target:
                        allowed |= is_ground
                    targets = clean_at_gate[allowed]
                    bce = F.binary_cross_entropy_with_logits(
                        gate_logits[allowed], targets.float(), reduction="none")
                    occupied_bce_sum += float(bce[targets].sum())
                    empty_bce_sum += float(bce[~targets].sum())
                    occupied_count = int(targets.sum())
                    occupied_sites += occupied_count
                    empty_sites += len(targets) - occupied_count
            if loss_only:
                continue
            if exact_in_gate_only:
                eligible = ~observed_at_gate
                if collect_additions is not None:
                    collect_additions(probability[eligible], clean_at_gate[eligible])
                if collect_views is not None:
                    batch_ids = fine[eligible, 0] if prepared is not None else eligible.long()
                    collect_views(rows, batch_ids, probability[eligible], clean_at_gate[eligible])
                predicted = (probability >= threshold) & eligible
                target = clean_at_gate & eligible
                exact_counts += torch.stack((predicted.sum(), target.sum(), (predicted & target).sum()))
                exact_frames += len(rows)
                continue
            for batch, row in enumerate(rows):
                local_frame = fine[:, 0] == batch
                selected = local_frame & ~observed_at_gate
                local = fine[selected].clone()
                local[:, 0] = 0
                local_prob = probability[selected]
                local_truth = clean_at_gate[selected]
                radar_ground = None
                if score_ground:
                    regions = row["radar_ground_regions"]
                    if regions is not None:
                        regions = regions[(~observed_at_gate[local_frame]).cpu()].numpy()
                    radar_ground = RadarGroundFrame(
                        non_ground_at_gate[selected].cpu().numpy(),
                        is_ground[selected].cpu().numpy(), regions,
                        row["missing_non_ground"], row["missing_ground_only"])
                if validation is not None:
                    validation.add(_to_bzyx(local), local_prob.cpu(), local_truth.cpu(),
                                   row["full_clean_xyz"], row["faulty_xyz"],
                                   full_occupied=(full_at_gate[selected].cpu() if
                                                  ground_config and ground_config.remove_ground_from_target else None),
                                   radar_ground=radar_ground)
                    continue
                if exact_sweep is not None:
                    clean, observed, _ = full_frame_voxels(
                        row["full_clean_xyz"], row["faulty_xyz"], _to_bzyx(local[:0]))
                    exact_sweep.add(local_prob.cpu(), local_truth.cpu(),
                                    full_at_gate[selected].cpu(), clean, observed)
                    continue
                if threshold is None:
                    group = ("calibration" if bins["calibration"]["frames"] <
                             args.calibration_frames else "heldout")
                    stat = bins[group]
                    index = (local_prob * 1000).long().clamp(0, 1000).cpu()
                    stat["all"] += torch.bincount(index, minlength=1001)
                    stat["true"] += torch.bincount(index[full_at_gate[selected].cpu()],
                                                   minlength=1001)
                    clean, faulty_scene, _ = full_frame_voxels(
                        row["full_clean_xyz"], row["faulty_xyz"],
                        _to_bzyx(local[:0]))
                    stat["baseline_tp"] += int(torch.isin(
                        _keys(faulty_scene[:, [0, 3, 2, 1]]),
                        _keys(clean[:, [0, 3, 2, 1]])).sum())
                    stat["baseline_predicted"] += len(faulty_scene)
                    stat["target"] += len(clean)
                    stat["frames"] += 1
                    continue
                predicted = _to_bzyx(local[local_prob >= threshold])
                target = _to_bzyx(local[local_truth])
                if radar_ground is not None:
                    radar_ground.accumulate(radar_ground_counts, (local_prob >= threshold).cpu().numpy())
                add_counts = add_frame if compute_chamfer else add_occupancy_frame
                add_counts(missing, predicted, target)
                clean, faulty_scene, completed = full_frame_voxels(
                    row["full_clean_xyz"], row["faulty_xyz"], predicted)
                add_counts(faulty_total, faulty_scene, clean)
                add_counts(completed_total, completed, clean)
                if compute_chamfer:
                    group = by_fault.setdefault(row["fault_kind"],
                        {name: empty_accumulator() for name in
                         ("missing", "faulty", "completed")})
                    add_frame(group["missing"], predicted, target)
                    add_frame(group["faulty"], faulty_scene, clean)
                    add_frame(group["completed"], completed, clean)
    if threshold is not None:
        result = {"split": split, "threshold": threshold}
        if include_forward_mse:
            result[aura_ij.MSE_KEYS[args.prediction_type]] = mse_sum / max(mse_frames, 1)
            result["forward_frames"] = mse_frames
            if step_sum is not None:
                result["x0_mse_steps"] = (step_sum / mse_frames).tolist()
        if score_ground:
            result.update(validation_ground_suppression_loss=ground_loss_sum / max(ground_loss_sites, 1),
                          validation_ground_loss_voxels=ground_loss_sites)
            if radar_ground_counts:
                result["radar_ground"] = radar_ground_summary(radar_ground_counts)
        if offset_head is not None:
            result.update(
                validation_point_offset_loss=offset_loss / max(3 * offset_sites, 1),
                validation_point_offset_voxels=offset_sites,
                validation_centroid_error_m=centroid_error / offset_sites if offset_sites else None,
                validation_voxel_center_error_m=center_error / offset_sites if offset_sites else None,
            )
        if score_bce:
            result.update({
                "validation_generated_bce": (occupied_bce_sum + empty_bce_sum) /
                max(occupied_sites + empty_sites, 1),
                "validation_occupied_bce": occupied_bce_sum / occupied_sites if occupied_sites else None,
                "validation_empty_bce": empty_bce_sum / empty_sites if empty_sites else None,
                "validation_occupied_voxels": occupied_sites,
                "validation_empty_voxels": empty_sites,
                "validation_frames": validation_frames,
            })
        if loss_only:
            return result
        if exact_in_gate_only:
            predicted, target, tp = exact_counts.tolist()
            union = predicted + target - tp
            result["missing_cell_additions"] = {
                "frames": exact_frames, "predicted": predicted, "eligible_target": target,
                "exact_tp": tp, "iou": tp / union if union else 0.0,
            }
            return result
        if validation is not None:
            result.update(validation.metrics(
                threshold, in_gate_only=getattr(args, "select_in_gate_iou_checkpoint", False)))
            return result
        result.update(missing_cell_additions=summarize(missing),
                      full_scene=completion_summary(faulty_total, completed_total))
        if compute_chamfer:
            result["by_fault"] = {key: {
                "missing_cell_additions": summarize(value["missing"]),
                "full_scene": completion_summary(value["faulty"],
                                                 value["completed"])}
                for key, value in by_fault.items()}
            result["latent"] = {
                "mse": latent_squared / max(latent_values, 1),
                "mae": latent_absolute / max(latent_values, 1),
                "mean_cosine_similarity": latent_cosine / max(latent_sites, 1)}
            result["timing"] = {
                "conditioning_seconds_per_frame": conditioning_seconds /
                    max(missing["frames"], 1),
                "sampling_seconds_per_frame": sample_seconds /
                    max(missing["frames"], 1),
                "seconds_per_diffusion_step": sample_seconds /
                    max(missing["frames"] * args.validation_steps, 1)}
        return result
    if exact_sweep is not None:
        return exact_sweep.metrics()
    return _select_threshold(bins)


def _select_threshold(bins: dict) -> dict:
    """Select full-scene exact IoU on the first 20% of validation frames."""
    def curve(stat):
        predicted = torch.flip(torch.cumsum(torch.flip(stat["all"], (0,)), 0), (0,))
        tp = torch.flip(torch.cumsum(torch.flip(stat["true"], (0,)), 0), (0,))
        truth = stat["target"]
        numerator = stat["baseline_tp"] + tp
        denominator = stat["baseline_predicted"] + predicted + truth - numerator
        iou = numerator.double() / denominator.clamp_min(1).double()
        return iou, predicted, tp

    calibration, _, _ = curve(bins["calibration"])
    selected = int(torch.argmax(calibration))
    # A no-addition policy is a valid outcome if this frozen decoder cannot help.
    if bins["calibration"]["baseline_tp"] / max(
            bins["calibration"]["baseline_predicted"] +
            bins["calibration"]["target"] -
            bins["calibration"]["baseline_tp"], 1) >= float(calibration[selected]):
        selected = 1001
    result = {"threshold": selected / 1000 if selected <= 1000 else 1.001,
              "selection_metric": "calibration_full_scene_exact_iou",
              "groups": {}}
    for name, stat in bins.items():
        iou, predicted, tp = curve(stat)
        if selected == 1001:
            added, added_tp = 0, 0
            chosen_iou = stat["baseline_tp"] / max(
                stat["baseline_predicted"] + stat["target"] -
                stat["baseline_tp"], 1)
        else:
            added, added_tp = int(predicted[selected]), int(tp[selected])
            chosen_iou = float(iou[selected])
        result["groups"][name] = {
            "frames": stat["frames"], "full_exact_iou": chosen_iou,
            "baseline_exact_iou": stat["baseline_tp"] / max(
                stat["baseline_predicted"] + stat["target"] -
                stat["baseline_tp"], 1),
            "added": added, "added_tp": added_tp,
            "calibration_best_iou": float(iou.max()) if name == "calibration" else None}
    return result


def _build_loader(args, split, *, limit, batch_size):
    dataset = _dataset(args, split, limit=limit)
    return DataLoader(dataset, batch_size=batch_size, shuffle=split == "train",
                      num_workers=args.workers, collate_fn=_rows,
                      pin_memory=True, persistent_workers=args.workers > 0,
                      prefetch_factor=getattr(args, "prefetch_factor", 2) if args.workers else None,
                      generator=torch.Generator().manual_seed(args.seed)), len(dataset)


def _benchmark_training(loader, autoencoder, model, optimizer, alpha_bars, device,
                        args, epoch, conditioner) -> dict:
    if getattr(args, "mirror_yaw_augmentation", False):
        loader.dataset.set_epoch(epoch)
    warmup_batches = math.ceil(64 / args.batch_size)
    warmup_frames = warmup_batches * args.batch_size
    measured_batches = args.benchmark_frames // args.batch_size
    if len(loader.dataset) < warmup_frames + args.benchmark_frames:
        raise ValueError("Too few training frames for the throughput benchmark")
    free_bytes, _ = torch.cuda.mem_get_info(device)
    available_bytes = free_bytes + torch.cuda.memory_reserved(device)
    batches = iter(loader)
    _epoch(islice(batches, warmup_batches), autoencoder, model, optimizer,
           alpha_bars, device, args, epoch, label=f"untimed warmup ({warmup_frames} frames)",
           conditioner=conditioner, timing_limit=0,
           batch_total=warmup_batches)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    measured = _epoch(islice(batches, measured_batches), autoencoder, model, optimizer,
                      alpha_bars, device, args, epoch, label=f"timed benchmark ({args.benchmark_frames} frames)",
                      conditioner=conditioner, timing_limit=0,
                      batch_total=measured_batches)
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    result = {"gpu": torch.cuda.get_device_name(device), "batch_size": args.batch_size,
              "activation_checkpoint": args.activation_checkpoint,
              "measured_frames": measured["frames"], "seconds": elapsed,
              "frames_per_second": measured["frames"] / elapsed,
              "available_bytes": available_bytes}
    probe_batches = min(len(loader) - warmup_batches - measured_batches,
                        max(2, 32 // args.batch_size))
    if args.benchmark_timing and probe_batches >= 2:
        probe = _epoch(islice(batches, probe_batches), autoencoder, model, optimizer,
                       alpha_bars, device, args, epoch, label="data wait and compute probe",
                       conditioner=conditioner, batch_total=probe_batches, timing_limit=probe_batches)
        result["timing"] = probe["timing"]
    result["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
    result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vod-root", type=Path, required=True)
    parser.add_argument("--data-cache-root", type=Path, required=True)
    parser.add_argument("--support-cache-root", type=Path, required=True)
    parser.add_argument("--min-distinct-radar-voxels", type=int, choices=(6, 12), default=12)
    parser.add_argument("--faulty-root", type=Path, required=True)
    parser.add_argument("--fault-region-root", type=Path, required=True)
    parser.add_argument("--radar-feature-root", type=Path, required=True)
    parser.add_argument("--radar-cache-root", type=Path,
                        help="Frozen density-filtered radar frames for voxel conditioning")
    parser.add_argument("--radar-checkpoint", type=Path, required=True)
    parser.add_argument("--lidar-checkpoint", type=Path, required=True)
    parser.add_argument("--faulty-lidar-checkpoint", type=Path)
    parser.add_argument("--reuse-pretrained-lidar", action="store_true",
                        help="Reuse a frozen LiDAR pair trained on other fault manifests")
    parser.add_argument("--architecture", choices=(*ARCHITECTURES, SHARED_GRID_SPCONV, FINE_GRID_SPCONV),
                        default="minkowski_unet")
    parser.add_argument("--spconv-levels", type=int, choices=(3, 4), default=4,
                        help="Use 64/128/256 channels with 3 levels or add a fourth 256-channel level")
    parser.add_argument("--spconv-one-downsample", action="store_true",
                        help="Keep the 128- and 256-channel stages on the same grid")
    sensor_inputs = parser.add_mutually_exclusive_group()
    sensor_inputs.add_argument("--radar-only-features", action="store_true",
                        help="Omit faulty-LiDAR vectors from fine-grid fusion while keeping presence")
    sensor_inputs.add_argument("--lidar-feature-adapter", action="store_true",
                               help="Project faulty-LiDAR vectors from 256 to 64 before fine-grid fusion")
    parser.add_argument("--spconv-wide", action="store_true",
                        help="Use 128/256/512 channels in the three-level fine-grid U-Net")
    parser.add_argument("--spconv-initial-width", type=int, choices=(64, 128, 192),
                        help="Override the first width of the wide fine-grid U-Net")
    parser.add_argument("--diffusion-channels", type=int, choices=(128,),
                        help="Use a learned 128-channel bottleneck around the frozen LiDAR decoder")
    parser.add_argument("--backbone-width", type=int)
    parser.add_argument("--radar-encoder", choices=("voxel", "pointnet2"),
                        default="pointnet2")
    parser.add_argument("--faulty-lidar-encoder",
                        choices=("minkowski", "voxel", "pointnet2"),
                        default="minkowski")
    parser.add_argument("--configuration-id")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--phase", choices=("train", "evaluate"), default="train")
    parser.add_argument("--skip-final-evaluation", action="store_true",
                        help="Only for the isolated CUDA smoke test")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--validation-threshold-sweep", action="store_true",
                        help="Evaluate exact IoUs at 1,001 thresholds in one validation pass")
    parser.add_argument("--expected-checkpoint-epoch", type=int)
    starting_checkpoint = parser.add_mutually_exclusive_group()
    starting_checkpoint.add_argument("--resume", type=Path)
    starting_checkpoint.add_argument("--init-weights", type=Path,
                                     help="Initialize only model weights for training on another dataset")
    parser.add_argument("--epochs", type=int, default=75)
    parser.add_argument("--early-stop-patience", type=int, default=0)
    parser.add_argument("--lr-halving-patience", type=int, default=0,
                        help="Halve AdamW LR after this many consecutive epochs without lower validation noise MSE; 0 disables")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--train-microbatch-size", type=int,
                        help="Backpropagate smaller chunks before each optimizer step and retry CUDA OOMs")
    parser.add_argument("--benchmark-frames", type=int, default=0,
                        help="Time this many training frames after a 64-frame warmup without saving weights")
    parser.add_argument("--benchmark-timing", action="store_true",
                        help="Measure data-loader wait and compute in a separate benchmark probe")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--prefetch-factor", type=int, default=2,
                        help="Number of batches each data loader worker keeps ready")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--mse-weight", type=float, default=1.0,
                        help="Coefficient of the denoiser regression MSE")
    parser.add_argument("--forward-timestep", type=int,
                        help="Use a fixed noise timestep for training and validation MSE (0–999)")
    parser.add_argument("--mirror-yaw-augmentation", action="store_true",
                        help="Augment training pairs with left-right reflection and ±5 degree yaw")
    parser.add_argument("--bce-weight", type=float, default=1.0)
    parser.add_argument("--point-offset-weight", type=float, default=0.0,
                        help="Fine-grid radar centroid Smooth L1 weight; zero disables the head")
    ground_options = parser.add_mutually_exclusive_group()
    ground_options.add_argument("--radar-reconstruction-config", type=Path)
    ground_options.add_argument("--radar-ground-ablation", choices=tuple("ABCDE"))
    parser.add_argument("--radar-ground-cache-root", type=Path)
    parser.add_argument("--latent-scale", type=float, default=4.0)
    parser.add_argument("--x0-clip", type=float, default=2.0,
                        help="Absolute rollout clamp in normalized latent units")
    parser.add_argument("--rollout-steps", type=int, default=64)
    parser.add_argument("--prediction-type", choices=("epsilon", "x0"), default="epsilon",
                        help="Predict additive noise or the normalized clean latent directly")
    parser.add_argument("--gradient-steps", type=int, default=4)
    parser.add_argument("--activation-checkpoint", action="store_true",
                        help="Recompute denoiser activations during backward to reduce GPU memory; does not change model or loss")
    parser.add_argument("--validation-steps", type=int, default=64)
    parser.add_argument("--reconstruction-val-every", type=int, default=5)
    parser.add_argument("--select-tuned-iou-checkpoints", action="store_true",
                        help="Every epoch, select separate full-scene and in-gate exact-IoU checkpoints")
    parser.add_argument("--select-in-gate-iou-checkpoint", action="store_true",
                        help="Every epoch, tune the threshold and select the checkpoint by exact in-gate IoU")
    parser.add_argument("--fixed-in-gate-threshold", type=float,
                        help="Use one occupancy threshold for in-gate checkpoint selection and final evaluation")
    parser.add_argument("--exact-in-gate-only", action="store_true",
                        help="Report only exact in-gate IoU and skip full-scene and tolerant metrics")
    parser.add_argument("--validation-bce-every-epoch", action="store_true",
                        help="Measure full-rollout validation BCE on epochs between reconstruction metrics")
    parser.add_argument("--metrics-only-validation", action="store_true",
                        help="Train to the epoch limit and score reconstruction metrics at the scheduled interval")
    parser.add_argument("--calibration-frames", type=int, default=260)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--val-limit", type=int)
    parser.add_argument("--seed", type=int, default=3103)
    args = parser.parse_args()
    if args.forward_timestep is not None and not 0 <= args.forward_timestep <= 999:
        parser.error("--forward-timestep must be between 0 and 999")
    if args.init_weights is not None and args.phase != "train":
        parser.error("--init-weights requires training mode")
    if args.validation_threshold_sweep and args.phase != "evaluate":
        parser.error("--validation-threshold-sweep requires --phase evaluate")
    try:
        args.ground_reconstruction = (
            RadarReconstruction.read(args.radar_reconstruction_config) if args.radar_reconstruction_config else
            RadarReconstruction.ablation(args.radar_ground_ablation) if args.radar_ground_ablation else None)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    ground_config = args.ground_reconstruction
    if bool(ground_config) != bool(args.radar_ground_cache_root):
        parser.error("Provide a radar ground config or ablation together with --radar-ground-cache-root")
    ground_weight = ground_config.active_penalty if ground_config else 0.0
    if args.select_tuned_iou_checkpoints and args.select_in_gate_iou_checkpoint:
        parser.error("Choose either dual-objective or in-gate-only checkpoint selection")
    select_tuned = args.select_tuned_iou_checkpoints or args.select_in_gate_iou_checkpoint
    objectives = ("in_gate",) if args.select_in_gate_iou_checkpoint else tuple(TUNED_CHECKPOINTS)
    fixed_in_gate = args.fixed_in_gate_threshold is not None
    if fixed_in_gate and (select_tuned or not 0 < args.fixed_in_gate_threshold < 1):
        parser.error("Use a fixed threshold between 0 and 1 without tuned checkpoint selection")
    if args.exact_in_gate_only and (not fixed_in_gate or args.validation_threshold_sweep):
        parser.error("--exact-in-gate-only requires a fixed in-gate threshold without a threshold sweep")
    validation_threshold = args.fixed_in_gate_threshold if fixed_in_gate else 0.5
    if select_tuned and args.phase != "train":
        parser.error("Tuned checkpoint selection requires training mode")
    if args.metrics_only_validation and (args.phase != "train" or args.validation_bce_every_epoch):
        parser.error("--metrics-only-validation requires training without --validation-bce-every-epoch")
    mse_key = "x0_mse" if args.prediction_type == "x0" else "noise_mse"
    mse_label = "x0_mse" if args.prediction_type == "x0" else "mse"
    if args.train_microbatch_size is not None and args.train_microbatch_size < 1:
        parser.error("--train-microbatch-size must be positive")
    if (not math.isfinite(args.mse_weight) or args.mse_weight < 0 or
            not math.isfinite(args.bce_weight) or args.bce_weight < 0 or
            not math.isfinite(args.point_offset_weight) or args.point_offset_weight < 0 or
            args.mse_weight + args.bce_weight + args.point_offset_weight + ground_weight == 0):
        parser.error("Loss weights must be finite and nonnegative, with at least one positive weight")
    if (args.batch_size < 1 or args.workers < 0 or args.prefetch_factor < 1 or args.epochs < 1 or
            args.lr_halving_patience < 0 or
            args.lr <= 0 or not math.isfinite(args.latent_scale) or args.latent_scale <= 0 or
            not math.isfinite(args.x0_clip) or args.x0_clip <= 0 or
            not 1 <= args.rollout_steps <= 1000 or
            not 1 <= args.gradient_steps <= args.rollout_steps or
            not 1 <= args.validation_steps <= 1000 or
            args.reconstruction_val_every < 1 or args.calibration_frames < 1 or args.benchmark_frames < 0):
        parser.error("Invalid training, rollout, or validation settings")
    if min(args.rollout_steps, args.validation_steps) == 1 and args.prediction_type != "x0":
        parser.error("A single denoising step requires direct x0 prediction")
    if args.benchmark_frames and (args.phase != "train" or
                                  args.configuration_id is not None or
                                  args.benchmark_frames % args.batch_size):
        parser.error("Benchmarking requires non-matrix training and complete timed batches")
    if not torch.cuda.is_available():
        parser.error("CUDA and MinkowskiEngine are required")
    if args.radar_encoder == "voxel" and args.radar_cache_root is None:
        parser.error("Voxel radar conditioning requires --radar-cache-root")
    if args.min_distinct_radar_voxels != 12 and args.radar_encoder != "voxel":
        parser.error("The 6-voxel rule requires voxel radar conditioning")
    if args.min_distinct_radar_voxels != 12 and args.faulty_lidar_encoder == "minkowski":
        parser.error("The 6-voxel voxel-radar trial requires a structural LiDAR encoder")
    if (args.faulty_lidar_encoder != "minkowski" and
            args.faulty_lidar_checkpoint is None):
        parser.error("Structural faulty-LiDAR conditioning requires its checkpoint")
    fine_grid = args.architecture == FINE_GRID_SPCONV
    if args.mirror_yaw_augmentation and (not fine_grid or args.radar_encoder != "voxel"):
        parser.error("--mirror-yaw-augmentation requires fine-grid Stage II with voxel radar conditioning")
    if args.reuse_pretrained_lidar and (not fine_grid or args.faulty_lidar_encoder != "voxel"):
        parser.error("--reuse-pretrained-lidar requires the fine-grid LiDAR VoxelNet pair")
    if args.diffusion_channels is not None and (not fine_grid or args.prediction_type != "x0"):
        parser.error("--diffusion-channels requires direct x0 fine-grid SpConv")
    if args.spconv_wide and (not fine_grid or args.spconv_levels != 3):
        parser.error("--spconv-wide requires three-level fine-grid SpConv")
    if args.spconv_initial_width is not None and not args.spconv_wide:
        parser.error("--spconv-initial-width requires --spconv-wide")
    if (args.radar_only_features or args.lidar_feature_adapter) and not fine_grid:
        parser.error("Sensor fusion ablations require fine-grid SpConv")
    if args.spconv_one_downsample and (not fine_grid or args.spconv_levels != 3):
        parser.error("--spconv-one-downsample requires three-level fine-grid SpConv")
    if ground_config and not fine_grid:
        parser.error("Prepared radar ground targets require stride-one fine-grid SpConv")
    if ground_config and args.phase == "train":
        audit_cache = RadarGroundCache(args, "val", ground_config)
        audit_path = audit_cache.path / "autoencoder_audit.json"
        if not audit_path.is_file():
            parser.error(f"Run the frozen autoencoder audit before training. Missing {audit_path}")
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if (audit["cache_identity"] != audit_cache.identity or
                audit["normalized_latent"]["divisor"] != args.latent_scale):
            parser.error(f"The frozen autoencoder audit does not match these targets: {audit_path}")
    if args.point_offset_weight and not fine_grid:
        parser.error("--point-offset-weight requires the stride-one fine-grid SpConv U-Net")
    shared_grid = fine_grid or args.architecture == SHARED_GRID_SPCONV
    if args.spconv_levels != 4 and not shared_grid:
        parser.error("--spconv-levels 3 requires a shared-grid or fine-grid SpConv U-Net")
    if shared_grid and (args.radar_encoder != "voxel" or args.faulty_lidar_encoder != "voxel"):
        parser.error("Shared-grid SpConv requires the voxel LiDAR and radar encoders")
    if args.configuration_id is not None and (
            args.faulty_lidar_encoder == "minkowski" or args.mse_weight != 1.0 or args.bce_weight != 0
            or args.prediction_type != "epsilon" or shared_grid):
        parser.error("Architecture matrix requires a matrix backbone, structural LiDAR encoder, and pure noise MSE")
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    saved_ae = torch.load(args.lidar_checkpoint, map_location="cpu",
                          weights_only=False)
    expected_ae = {"width": FINE_WIDTHS[0], "levels": 0} if fine_grid else {"width": 32, "levels": 1}
    if saved_ae.get("grid") != asdict(GRID) or saved_ae.get("model") != expected_ae:
        raise ValueError(f"{args.architecture} requires the Stage II LiDAR AE with {expected_ae}")
    autoencoder = build_lidar_autoencoder(**expected_ae).to(device)
    autoencoder.load_state_dict(saved_ae["model_state"])
    autoencoder.eval().requires_grad_(False)
    model = build_backbone(args.architecture, width=args.backbone_width,
                           spconv_levels=args.spconv_levels,
                           spconv_one_downsample=args.spconv_one_downsample,
                           radar_only=args.radar_only_features,
                           lidar_adapter=args.lidar_feature_adapter,
                           spconv_wide=args.spconv_wide,
                           spconv_initial_width=args.spconv_initial_width,
                           diffusion_channels=args.diffusion_channels,
                           point_offsets=args.point_offset_weight > 0).to(device)
    conditioner = None
    if args.faulty_lidar_encoder != "minkowski":
        fault_manifests = (None if args.reuse_pretrained_lidar else {
            split: sha256(args.faulty_root / split / "manifest.json") for split in ("train", "val")})
        conditioner = FrozenConditioning(
            radar_variant=args.radar_encoder,
            lidar_variant=args.faulty_lidar_encoder,
            radar_checkpoint=args.radar_checkpoint,
            lidar_checkpoint=args.faulty_lidar_checkpoint,
            device=device, shared_grid=shared_grid, fine_grid=fine_grid,
            lidar_presence_only=args.radar_only_features,
            expected_decoder_sha256=sha256(args.lidar_checkpoint),
            expected_fault_manifests=fault_manifests)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=0.01)
    alpha_bars = cosine_alpha_bars(device=device)
    identity = {"revision": REVISION, "grid": asdict(GRID),
                "configuration_id": args.configuration_id,
                "architecture": args.architecture,
                "backbone_width": args.backbone_width,
                "radar_encoder": args.radar_encoder,
                "faulty_lidar_encoder": args.faulty_lidar_encoder,
                "lidar_checkpoint_sha256": sha256(args.lidar_checkpoint),
                "radar_checkpoint_sha256": sha256(args.radar_checkpoint),
                "faulty_lidar_checkpoint_sha256": (
                    sha256(args.faulty_lidar_checkpoint)
                    if args.faulty_lidar_checkpoint else None),
                "radar_width": 768,
                "gate": (f"{args.min_distinct_radar_voxels} distinct radar voxels "
                         "within 1.6 m, partial-loss injector interior"),
                "latent_sites": "radar-gate stride-2 parents, independent of clean/faulty LiDAR",
                "training": {key: getattr(args, key) for key in (
                    "batch_size", "lr", "bce_weight", "latent_scale",
                    "rollout_steps", "gradient_steps", "validation_steps", "seed")},
                "manifests": {split: {name: sha256(root / split / "manifest.json")
                                      for name, root in (
                                          ("fixed", args.data_cache_root),
                                          ("support", args.support_cache_root),
                                          ("faulty", args.faulty_root),
                                          ("regions", args.fault_region_root),
                                          (("radar_features", args.radar_feature_root)
                                           if args.radar_encoder == "pointnet2" else
                                           ("filtered_radar", args.radar_cache_root)))}
                              for split in ("train", "val", "test")}}
    if args.reuse_pretrained_lidar:
        identity["pretrained_faulty_lidar"] = True
    if args.min_distinct_radar_voxels != 12:
        identity["min_distinct_radar_voxels"] = args.min_distinct_radar_voxels
        identity["radar_width"] = conditioner.radar_model.encoder_width
    if shared_grid:
        identity["radar_width"] = conditioner.radar_channels
    if args.spconv_levels != 4:
        identity["spconv_levels"] = args.spconv_levels
    if args.spconv_one_downsample:
        identity["spconv_one_downsample"] = True
    if args.radar_only_features:
        identity["radar_only_features"] = True
    if args.lidar_feature_adapter:
        identity["lidar_feature_adapter"] = True
    if args.spconv_wide:
        identity["spconv_wide"] = True
    if args.spconv_initial_width not in (None, 128):
        identity["spconv_initial_width"] = args.spconv_initial_width
    if fine_grid:
        identity["latent_sites"] = "radar-gate fine voxels, independent of clean/faulty LiDAR"
        identity["latent_channels"] = args.diffusion_channels or FINE_CHANNELS
    if args.diffusion_channels is not None:
        identity["diffusion_channels"] = args.diffusion_channels
    if fixed_in_gate:
        identity["training"]["fixed_in_gate_threshold"] = validation_threshold
    # Preserve compatibility with already-running fixed-LR checkpoints.
    if args.lr_halving_patience:
        identity["training"]["lr_halving_patience"] = args.lr_halving_patience
    if args.mse_weight != 1.0:
        identity["training"]["mse_weight"] = args.mse_weight
    if args.forward_timestep is not None:
        identity["training"]["forward_timestep"] = args.forward_timestep
    if args.mirror_yaw_augmentation:
        identity["training"]["geometric_augmentation"] = MIRROR_YAW_AUGMENTATION.to_dict()
    if args.prediction_type != "epsilon":
        identity["training"]["prediction_type"] = args.prediction_type
    if args.x0_clip != 2.0:
        identity["training"]["x0_clip"] = args.x0_clip
    if args.point_offset_weight:
        identity["training"]["point_offset_weight"] = args.point_offset_weight
    if ground_config:
        identity["training"]["radar_reconstruction"] = ground_config.checkpoint_config()
        identity["ground_target_manifests"] = {
            split: sha256(RadarGroundCache(args, split, ground_config).manifest_path)
            for split in ("train", "val", "test")
        }
    args.output_root.mkdir(parents=True, exist_ok=True)
    first, best = 1, -1.0
    evaluation_selection = None
    checkpoint = args.checkpoint if args.phase == "evaluate" else args.resume
    saved = None
    initialization = None
    if checkpoint is not None:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if args.expected_checkpoint_epoch is not None and saved["epoch"] != args.expected_checkpoint_epoch:
            parser.error(f"Expected epoch {args.expected_checkpoint_epoch}, "
                         f"found epoch {saved['epoch']} in {checkpoint}")
        expected = identity
        if args.benchmark_frames:
            batch_size = saved.get("identity", {}).get("training", {}).get("batch_size")
            expected = dict(identity, training=dict(identity["training"], batch_size=batch_size))
        if saved.get("identity") != expected:
            raise ValueError("Stage II checkpoint belongs to another experiment")
        model.load_state_dict(saved["model"])
        initialization = saved.get("initialization")
        best = float(saved["best_val_iou"])
        if args.phase == "train":
            optimizer.load_state_dict(saved["optimizer"])
            first = int(saved["epoch"]) + 1
        else:
            evaluation_selection = saved.get("iou_selection")
    elif args.phase == "evaluate":
        parser.error("Evaluation requires --checkpoint")
    elif (args.output_root / "last.ckpt").exists():
        parser.error("Existing checkpoint needs --resume or a new output directory")
    elif args.init_weights is not None:
        initialization = _initialize_weights(args.init_weights, model, identity,
                                             args.expected_checkpoint_epoch)
    if args.benchmark_frames:
        train_loader, _ = _build_loader(args, "train", limit=args.train_limit,
                                        batch_size=args.batch_size)
        result = _benchmark_training(train_loader, autoencoder, model, optimizer, alpha_bars,
                                     device, args, first, conditioner)
        (args.output_root / "benchmark.json").write_text(json.dumps(result, indent=2) + "\n")
        return
    early_stop = restore(saved if args.phase == "train" else None,
                         args.early_stop_patience if args.phase == "train" else 0)
    val_loader, n_val = _build_loader(args, "val", limit=args.val_limit,
                                      batch_size=args.batch_size)
    if args.validation_threshold_sweep:
        report = _evaluate(val_loader, autoencoder, model, alpha_bars, device, args,
                           threshold=None, split="val", conditioner=conditioner)
        report.update(checkpoint=str(checkpoint), checkpoint_epoch=int(saved["epoch"]))
        report_path = args.output_root / "validation_threshold_sweep.json"
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Epoch {saved['epoch']} | {report['frames']:,} validation frames | "
              f"faulty exact IoU={report['faulty_exact_iou']:.2%}", flush=True)
        for label in ("at_0p5", "best_in_gate", "best_full_scene"):
            result = report[label]
            print(f"{label} @{result['threshold']:.3f} | in-gate={result['in_gate_exact_iou']:.2%} "
                  f"| full-scene={result['full_scene_exact_iou']:.2%} "
                  f"({result['gain_pp']:+.2f} pp) | "
                  f"P/R={result['in_gate_precision']:.2%}/{result['in_gate_recall']:.2%}", flush=True)
        print(f"Report: {report_path}", flush=True)
        return
    if args.phase == "train":
        best_tuned = (_restore_tuned_checkpoints(args.output_root, identity, objectives)
                      if select_tuned else {})
        if select_tuned and saved is not None and len(best_tuned) < len(objectives):
            def score_existing(checkpoint):
                model.load_state_dict(checkpoint["model"])
                return _evaluate(val_loader, autoencoder, model, alpha_bars, device, args,
                                 threshold=0.5, split="val", conditioner=conditioner,
                                 include_bce=False, tune_iou=True)
            _seed_tuned_checkpoints(args.output_root, best_tuned, saved, identity, score_existing,
                                    include_legacy=not args.select_in_gate_iou_checkpoint)
            model.load_state_dict(saved["model"])
        if args.select_in_gate_iou_checkpoint:
            best = best_tuned.get("in_gate", {}).get("iou", -1.0)
        if fixed_in_gate:
            previous = _restore_tuned_checkpoints(args.output_root, identity, ("in_gate",))
            best = previous.get("in_gate", {}).get("iou", -1.0)
            print(f"Selecting by exact in-gate IoU at fixed threshold {validation_threshold:g}.",
                  flush=True)
        train_loader, n_train = _build_loader(args, "train", limit=args.train_limit,
                                              batch_size=args.batch_size)
        latent_layout = (f"stride-1 latent, {model.diffusion_channels} channels; " if fine_grid else "")
        if shared_grid:
            downsamples = len(model.widths) - 1 - int(args.spconv_one_downsample)
            latent_layout += (f"SpConv widths {'/'.join(map(str, model.widths))}; "
                              f"spatial downsampling stages {downsamples}; ")
        print(f"Stage II {args.architecture}: {sum(p.numel() for p in model.parameters()):,} "
              f"trainable parameters; {n_train} train / {n_val} val frames; "
              f"frozen LiDAR decoder; {latent_layout}"
              f"radar conditioning width {conditioner.radar_channels if conditioner else 768}; "
              f"{args.rollout_steps} denoising steps ({args.gradient_steps} with gradients), "
              f"{args.validation_steps} evaluation steps; prediction target {args.prediction_type}; "
              f"latent divisor {args.latent_scale:g}; rollout x0 clamp ±{args.x0_clip:g}; "
              f"loss = {args.mse_weight:g} * MSE + {args.bce_weight:g} * BCE" +
              (f" + {args.point_offset_weight:g} * point offset" if args.point_offset_weight else ""),
              flush=True)
        if ground_config:
            print(f"Radar ground removal={ground_config.remove_ground_from_target} | "
                  f"extra ground penalty weight={ground_weight:g}", flush=True)
        if args.forward_timestep is not None:
            print(f"Fixed forward-noising timestep t={args.forward_timestep} for train/validation MSE.", flush=True)
        if args.mirror_yaw_augmentation:
            print("Train geometry augmentation: 50% left-right mirroring | uniform yaw ±5 degrees", flush=True)
        for epoch in range(first, args.epochs + 1):
            if not args.metrics_only_validation and early_stop["stopped"]:
                print(message(early_stop), flush=True)
                break
            started = time.perf_counter()
            train_lr = optimizer.param_groups[0]["lr"]
            torch.cuda.reset_peak_memory_stats(device)
            if args.mirror_yaw_augmentation:
                train_loader.dataset.set_epoch(epoch)
            train = _epoch(train_loader, autoencoder, model, optimizer,
                           alpha_bars, device, args, epoch, label="train",
                           conditioner=conditioner)
            val = {}
            lr_halved = False
            metrics_due = select_tuned or fixed_in_gate or epoch % args.reconstruction_val_every == 0
            if not args.metrics_only_validation:
                val = _epoch(val_loader, autoencoder, model, None,
                             alpha_bars, device, args, epoch, label="val",
                             conditioner=conditioner)
                early_stop = advance(early_stop, val[mse_key], epoch)
                lr_halved = halve_lr_on_plateau(
                    optimizer, early_stop, args.lr_halving_patience)
                metrics_due = metrics_due or epoch in (1, args.epochs)
            full = None
            if metrics_due or args.validation_bce_every_epoch:
                occupancy = _evaluate(val_loader, autoencoder, model, alpha_bars,
                                      device, args, threshold=validation_threshold, split="val",
                                      conditioner=conditioner, loss_only=not metrics_due,
                                      include_bce=not args.metrics_only_validation,
                                      tune_iou=select_tuned)
                if not args.metrics_only_validation:
                    val.update({key: value for key, value in occupancy.items() if key.startswith("validation_")})
                    val["validation_total_loss"] = (args.mse_weight * val[mse_key] +
                                                    args.bce_weight * val["validation_generated_bce"] +
                                                    args.point_offset_weight *
                                                    val.get("validation_point_offset_loss", 0.0) +
                                                    ground_weight * val.get("validation_ground_suppression_loss", 0.0))
                if metrics_due:
                    full = occupancy
            if full is not None:
                if args.select_in_gate_iou_checkpoint:
                    current = full["tuned"]["in_gate"]["missing_cell_additions"]["iou"]
                elif fixed_in_gate:
                    current = full["missing_cell_additions"]["iou"]
                else:
                    current = (full["missing_cell_additions"]["iou_0p2m"]
                               if args.configuration_id is not None else
                               full["full_scene"]["completed"]["iou"])
                improved = current > best
                best = max(best, current)
            else:
                improved = False
            record = {"epoch": epoch, "train": train, "val": val,
                      "reconstruction": full, "best_full_exact_iou": best,
                      "train_lr": train_lr,
                      "next_lr": optimizer.param_groups[0]["lr"],
                      "lr_halved": lr_halved,
                      "early_stop": early_stop,
                      "epoch_seconds": time.perf_counter() - started,
                      "peak_cuda_gib": (torch.cuda.max_memory_allocated(device) /
                                        1024 ** 3),
                      "trainable_parameters": sum(p.numel() for p in model.parameters())}
            if fixed_in_gate:
                del record["best_full_exact_iou"]
                record["best_fixed_in_gate_iou"] = best
            if args.train_microbatch_size is not None:
                record["train_microbatch_size"] = args.train_microbatch_size
            payload = {"identity": identity, "epoch": epoch,
                       "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                       "best_val_iou": best, "early_stop": early_stop}
            if initialization is not None:
                payload["initialization"] = initialization
            if select_tuned:
                _consider_tuned_checkpoints(args.output_root, best_tuned, payload, full["tuned"])
                record["best_tuned_iou"] = best_tuned
            with (args.output_root / "history.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record) + "\n")
            if improved and fixed_in_gate:
                selection = {"objective": "in_gate", "epoch": epoch,
                             "threshold": validation_threshold, "iou": best, "gain": best,
                             "threshold_policy": "fixed"}
                _atomic_save(args.output_root / TUNED_CHECKPOINTS["in_gate"],
                             dict(payload, iou_selection=selection))
                print(f"  New best in-gate checkpoint, epoch {epoch} | "
                      f"IoU={best:.2%} @{validation_threshold:g}", flush=True)
            elif improved and not args.select_in_gate_iou_checkpoint:
                _atomic_save(args.output_root / "best_iou.ckpt", payload)
            _atomic_save(args.output_root / "last.ckpt", payload)
            text = (f"Epoch {epoch:03d} | train loss={train['total_loss']:.5f} "
                    f"{mse_label}={train[mse_key]:.5f} bce={train['generated_bce']:.5f}")
            if "point_offset_loss" in train:
                text += f" offset={train['point_offset_loss']:.5f}"
            if "ground_suppression_loss" in train:
                text += f" ground={train['ground_suppression_loss']:.5f}"
            if val:
                validation = f"val {mse_label}={val[mse_key]:.5f}"
                if "validation_generated_bce" in val:
                    validation = (f"val loss={val['validation_total_loss']:.5f} {mse_label}={val[mse_key]:.5f} "
                                  f"bce={val['validation_generated_bce']:.5f}")
                if "validation_point_offset_loss" in val:
                    validation += f" offset={val['validation_point_offset_loss']:.5f}"
                if "validation_ground_suppression_loss" in val:
                    validation += f" ground={val['validation_ground_suppression_loss']:.5f}"
                text += f" | {validation}"
            text += f" | lr={train_lr:.2e} | {record['epoch_seconds']:.1f}s"
            if lr_halved:
                text += f" next_lr={optimizer.param_groups[0]['lr']:.2e}"
            print(text, flush=True)
            if "validation_generated_bce" in val:
                parts = []
                for label in ("occupied", "empty"):
                    loss = val[f"validation_{label}_bce"]
                    count = val[f"validation_{label}_voxels"]
                    if loss is not None:
                        parts.append(f"{label}={loss:.5f} ({count:,} voxels)")
                print(f"  Validation BCE on {val['validation_frames']:,} frames | "
                      + " | ".join(parts), flush=True)
            if full is not None and args.exact_in_gate_only:
                missing = full["missing_cell_additions"]
                print(f"  Radar in-gate @{full['threshold']:g} | exact IoU={missing['iou']:.2%} "
                      f"| scored {missing['frames']:,}/{n_val:,} frames", flush=True)
            elif full is not None:
                if "radar_ground" in full:
                    for label, report in (("fixed", full), *full.get("tuned", {}).items()):
                        radar_report = report["radar_ground"]
                        regions = " ".join(
                            f"{name}={value:.2%}" if value is not None else f"{name}=n/a"
                            for name, value in radar_report["region_ious"].items())
                        print(f"  Radar {label} @{report['threshold']:.9g} | non-ground "
                              f"IoU={radar_report['non_ground_iou']:.2%} "
                              f"P/R={radar_report['non_ground_precision']:.2%}/"
                              f"{radar_report['non_ground_recall']:.2%} "
                              f"F1={radar_report['non_ground_f1']:.2%} | "
                              f"ground FP={radar_report['ground_only_false_positives']:,}/"
                              f"{radar_report['ground_only_candidate_voxels']:,} "
                              f"({radar_report['ground_only_false_positive_rate']:.2%}) "
                              f"leakage={radar_report['ground_leakage_rate']:.2%} | "
                              f"predicted={radar_report['predicted_occupied_voxels']:,} "
                              f"coverage={radar_report['non_ground_candidate_coverage']:.2%} | {regions}",
                              flush=True)
                if full.get("validation_point_offset_voxels"):
                    print(f"  Mean centroid error on {full['validation_point_offset_voxels']:,} "
                          "true missing in-gate voxels | "
                          f"voxel center={full['validation_voxel_center_error_m']:.4f} m | "
                          f"learned={full['validation_centroid_error_m']:.4f} m", flush=True)
                scene = full["full_scene"]
                missing = full["missing_cell_additions"]
                false_additions = missing["predicted"] - missing["exact_tp"]
                print(f"  Radar in-gate @{full['threshold']:g} | exact IoU={missing['iou']:.2%} "
                      f"IoU@0.2m={missing['iou_0p2m']:.2%} "
                      f"P/R={missing['precision']:.2%}/{missing['recall']:.2%} "
                      f"P/R@0.2m={missing['precision_0p2m']:.2%}/{missing['recall_0p2m']:.2%} "
                      f"false additions={false_additions:,}", flush=True)
                print(f"  Scored {missing['frames']:,}/{n_val:,} frames | "
                      f"full exact IoU={scene['faulty']['iou']:.2%}->{scene['completed']['iou']:.2%} "
                      f"full IoU@0.2m={scene['faulty']['iou_0p2m']:.2%}->"
                      f"{scene['completed']['iou_0p2m']:.2%} | peak GPU={record['peak_cuda_gib']:.2f} GiB", flush=True)
                for objective, report in full.get("tuned", {}).items():
                    scene = report["full_scene"]
                    missing = report["missing_cell_additions"]
                    print(f"  Tuned {objective.replace('_', ' ')} @{report['threshold']:.9g} | "
                          f"in-gate IoU={missing['iou']:.2%}/{missing['iou_0p2m']:.2%} "
                          f"P/R={missing['precision']:.2%}/{missing['recall']:.2%} "
                          f"P/R@0.2m={missing['precision_0p2m']:.2%}/{missing['recall_0p2m']:.2%} "
                          f"false additions={missing['predicted'] - missing['exact_tp']:,} | "
                          f"full-scene IoU={scene['completed']['iou']:.2%}/{scene['completed']['iou_0p2m']:.2%} "
                          f"gain={100 * scene['improvement']['iou']:+.2f} pp", flush=True)
            if not args.metrics_only_validation and early_stop["stopped"]:
                print(message(early_stop), flush=True)
                break
        for objective, selection in best_tuned.items():
            path = args.output_root / TUNED_CHECKPOINTS[objective]
            print(f"Best {objective.replace('_', ' ')}: {path} (epoch {selection['epoch']}, "
                  f"threshold {selection['threshold']:.9g})", flush=True)
        if fixed_in_gate:
            checkpoint = args.output_root / TUNED_CHECKPOINTS["in_gate"]
        else:
            checkpoint = args.output_root / (TUNED_CHECKPOINTS[objectives[0]] if best_tuned else "best_iou.ckpt")
        if args.metrics_only_validation:
            if not best_tuned and checkpoint.is_file():
                print(f"Best checkpoint: {checkpoint}", flush=True)
            return
        if not checkpoint.is_file():
            raise RuntimeError("Training did not produce a best IoU checkpoint")
        print(f"Best checkpoint: {checkpoint}", flush=True)
        selected_model = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(selected_model["model"])
        evaluation_selection = selected_model.get("iou_selection")
        if args.skip_final_evaluation:
            print("Smoke training and fixed validation completed.", flush=True)
            return
    if fixed_in_gate:
        selected = validation_threshold
        selection_metric = "validation_in_gate_exact_iou_at_fixed_threshold"
        print(f"Evaluating at fixed threshold {selected:g}.", flush=True)
    elif evaluation_selection is not None:
        selected = evaluation_selection["threshold"]
        objective = evaluation_selection["objective"]
        selection_metric = ("validation_in_gate_exact_iou" if objective == "in_gate"
                            else "validation_full_scene_exact_iou_gain")
        sweep = {"threshold": selected, "selection_metric": selection_metric}
        print(f"Evaluating at the saved selection threshold {selected:.9g}.", flush=True)
    else:
        print("Selecting threshold once on validation calibration frames.", flush=True)
        sweep = _evaluate(val_loader, autoencoder, model, alpha_bars, device,
                          args, threshold=None, split="val", conditioner=conditioner)
        # Architecture-matrix primary comparisons use the same fixed threshold.
        selected = 0.5 if args.configuration_id is not None else sweep["threshold"]
        selection_metric = ("validation_missing_cell_iou_0p2m_at_0p5"
                            if args.configuration_id is not None else "validation_full_exact_iou_at_0p5")
    if not fixed_in_gate:
        (args.output_root / "threshold_sweep.json").write_text(
            json.dumps(sweep, indent=2) + "\n", encoding="utf-8")
    reports = {"checkpoint": str(checkpoint),
               "checkpoint_epoch": int(torch.load(
                   checkpoint, map_location="cpu", weights_only=False)["epoch"]),
               "checkpoint_sha256": sha256(checkpoint),
               "prediction_type": args.prediction_type,
               "primary_threshold": selected,
               "checkpoint_selection_metric": selection_metric}
    if initialization is not None:
        reports["initialization"] = initialization
    if fixed_in_gate:
        reports["threshold_policy"] = "fixed"
    else:
        reports["threshold_sweep"] = sweep
    for split in ("val", "test"):
        loader = val_loader if split == "val" else _build_loader(
            args, "test", limit=None, batch_size=args.batch_size)[0]
        reports[split] = _evaluate(loader, autoencoder, model, alpha_bars,
                                   device, args, threshold=selected, split=split,
                                   conditioner=conditioner,
                                   compute_chamfer=not args.exact_in_gate_only,
                                   include_bce=not args.exact_in_gate_only)
        missing = reports[split]["missing_cell_additions"]
        if args.exact_in_gate_only:
            print(f"{split}: exact in-gate IoU {missing['iou']:.2%} "
                  f"on {missing['frames']:,} frames", flush=True)
        else:
            scene = reports[split]["full_scene"]
            print(f"{split}: full exact IoU {scene['faulty']['iou']:.2%} -> "
                  f"{scene['completed']['iou']:.2%}; missing exact IoU {missing['iou']:.2%}", flush=True)
    report_path = args.output_root / "selected_val_test.json"
    report_path.write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
    print(f"Report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
