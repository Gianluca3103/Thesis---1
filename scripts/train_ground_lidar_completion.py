"""Train and evaluate the LiDAR-only ground branch on cached partial loss."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from models.radar_lidar_crossmodal_v1.fixed_frame_cache import VERSION as FIXED_VERSION
from models.radar_lidar_stage2.eligible_occupancy_metrics import occupancy_counts
from models.radar_lidar_stage2.fault_data import load_faulty
from models.radar_lidar_stage2.fault_region import FaultRegionCache, cache_identity
from models.radar_lidar_stage2.ground_range_diffusion import (
    alpha_schedule, build_ground_model, diffusion_losses, reconstruct)
from models.radar_lidar_stage2.ground_range_geometry import (
    RangeView, added_points, ground_condition, ground_targets, scored_added_points, voxel_keys)
from models.radar_lidar_stage2.ground_spconv_diffusion import GroundSpConvUNet, ground_voxel_inputs
from models.radar_lidar_stage2.mild_fault_data import PARTIAL_ONLY_TYPES, PARTIAL_ONLY_VERSION
from scripts.validation_early_stop import advance, halve_lr_on_plateau, restore


VERSION = "ground_lidar_ransac_range_diffusion_v1"


class GroundFrames(Dataset):
    def __init__(self, args, split: str, view: RangeView, limit: int | None):
        fixed = args.data_cache_root / split / "manifest.json"
        faulty = args.faulty_root / split / "manifest.json"
        fixed_manifest = json.loads(fixed.read_text(encoding="utf-8"))
        fault_manifest = json.loads(faulty.read_text(encoding="utf-8"))
        ids = fixed_manifest["frame_ids"]
        fixed_hash = hashlib.sha256(fixed.read_bytes()).hexdigest()
        faults = fault_manifest["frame_faults"]
        if (not ids or len(ids) != len(set(ids)) or
                not all(isinstance(frame, str) and frame.isdigit() for frame in ids) or
                fixed_manifest.get("version") != FIXED_VERSION or
                fixed_manifest.get("split") != split or fault_manifest.get("split") != split or
                fault_manifest.get("version") != PARTIAL_ONLY_VERSION or
                fault_manifest["frame_ids"] != ids or set(faults) != set(ids) or
                set(faults.values()) - set(PARTIAL_ONLY_TYPES) or
                fault_manifest["source_manifest_sha256"] != fixed_hash):
            raise ValueError(f"{split} must contain matching fixed frames and partial-loss faults")
        self.regions = FaultRegionCache(args.fault_region_root / split,
                                        cache_identity(split, ids, faulty, fixed))
        if self.regions.regions is None:
            raise FileNotFoundError(f"Missing injector footprints for {split}")
        self.identity = {"fixed": fixed_hash,
                         "fault": hashlib.sha256(faulty.read_bytes()).hexdigest(),
                         "regions": hashlib.sha256(self.regions.regions_path.read_bytes()).hexdigest(),
                         "limit": limit}
        self.fixed = fixed.parent / "clean_lidar"
        self.faulty, self.faults, self.split = args.faulty_root, faults, split
        self.ids, self.view, self.seed = ids[:limit], view, args.seed
        self.directions = view.directions()

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        return self.load_frame(index)

    def read_scans(self, index):
        frame_id = self.ids[index]
        region = self.regions.get(frame_id)
        if region["fault_type"] != self.faults[frame_id]:
            raise ValueError(f"Fault type differs for {self.split}/{frame_id}")
        faulty = load_faulty(self.faulty, self.split, frame_id).numpy()
        payload = torch.load(self.fixed / f"{frame_id}.pt", map_location="cpu", weights_only=True)
        points = payload.get("points")
        if (payload.get("version") != FIXED_VERSION or payload.get("frame_id") != frame_id or
                not isinstance(points, torch.Tensor) or points.ndim != 2 or points.shape[1] != 4):
            raise ValueError(f"Invalid fixed LiDAR frame {self.split}/{frame_id}")
        clean = points[:, :3].float().numpy()
        return frame_id, region, faulty, clean

    def load_frame(self, index, *, audit=None):
        frame_id, region, faulty, clean = self.read_scans(index)
        rng_seed = self.seed + int(frame_id)
        data = ground_condition(faulty, region, self.view, self.directions, seed=rng_seed)
        targets = ground_targets(clean, faulty, region, self.view, self.directions,
                                 data, seed=rng_seed, audit=audit)
        return {**data, **targets, "faulty": faulty, "region": region,
                "fault_type": self.faults[frame_id], "frame_id": frame_id}


def _rows(rows: list[dict]) -> list[dict]:
    return rows


def _stack(rows, name, device, *, channel=False):
    value = torch.from_numpy(np.stack([row[name] for row in rows])).to(device)
    return value[:, None] if channel else value


def _occupancy(points: np.ndarray) -> torch.Tensor:
    xyz = voxel_keys(points)
    return torch.from_numpy(np.column_stack((np.zeros(len(xyz), dtype=np.int64),
                                             xyz[:, ::-1])))


def _summary(counts: dict) -> dict:
    predicted, target = counts["predicted"], counts["eligible_target"]
    exact, near = counts["exact_tp"], counts["tolerant_tp_0p2m"]
    return {**counts, "exact_iou": exact / max(predicted + target - exact, 1),
            "iou_0p2m": near / max(predicted + target - near, 1),
            "precision": exact / max(predicted, 1), "recall": exact / max(target, 1),
            "false_additions": predicted - exact}


def sample_added_ground(model, rows: list[dict], view: RangeView, directions: np.ndarray,
                        condition: torch.Tensor, candidate: torch.Tensor,
                        schedule: torch.Tensor, *, steps: int, threshold: float,
                        seed: int) -> list[np.ndarray]:
    """Run the same target-free ground reconstruction in validation and fusion."""
    return [xyz for xyz, _ in sample_ground_candidates(
        model, rows, view, directions, condition, candidate, schedule,
        steps=steps, threshold=threshold, seed=seed)]


def sample_ground_candidates(model, rows, view, directions, condition, candidate, schedule,
                             *, steps, threshold, seed):
    outputs = [(np.empty((0, 3), dtype=np.float32), np.empty(0, dtype=np.float32))
               for _ in rows]
    selected = [index for index, row in enumerate(rows) if row["candidate"].any()]
    if not selected:
        return outputs
    device = condition.device
    initial_noise = torch.stack([
        torch.randn(candidate[index].shape, device=device,
                    generator=torch.Generator(device=device).manual_seed(
                        seed + int(rows[index]["frame_id"])))
        for index in selected])
    condition, candidate = condition[selected], candidate[selected]
    spatial = (ground_voxel_inputs([rows[index] for index in selected], condition,
                                   candidate, view, directions)
               if isinstance(model, GroundSpConvUNet) else None)
    corrections, scores, offsets = reconstruct(model, condition, candidate, schedule,
                                               steps=steps, initial_noise=initial_noise,
                                               spatial=spatial)
    corrections = corrections[:, 0].cpu().numpy()
    scores = scores[:, 0].cpu().numpy()
    offsets = offsets.permute(0, 2, 3, 1).cpu().numpy()
    for index, correction, score, offset in zip(selected, corrections, scores, offsets):
        row = rows[index]
        ranges = row["prior"] + view.residual_scale * correction
        outputs[index] = scored_added_points(
            ranges, offset, score, row["candidate"] & (score >= threshold),
            directions, row["faulty"], row["region"])
    return outputs


def run_epoch(model, loader, args, device, schedule, epoch, *, optimizer=None,
              sample: bool = False):
    training = optimizer is not None
    model.train(training)
    totals = dict.fromkeys(("mse", "bce", "offset", "loss"), 0.0)
    counts = {name: {branch: dict.fromkeys(
        ("predicted", "eligible_target", "exact_tp", "tolerant_tp_0p2m"), 0)
        for branch in ("ransac", "diffusion")} for name in ("all", *PARTIAL_ONLY_TYPES)}
    example_count = frame_count = labelled = supervised_voxels = reference_voxels = 0
    prior_covered = 0
    validation_rng = torch.Generator(device=device).manual_seed(args.seed)
    desc = f"Ground LiDAR {'train' if training else 'val'} {epoch:03d}"
    view = loader.dataset.view
    directions = loader.dataset.directions
    for rows in tqdm(loader, desc=desc, unit="batch"):
        frame_count += len(rows)
        condition = _stack(rows, "condition", device)
        candidate = _stack(rows, "candidate", device, channel=True)
        usable = [index for index, row in enumerate(rows)
                  if row["labelled"] and row["candidate"].any()]
        if usable:
            with torch.set_grad_enabled(training):
                loss_condition, loss_candidate = condition[usable], candidate[usable]
                spatial = (ground_voxel_inputs([rows[index] for index in usable], loss_condition,
                                               loss_candidate, view, directions)
                           if isinstance(model, GroundSpConvUNet) else None)
                loss = diffusion_losses(
                    model, loss_condition, loss_candidate,
                    _stack(rows, "residual", device, channel=True)[usable],
                    _stack(rows, "positive", device, channel=True)[usable],
                    _stack(rows, "offset", device)[usable], schedule,
                    mse_weight=args.mse_weight, bce_weight=args.bce_weight,
                    offset_weight=args.offset_weight,
                    generator=None if training else validation_rng, spatial=spatial)
                if training:
                    optimizer.zero_grad(set_to_none=True)
                    loss["loss"].backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                    optimizer.step()
            example_count += len(usable)
            for name, value in loss.items():
                totals[name] += float(value.detach()) * len(usable)

        if not sample:
            continue
        generated_points = sample_added_ground(
            model, rows, view, directions, condition, candidate, schedule,
            steps=args.steps, threshold=args.threshold, seed=args.seed)
        for index, row in enumerate(rows):
            if not row["labelled"]:
                continue
            labelled += 1
            prior_covered += int(row["candidate"].any())
            supervised_voxels += int(row["positive"].sum())
            target = _occupancy(row["reference"])
            reference_voxels += len(target)
            empty_offset = np.zeros_like(directions)
            baseline = added_points(row["prior"], empty_offset, row["prior"],
                                    row["candidate"], directions, row["faulty"], row["region"])
            generated = generated_points[index]
            for branch, additions in (("ransac", baseline), ("diffusion", generated)):
                metrics = occupancy_counts(_occupancy(additions), target)
                for group in ("all", row["fault_type"]):
                    for name, value in metrics.items():
                        counts[group][branch][name] += value

    if not example_count:
        raise RuntimeError(f"No supported labelled ground frames for {desc}")
    result = {name: value / example_count for name, value in totals.items()}
    result.update(frames=frame_count, loss_frames=example_count)
    if sample:
        result.update(
            scored_frames=labelled, frames_with_candidates=prior_covered,
            missing_reference_voxels=reference_voxels,
            trainable_target_voxels=supervised_voxels,
            reconstruction={name: {branch: _summary(record)
                                   for branch, record in group.items()}
                            for name, group in counts.items()})
    return result


def _save(path: Path, payload: dict):
    partial = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, partial)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data-cache-root", "faulty-root", "fault-region-root", "output-root"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=75)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--backbone", choices=("dense", "spconv"), default="dense")
    parser.add_argument("--spconv-levels", type=int, choices=(3, 4), default=4,
                        help="Use 64/128/256 channels with 3 levels or add a fourth 256-channel level")
    parser.add_argument("--width", type=int, help="Defaults to 24 for dense or 64 for SpConv")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--mse-weight", type=float, default=1.0)
    parser.add_argument("--bce-weight", type=float, default=1.0)
    parser.add_argument("--offset-weight", type=float, default=1.0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--reconstruction-every", type=int, default=5)
    parser.add_argument("--early-stop-patience", type=int, default=15)
    parser.add_argument("--lr-halving-patience", type=int, default=5)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--val-limit", type=int)
    parser.add_argument("--seed", type=int, default=3103)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.spconv_levels != 4 and args.backbone != "spconv":
        parser.error("--spconv-levels 3 requires the ground SpConv backbone")
    if args.width is None:
        args.width = GroundSpConvUNet.base_width if args.backbone == "spconv" else 24
    loss_weights = (args.mse_weight, args.bce_weight, args.offset_weight)
    if (min(args.epochs, args.batch_size, args.reconstruction_every) < 1 or
            min(args.workers, args.early_stop_patience, args.lr_halving_patience) < 0 or
            not 2 <= args.steps <= 1000 or not 0 < args.threshold < 1 or
            not np.isfinite((args.lr, *loss_weights)).all() or args.lr <= 0 or
            min(loss_weights) < 0 or not any(loss_weights) or
            any(limit is not None and limit < 1 for limit in (args.train_limit, args.val_limit))):
        parser.error("Invalid training or validation configuration")
    device = torch.device(args.device)
    if args.backbone == "spconv" and (device.type != "cuda" or not torch.cuda.is_available()):
        parser.error("Ground SpConv training requires CUDA")
    torch.manual_seed(args.seed)
    view = RangeView()
    train = GroundFrames(args, "train", view, args.train_limit)
    val = GroundFrames(args, "val", view, args.val_limit)
    configuration = {key: value for key, value in vars(args).items()
                     if not isinstance(value, Path) and key not in ("epochs", "resume", "workers")}
    if args.backbone == "dense":
        del configuration["backbone"]
    if args.spconv_levels == 4:
        del configuration["spconv_levels"]
    if args.mse_weight == 1.0:
        del configuration["mse_weight"]
    identity = {"version": VERSION, "train": train.identity, "val": val.identity,
                "view": asdict(view), "configuration": configuration}
    out = args.output_root
    out.mkdir(parents=True, exist_ok=True)
    last = out / "last.ckpt"
    if last.exists() and not args.resume:
        parser.error(f"{last} exists. Use --resume or choose a fresh output directory.")
    if args.resume and not last.is_file():
        parser.error(f"No checkpoint to resume at {last}")
    saved = torch.load(last, map_location="cpu", weights_only=True) if args.resume else None
    if saved is not None and saved.get("identity") != identity:
        parser.error("Checkpoint and requested run do not match")
    model = build_ground_model(args.backbone, args.width, spconv_levels=args.spconv_levels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    state = restore(saved, args.early_stop_patience)
    start = 1
    best_iou = -1.0
    if saved is not None:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        start = saved["epoch"] + 1
        best_iou = saved["best_iou"]
        if state["stopped"] or start > args.epochs:
            print(f"Run already finished at epoch {saved['epoch']}.", flush=True)
            return
    schedule = alpha_schedule(device)

    def loader(dataset, shuffle=False):
        return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle,
                          num_workers=args.workers, persistent_workers=args.workers > 0,
                          collate_fn=_rows)

    train_loader, val_loader = loader(train, True), loader(val)
    widths = f" {'/'.join(map(str, model.backbone.widths))}" if args.backbone == "spconv" else ""
    print(f"Ground LiDAR {len(train)} train / {len(val)} val | {args.backbone} U-Net{widths} | "
          f"{sum(parameter.numel() for parameter in model.parameters()):,} trainable parameters | "
          f"MSE weight {args.mse_weight:g} | BCE weight {args.bce_weight:g} | "
          f"Offset weight {args.offset_weight:g}", flush=True)
    for epoch in range(start, args.epochs + 1):
        trained = run_epoch(model, train_loader, args, device, schedule, epoch,
                            optimizer=optimizer)
        sample = epoch == 1 or epoch == args.epochs or epoch % args.reconstruction_every == 0
        checked = run_epoch(model, val_loader, args, device, schedule, epoch, sample=sample)
        state = advance(state, checked["loss"], epoch)
        halve_lr_on_plateau(optimizer, state, args.lr_halving_patience)
        metrics = {"epoch": epoch, "train": trained, "val": checked,
                   "lr": optimizer.param_groups[0]["lr"]}
        score = checked["reconstruction"]["all"]["diffusion"]["iou_0p2m"] if sample else -1
        improved = score > best_iou
        best_iou = max(score, best_iou)
        payload = {"identity": identity, "epoch": epoch, "model": model.state_dict(),
                   "optimizer": optimizer.state_dict(), "early_stop": state,
                   "best_iou": best_iou, "metrics": metrics}
        if improved:
            _save(out / "best_iou.ckpt", payload)
        if state["best_epoch"] == epoch:
            _save(out / "best_loss.ckpt", payload)
        _save(last, payload)
        with (out / "history.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(metrics) + "\n")
        print(f"Epoch {epoch:03d} | " + " | ".join(
            f"{split} " + " ".join(f"{key}={value[key]:.5f}" for key in
                                    ("loss", "mse", "bce", "offset"))
            for split, value in (("train", trained), ("val", checked))), flush=True)
        if sample:
            for branch, result in checked["reconstruction"]["all"].items():
                print(f"  {branch}: exact IoU={result['exact_iou']:.2%} "
                      f"IoU@0.2m={result['iou_0p2m']:.2%} "
                      f"P/R={result['precision']:.2%}/{result['recall']:.2%} "
                      f"false additions={result['false_additions']:,}", flush=True)
            print(f"  Scored {checked['scored_frames']}/{checked['frames']} frames, "
                  f"trainable targets={checked['trainable_target_voxels']:,}/"
                  f"{checked['missing_reference_voxels']:,} reference voxels", flush=True)
        if state["stopped"]:
            print(f"Validation loss stopped improving at epoch {epoch}", flush=True)
            break


if __name__ == "__main__":
    main()
