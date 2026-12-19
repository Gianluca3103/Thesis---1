"""Compare LiDAR PointNet++ and VoxelNet encoders with one frozen decoder."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import random

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from scripts.validation_early_stop import advance, message, restore

from models.lidar_encoder_ablation import LidarLatentEncoder
from models.lidar_minkowski_ae import (
    FineVoxelAutoencoder, build_lidar_autoencoder, _inside, _keys, _targets_at,
)
from models.lidar_minkowski_ae_data import CleanVoxelFrames
from models.lidar_faulty_ae_data import FaultyVoxelFrames
from models.radar_lidar_stage2.completion_eval import overlap_counts, rates, voxel_centers
from models.radar_lidar_stage2.fine_grid_latent import FineVoxelLatent
from models.radar_lidar_stage2.minkowski_completion import decode_codes, gather_codes
from models.radar_lidar_stage2.sparse_geometry import GRID


VERSION = "lidar_encoder_clean_to_clean_v2"
THRESHOLDS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _bxyz(cells: torch.Tensor, device: torch.device) -> torch.Tensor:
    cells = cells.to(device=device, dtype=torch.int32)
    return torch.cat((torch.zeros((len(cells), 1), dtype=torch.int32,
                                  device=device), cells), 1)


def _set_counts(predicted: torch.Tensor, target: torch.Tensor) -> dict[str, int]:
    p = torch.unique(_keys(predicted[_inside(predicted)]))
    t = torch.unique(_keys(target))
    return {"tp": int(torch.isin(p, t).sum()),
            "predicted": len(p), "target": len(t)}


def _iou(counts: dict[str, int]) -> float:
    union = counts["predicted"] + counts["target"] - counts["tp"]
    return counts["tp"] / union if union else 1.0


def _merge_counts(total: dict, row: dict) -> None:
    for name, value in row.items():
        total[name] = total.get(name, 0) + value


def _predict(model, teacher, clean: torch.Tensor, *, distill_weight: float):
    parents, codes = model(clean)
    # Reconstruct the occupied input, which can be clean or faulty.
    if isinstance(teacher, FineVoxelAutoencoder):
        decoded = teacher.decode(FineVoxelLatent(parents, codes))
    else:
        decoded = decode_codes(teacher, parents, codes)
    with torch.no_grad():
        clean_latent = teacher.encode(clean)
        clean_codes, found = gather_codes(clean_latent.C, clean_latent.F, parents)
        if not bool(found.all()):
            raise RuntimeError("Clean parent site absent from teacher latent")
    valid = _inside(decoded.coordinates)
    labels = _targets_at(decoded.coordinates, clean, 1)
    bce = F.binary_cross_entropy_with_logits(decoded.logits[valid],
                                             labels[valid].float())
    distill = F.smooth_l1_loss(codes, clean_codes)
    return decoded, labels, bce, distill, bce + distill_weight * distill


def _one_frame(model, teacher, row: dict, device: torch.device, *, distill_weight: float,
               optimizer=None, threshold: float = 0.5, detailed: bool = False) -> dict:
    cells = row["cells"][0].int().cpu()
    frame_id = row["frame_id"][0]
    clean = _bxyz(cells, device)
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    decoded, labels, bce, distill, loss = _predict(
        model, teacher, clean, distill_weight=distill_weight)
    if not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite encoder loss on {frame_id}")
    if optimizer is not None:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    with torch.no_grad():
        predicted = decoded.coordinates[
            _inside(decoded.coordinates) &
            (decoded.logits >= math.log(threshold / (1 - threshold)))]
        result = {"frame_id": frame_id, "loss": float(loss),
                  "bce": float(bce), "latent_loss": float(distill),
                  "input_cells": len(clean), "target_cells": len(clean),
                  "candidate_target": int(labels.sum()),
                  "decoded": _set_counts(predicted, clean)}
        if detailed:
            pred_np = predicted[:, 1:].cpu().numpy()[:, ::-1]
            true_np = clean[:, 1:].cpu().numpy()[:, ::-1]
            match = overlap_counts(pred_np, true_np)
            result["tolerant"] = {**match, **rates(match)}
            if not len(predicted):
                result["chamfer_squared_m2"] = None
            else:
                pred_xyz = voxel_centers(pred_np)
                target_xyz = voxel_centers(true_np)
                left = cKDTree(pred_xyz).query(target_xyz, workers=1)[0]
                right = cKDTree(target_xyz).query(pred_xyz, workers=1)[0]
                result["chamfer_squared_m2"] = float(
                    np.square(left).mean() + np.square(right).mean())
    return result


def _run(model, teacher, data, device, args, *, split: str, epoch: int,
         optimizer=None, threshold: float = 0.5,
         detailed: bool = False) -> dict:
    model.train(optimizer is not None)
    teacher.eval()
    loader = DataLoader(data, batch_size=1, shuffle=optimizer is not None,
                        num_workers=args.workers, pin_memory=True,
                        persistent_workers=args.workers > 0)
    totals = {"tp": 0, "predicted": 0, "target": 0}
    count = input_cells = target_cells = reachable = 0
    losses = {name: 0.0 for name in ("loss", "bce", "latent_loss")}
    chamfer_sum = 0.0
    chamfer_count = 0
    tolerant = {"predicted": 0, "observed": 0,
                "tp_exact": 0, "tp_at_0_2m": 0}
    context = torch.enable_grad if optimizer is not None else torch.no_grad
    with context():
        for row in tqdm(loader, desc=f"{args.variant} LiDAR {split} {epoch:03d}",
                        unit="frame", dynamic_ncols=True):
            result = _one_frame(model, teacher, row, device,
                                distill_weight=args.distill_weight,
                                optimizer=optimizer, threshold=threshold,
                                detailed=detailed)
            count += 1
            input_cells += result["input_cells"]
            target_cells += result["target_cells"]
            reachable += result["candidate_target"]
            for name in losses:
                losses[name] += result[name]
            _merge_counts(totals, result["decoded"])
            if detailed:
                _merge_counts(tolerant, {
                    key: result["tolerant"][key] for key in tolerant})
                if result["chamfer_squared_m2"] is not None:
                    chamfer_sum += result["chamfer_squared_m2"]
                    chamfer_count += 1
    report = {"frames": count, "mean_input_cells": input_cells / count,
              "mean_target_cells": target_cells / count,
              "candidate_recall_ceiling": reachable / target_cells,
              **{name: value / count for name, value in losses.items()},
              "decoded": {**totals, "iou": _iou(totals),
                          "f1": 2 * totals["tp"] / (totals["predicted"] + totals["target"])
                          if totals["predicted"] + totals["target"] else 1.0}}
    if detailed:
        report["tolerant_0p2m"] = {**tolerant, **rates(tolerant)}
        report["mean_chamfer_squared_m2"] = (
            chamfer_sum / chamfer_count if chamfer_count else None)
        report["chamfer_paired_frames"] = chamfer_count
    return report


def _load_teacher(path: Path, device: torch.device):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved.get("grid") != asdict(GRID) or saved.get("model", {}).get("levels") not in (0, 1):
        raise ValueError("Use a fine-grid or one-level Stage II LiDAR checkpoint")
    teacher = build_lidar_autoencoder(**saved["model"]).to(device).eval()
    teacher.load_state_dict(saved["model_state"])
    teacher.requires_grad_(False)
    return teacher


def _identity(args, train: CleanVoxelFrames, val: CleanVoxelFrames) -> dict:
    def digest(data):
        return hashlib.sha256("\n".join(f.frame_id for f in data.frames).encode()).hexdigest()
    identity = {"version": VERSION, "variant": args.variant, "width": args.width,
            "distill_weight": args.distill_weight, "seed": args.seed,
            "grid": asdict(GRID), "decoder_sha256": _sha256(args.decoder_checkpoint),
            "train_ids_sha256": digest(train), "val_ids_sha256": digest(val)}
    if args.source_fault_root is not None:
        identity["source_fault_manifest_sha256"] = {
            split: _sha256(args.source_fault_root / split / "manifest.json")
            for split in ("train", "val")}
    return identity


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("cache", "train", "evaluate"),
                        default="train")
    parser.add_argument("--variant", choices=("pointnetpp", "voxelnet"), required=True)
    parser.add_argument("--vod-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--radar-variant", default="radar")
    parser.add_argument("--source-fault-root", type=Path,
                        help="Train the structural encoder on frozen faulty-to-faulty frames")
    parser.add_argument("--decoder-checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--early-stop-patience", type=int, default=0)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--distill-weight", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=3103)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--val-limit", type=int)
    args = parser.parse_args()
    def dataset(split, limit=None):
        if args.source_fault_root is not None:
            return FaultyVoxelFrames(args.vod_root, split,
                                     fault_root=args.source_fault_root, limit=limit,
                                     radar_variant=args.radar_variant)
        return CleanVoxelFrames(args.vod_root, split,
                                cache_root=args.cache_root, limit=limit,
                                radar_variant=args.radar_variant)
    if (args.epochs < 1 or args.width < 16 or args.width % 2 or args.workers < 0
            or args.lr <= 0 or args.distill_weight < 0):
        parser.error("Invalid training settings")
    if args.phase == "cache":
        for split in ("train", "val", "test"):
            data = dataset(split)
            for index in tqdm(range(len(data)), desc=f"Cache LiDAR {split}", unit="frame"):
                data[index]
            print(f"Cached {split}: {len(data)} frames", flush=True)
        return
    if not torch.cuda.is_available():
        parser.error("The two-encoder experiment requires CUDA")
    if not args.decoder_checkpoint.is_file():
        parser.error("Frozen decoder checkpoint is missing")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    teacher = _load_teacher(args.decoder_checkpoint, device)
    fine_grid = isinstance(teacher, FineVoxelAutoencoder)
    model = LidarLatentEncoder(args.variant, args.width, fine_grid=fine_grid).to(device)
    train = dataset("train", args.train_limit)
    val = dataset("val", args.val_limit)
    identity = _identity(args, train, val)
    if fine_grid:
        identity["fine_grid"] = True
    args.output_root.mkdir(parents=True, exist_ok=True)
    last = args.output_root / "last.ckpt"
    best_path = args.output_root / "best.ckpt"
    if args.phase == "train":
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                      weight_decay=1e-4)
        first, best = 1, -1.0
        saved = None
        if last.exists():
            saved = torch.load(last, map_location="cpu", weights_only=False)
            if any(saved.get(key) != value for key, value in identity.items()):
                raise ValueError("Resume checkpoint differs in data, model, or decoder")
            model.load_state_dict(saved["model_state"])
            optimizer.load_state_dict(saved["optimizer"])
            first, best = int(saved["epoch"]) + 1, float(saved["best_iou"])
        elif (args.output_root / "history.jsonl").exists():
            raise ValueError("History exists without a resume checkpoint")
        early_stop = restore(saved, args.early_stop_patience)
        print(f"{args.variant} LiDAR encoder: {sum(p.numel() for p in model.parameters()):,} "
              f"trainable parameters; frozen decoder SHA-256 {identity['decoder_sha256']}",
              flush=True)
        for epoch in range(first, args.epochs + 1):
            if early_stop["stopped"]:
                print(message(early_stop), flush=True)
                break
            training = _run(model, teacher, train, device, args, split="train",
                            epoch=epoch, optimizer=optimizer)
            validation = _run(model, teacher, val, device, args, split="val",
                              epoch=epoch)
            score = validation["decoded"]["iou"]
            improved = score > best
            best = max(best, score)
            early_stop = advance(early_stop, validation["loss"], epoch)
            record = {"epoch": epoch, "train": training, "val": validation,
                      "best_val_decoded_iou": best, "threshold": 0.5,
                      "early_stop": early_stop}
            with (args.output_root / "history.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record) + "\n")
            saved = {**identity, "epoch": epoch, "best_iou": best,
                     "model_state": model.state_dict(),
                     "optimizer": optimizer.state_dict(),
                     "early_stop": early_stop}
            _save(last, saved)
            if improved:
                _save(best_path, saved)
            print(f"Epoch {epoch:03d}: train_loss={training['loss']:.5f} "
                  f"val_loss={validation['loss']:.5f} "
                  f"clean_reconstruction_IoU={score:.2%} "
                  f"candidate_ceiling={validation['candidate_recall_ceiling']:.2%} "
                  f"best={best:.2%}", flush=True)
            if early_stop["stopped"]:
                print(message(early_stop), flush=True)
                break
        return
    if not best_path.is_file():
        parser.error("Train first; best.ckpt is missing")
    saved = torch.load(best_path, map_location="cpu", weights_only=False)
    if any(saved.get(key) != value for key, value in identity.items()):
        raise ValueError("Best checkpoint differs in data, model, or decoder")
    model.load_state_dict(saved["model_state"])
    best_threshold, best_iou = 0.5, -1.0
    threshold_sweep = []
    for threshold in THRESHOLDS:
        result = _run(model, teacher, val, device, args, split="sweep-val",
                      epoch=saved["epoch"],
                      threshold=threshold)
        threshold_sweep.append({"threshold": threshold,
                                "decoded": result["decoded"]})
        if result["decoded"]["iou"] > best_iou:
            best_iou = result["decoded"]["iou"]
            best_threshold = threshold
        print(f"threshold={threshold:.2f} val_reconstruction_IoU="
              f"{result['decoded']['iou']:.2%}", flush=True)
    test = dataset("test")
    report = {"variant": args.variant, "checkpoint_epoch": saved["epoch"],
              "trainable_parameters": sum(p.numel() for p in model.parameters()),
              "decoder_sha256": identity["decoder_sha256"],
              "selected_threshold": best_threshold,
              "selection": "best decoded exact IoU on validation only",
              "threshold_sweep": threshold_sweep,
              "validation": _run(model, teacher, val, device, args,
                                 split="val-final", epoch=saved["epoch"],
                                 threshold=best_threshold, detailed=True),
              "test": _run(model, teacher, test, device, args,
                           split="test-final", epoch=saved["epoch"],
                           threshold=best_threshold, detailed=True)}
    _save_json(args.output_root / "evaluation.json", report)
    print(json.dumps({"variant": args.variant, "checkpoint_epoch": saved["epoch"],
                      "threshold": best_threshold,
                      "validation_iou": report["validation"]["decoded"]["iou"],
                      "test_iou": report["test"]["decoded"]["iou"]}), flush=True)
    print(f"Report: {args.output_root / 'evaluation.json'}", flush=True)


if __name__ == "__main__":
    main()
