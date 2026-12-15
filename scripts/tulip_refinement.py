"""Freeze, train, infer and score the same-resolution TULIP refinement stage."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.tulip_refinement.data import (
    SPLITS, SupervisedScenes, atomic, digest, pack, read_clean, read_json, scene, scene_paths,
    write_json, write_npz,
)
from models.tulip_refinement.geometry import (
    REFERENCE_GRID, NativeGrid, assert_invariants, project_scene, refine_xyz,
)
from models.tulip_refinement.model import Refiner, bounded_ranges, masked_l1


VERSION = 1


def pass_epoch(model, loader, device, use_bf16, optimizer=None):
    model.train(optimizer is not None)
    sum_abs, pixels = 0.0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for channels, base, lo, hi, target, mask in tqdm(loader, leave=False, unit="batch"):
            count = int(mask.sum())
            if not count:
                continue
            channels, base, lo, hi, target, mask = [
                value.to(device, non_blocking=True) for value in (channels, base, lo, hi, target, mask)]
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                delta = model(channels)
            predicted = bounded_ranges(delta, base, lo, hi)
            absolute, _ = masked_l1(predicted, target, mask)
            if not torch.isfinite(absolute):
                raise FloatingPointError("Non-finite masked range loss")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                (absolute / count).backward()
                optimizer.step()
            sum_abs += float(absolute.detach())
            pixels += count
    if not pixels:
        raise ValueError("No visible, feasible same-voxel clean correspondences in this split")
    return sum_abs / pixels, pixels


def checkpoint(path, state):
    atomic(path, lambda handle: torch.save(state, handle))


def read_grid(args):
    return NativeGrid.read(args.geometry, allow_synthetic=args.allow_synthetic,
                           allow_reference_grid=args.allow_reference_grid)


def train(args):
    grid = read_grid(args)
    device = torch.device(args.device)
    if args.bf16 and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("BF16 training requires a CUDA device with BF16 support")
    torch.manual_seed(args.seed)
    train_frames = SupervisedScenes(args.scenes, args.clean_root, "train", grid, args.limit)
    val_frames = SupervisedScenes(args.scenes, args.clean_root, "val", grid, args.limit)
    if {p.stem for p in scene_paths(args.scenes, "train")} & {p.stem for p in scene_paths(args.scenes, "val")}:
        raise ValueError("Training and validation frame identities overlap")
    model = Refiner(grid.shape, width=args.width, depths=tuple(args.depths)).to(device)
    identity = {"version": VERSION, "geometry_sha256": digest(args.geometry), "shape": list(grid.shape),
                "width": args.width, "depths": list(args.depths), "seed": args.seed, "lr": args.lr,
                "batch_size": args.batch_size, "bf16": args.bf16, "limit": args.limit,
                "train_manifest": digest(args.scenes / "train/manifest.json"),
                "val_manifest": digest(args.scenes / "val/manifest.json"),
                "clean_root": str(args.clean_root.resolve())}
    if grid.mode == REFERENCE_GRID:
        identity["geometry_mode"] = grid.mode
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    start, best = 1, float("inf")
    last = args.output / "latest.pth"
    if args.resume:
        saved = torch.load(last, map_location="cpu", weights_only=True)
        if saved["identity"] != identity:
            raise ValueError("Resume requires the original training inputs and configuration")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        start, best = saved["epoch"] + 1, saved["best"]
    elif last.exists():
        raise FileExistsError(f"Existing checkpoint at {last}. Use --resume or a new output directory.")
    write_json(args.output / "identity.json", identity)
    generator = torch.Generator()
    common = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=device.type == "cuda")
    train_loader = DataLoader(train_frames, shuffle=True, generator=generator, **common)
    val_loader = DataLoader(val_frames, shuffle=False, **common)
    for epoch in range(start, args.epochs + 1):
        generator.manual_seed(args.seed + epoch)
        train_mae, train_pixels = pass_epoch(model, train_loader, device, args.bf16, optimizer)
        val_mae, val_pixels = pass_epoch(model, val_loader, device, False)
        row = dict(epoch=epoch, train_l1_m=train_mae, val_l1_m=val_mae,
                   train_valid_pixels=train_pixels, val_valid_pixels=val_pixels)
        state = {"identity": identity, "model": model.state_dict(), "epoch": epoch}
        if val_mae < best:
            best = val_mae
            checkpoint(args.output / "best.pth", {**state, "val_l1_m": val_mae})
        checkpoint(last, {**state, "best": best, "optimizer": optimizer.state_dict()})
        with (args.output / "history.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)


@torch.inference_mode()
def infer(args):
    if args.output.resolve() == args.scenes.resolve():
        raise ValueError("Choose a separate output directory for refined scenes")
    grid = read_grid(args)
    device = torch.device(args.device)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = saved["identity"]
    if config["version"] != VERSION or config["geometry_sha256"] != digest(args.geometry):
        raise ValueError("Checkpoint and calibrated ray grid differ")
    model = Refiner(grid.shape, config["width"], tuple(config["depths"])).to(device).eval()
    model.load_state_dict(saved["model"])
    folder = args.output / args.split
    paths = scene_paths(args.scenes, args.split)[:args.limit]
    identity = {"split": args.split, "frame_ids": [p.stem for p in paths], "coordinate_frame": "lidar",
                "checkpoint_sha256": digest(args.checkpoint), "geometry_sha256": digest(args.geometry),
                "original_manifest_sha256": digest(args.scenes / args.split / "manifest.json")}
    if grid.mode == REFERENCE_GRID:
        identity["geometry_mode"] = grid.mode
    source = folder / "source.json"
    if source.is_file() and read_json(source) != identity:
        raise ValueError(f"Existing output belongs to different inputs at {folder}")
    if not source.is_file() and any(folder.glob("*.npz")):
        raise ValueError(f"Existing refined scenes have no source manifest at {folder}")
    write_json(source, identity)
    for path in tqdm(paths, desc="Refine"):
        destination = folder / path.name
        original_hash = digest(path)
        if destination.is_file():
            with np.load(destination, allow_pickle=False) as data:
                if str(data["original_sha256"].item()) != original_hash:
                    raise ValueError(f"Frozen scene changed since the previous inference at {path}")
            continue
        xyz, provenance = scene(path)
        projection = project_scene(xyz, provenance, grid)
        inputs = [torch.as_tensor(a[None], device=device) for a in
                  (projection.channels, projection.base, projection.lower, projection.upper)]
        if len(projection.point_index):
            prediction = bounded_ranges(model(inputs[0]), *inputs[1:])[0].cpu().numpy()
        else:
            prediction = projection.base
        refined, status = refine_xyz(xyz, provenance, projection, prediction, grid)
        write_npz(destination, xyz=refined, provenance=provenance, status=status,
                  original_sha256=np.array(original_hash))
    write_json(folder / "manifest.json", identity)


def matched(args, names=None):
    originals = {p.stem: p for p in scene_paths(args.scenes, args.split)}
    manifest = read_json(args.refined / args.split / "manifest.json")
    if (manifest["original_manifest_sha256"] != digest(args.scenes / args.split / "manifest.json")
            or manifest["geometry_sha256"] != digest(args.geometry)):
        raise ValueError("Original scenes or calibration changed since inference")
    paths = scene_paths(args.refined, args.split)
    if names is not None:
        by_name = {path.stem: path for path in paths}
        paths = [by_name[name] for name in names]
    for path in paths[:args.limit]:
        reference = originals[path.stem]
        original, provenance = scene(reference)
        refined, refined_provenance = scene(path)
        with np.load(path, allow_pickle=False) as data:
            status = data["status"]
            original_hash = str(data["original_sha256"].item())
        if not np.array_equal(provenance, refined_provenance) or digest(reference) != original_hash:
            raise ValueError(f"Refined data is mismatched for frame {path.stem}")
        assert_invariants(original, refined, provenance, status)
        yield path.stem, original, refined, provenance, status


def evaluate(args):
    from models.tulip_refinement.metrics import frame_scores, summarize

    grid = read_grid(args)
    totals, frames = Counter(), []
    for fid, original, refined, provenance, status in tqdm(matched(args), desc="Score geometry", unit="frame"):
        clean = read_clean(args.clean_root, args.split, fid)
        scores = frame_scores(original, refined, provenance, status, clean, grid)
        totals.update(scores)
        frames.append({"frame": fid, **summarize(scores)})
    result = summarize(totals)
    write_json(args.output / f"{args.split}_metrics.json",
               {"geometry_mode": grid.mode, "split": args.split,
                "summary": result, "frames": frames})
    print(json.dumps(result, indent=2), flush=True)


def visualize(args):
    from models.tulip_refinement.visualize import save_views

    grid = read_grid(args)
    label = {"synthetic_test": "Synthetic frame",
             REFERENCE_GRID: "Frame on ROS reference grid"}.get(grid.mode, "Frame")
    for fid, original, refined, provenance, _ in matched(args, args.frames):
        clean = read_clean(args.clean_root, args.split, fid)
        save_views(args.output, fid, clean, original, refined, provenance, grid, label)


def path_options(parser, *names):
    for name in names:
        parser.add_argument("--" + name, type=Path, required=True)


def setup():
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    freeze = phases.add_parser("pack", help="Merge frozen branch exports with measured faulty returns")
    path_options(freeze, "cache", "frozen", "output")
    freeze.add_argument("--splits", choices=SPLITS, nargs="+", default=["train", "val", "test"])
    freeze.set_defaults(handler=lambda args: pack(args.cache, args.frozen, args.output, args.splits))
    for phase, handler in (("train", train), ("infer", infer), ("evaluate", evaluate), ("visualize", visualize)):
        current = phases.add_parser(phase)
        path_options(current, "scenes", "geometry", "output")
        current.add_argument("--allow-synthetic", action="store_true", help=argparse.SUPPRESS)
        current.add_argument("--allow-reference-grid", action="store_true",
                             help="Use an approximate ray grid from a reference sensor")
        current.add_argument("--limit", type=int, default=3 if phase == "visualize" else None)
        if phase != "train":
            current.add_argument("--split", choices=SPLITS, default="val")
        if phase in ("evaluate", "visualize"):
            path_options(current, "refined", "clean-root")
        if phase in ("train", "infer"):
            current.add_argument("--device", default="cuda")
        current.set_defaults(handler=handler)
    learner = phases.choices["train"]
    path_options(learner, "clean-root")
    learner.add_argument("--epochs", type=int, default=30)
    learner.add_argument("--batch-size", type=int, default=2)
    learner.add_argument("--workers", type=int, default=4)
    learner.add_argument("--lr", type=float, default=1e-4)
    learner.add_argument("--seed", type=int, default=3103)
    learner.add_argument("--width", type=int, default=96)
    learner.add_argument("--depths", nargs="+", type=int, default=[2, 2, 2, 2])
    learner.add_argument("--bf16", action="store_true")
    learner.add_argument("--resume", action="store_true")
    path_options(phases.choices["infer"], "checkpoint")
    phases.choices["visualize"].add_argument("--frames", nargs="+")
    args = parser.parse_args()
    if getattr(args, "limit", None) is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.phase == "train" and (min(args.epochs, args.batch_size) < 1 or args.workers < 0
                                  or not np.isfinite(args.lr) or args.lr <= 0):
        parser.error("Provide valid epochs, batch size, workers and learning rate")
    if args.phase == "visualize" and args.frames is not None:
        args.limit = len(args.frames)
    return args


if __name__ == "__main__":
    args = setup()
    args.handler(args)
