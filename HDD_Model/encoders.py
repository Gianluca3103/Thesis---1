"""Train the existing three Stage II autoencoders on AURA shards."""

from dataclasses import asdict

import torch
from tqdm import tqdm

from models.lidar_encoder_ablation import LidarLatentEncoder
from models.lidar_minkowski_ae import build_lidar_autoencoder
from models.radar_lidar_crossmodal_v1.radar_self_autoencoder import RadarSelfAutoencoder, SLOTS, collate_filtered_radar
from models.radar_lidar_crossmodal_v1.train_radar_self_autoencoder import _epoch as radar_epoch
from models.radar_lidar_stage2.fine_grid_latent import FINE_CHANNELS
from models.radar_lidar_stage2.sparse_geometry import GRID, voxel_indices_in_grid
from scripts.train_lidar_encoder_ablation import _predict, _set_counts
from scripts.train_lidar_minkowski_ae import _run as clean_epoch
from scripts.validation_early_stop import advance, restore

from .shards import make_loader
from .train import atomic_checkpoint, sha256, write_history


def xyz_cells(row):
    return torch.unique(voxel_indices_in_grid(row["xyz"])[1], dim=0).int()


def clean_collate(rows):
    coordinates = []
    for batch, row in enumerate(rows):
        cells = row["cells"] if "cells" in row else xyz_cells(row)
        coordinates.append(torch.cat((cells.new_full((len(cells), 1), batch), cells), dim=1))
    return {"frame_ids": [row["frame_id"] for row in rows], "coordinates": torch.cat(coordinates)}


def faulty_epoch(model, teacher, loader, device, optimizer, label):
    model.train(optimizer is not None)
    total_loss, frames, tp, predicted, target = 0., 0, 0, 0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for batch in tqdm(loader, desc=label, unit="batch", dynamic_ncols=True):
            coordinates = batch["coordinates"].to(device, non_blocking=True)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            decoded, _, _, _, loss = _predict(model, teacher, coordinates, distill_weight=.05)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite faulty encoder loss on {batch['frame_ids']}")
            if optimizer is not None:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
            else:
                counts = _set_counts(decoded.coordinates[decoded.logits >= 0], coordinates)
                tp += counts["tp"]
                predicted += counts["predicted"]
                target += counts["target"]
            n = len(batch["frame_ids"])
            total_loss += float(loss.detach()) * n
            frames += n
    result = {"frames": frames, "loss": total_loss / frames}
    if optimizer is None:
        result["iou"] = tp / max(predicted + target - tp, 1)
    return result


def fit(args, model, name, view, collate, run, metadata, *, lr, batch_size, loss_key, metric_key):
    folder = args.output / "autoencoders" / name
    def loader(split):
        return make_loader(args.cache, split, batch_size, buffer_mib=args.buffer_mib,
                           workers=args.workers, seed=args.seed, view=view, collate=collate,
                           index=args.ssd_index)

    train = loader("train")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    if args.benchmark_frames:
        from .benchmark import measure
        measure(args, train, model, optimizer, run)
        return
    folder.mkdir(parents=True, exist_ok=True)
    val = loader("val")
    storage = "aura_ssd_index_v1" if args.ssd_index else "aura_hdd_shards_v1"
    identity = {"storage": storage, "manifest_sha256": sha256(args.cache / "manifest.json"),
                "batch_size": batch_size, "seed": args.seed, "learning_rate": lr, **metadata}
    latest, best_path = folder / "last.ckpt", folder / "best.ckpt"
    start, best, saved = 1, -1., None
    if latest.is_file():
        saved = torch.load(latest, map_location="cpu", weights_only=False)
        if saved["identity"] != identity:
            raise ValueError(f"Encoder checkpoint belongs to a different cache or model: {latest}")
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer"])
        start, best = saved["epoch"] + 1, saved["best_score"]
        if saved["improved"]:
            present = torch.load(best_path, map_location="meta", weights_only=False) if best_path.is_file() else {}
            if present.get("epoch") != saved["epoch"] or present.get("identity") != identity:
                atomic_checkpoint(best_path, saved)
    early = restore(saved, 0 if args.ssd_index else 15)
    print(f"{name} | {len(train.dataset):,} train / {len(val.dataset):,} val | "
          f"completed {start - 1}/{args.encoder_epochs} epochs")
    for epoch in range(start, args.encoder_epochs + 1):
        if early["stopped"]:
            break
        train.dataset.set_epoch(epoch)
        torch.manual_seed(args.seed + epoch)
        training = run(train, optimizer, f"{name} train {epoch:03d}")
        validation = run(val, None, f"{name} val {epoch:03d}")
        if training["frames"] != len(train.dataset) or validation["frames"] != len(val.dataset):
            raise RuntimeError(f"Incomplete epoch for {name}")
        score = validation[metric_key]
        improved = score > best
        best = max(best, score)
        early = advance(early, validation[loss_key], epoch)
        weights = model.state_dict()
        payload = {**metadata, "identity": identity, "epoch": epoch, "best_score": best,
                   "improved": improved, "model_state": weights, "optimizer": optimizer.state_dict(),
                   "early_stop": early}
        if view == "radar":
            payload["model"] = weights
        atomic_checkpoint(latest, payload)
        if improved:
            atomic_checkpoint(best_path, payload)
        write_history(folder, {"epoch": epoch, "train": training, "validation": validation, "best": best})
        print(f"Epoch {epoch:03d} | {name} train={training[loss_key]:.5f} val={validation[loss_key]:.5f} "
              f"| val {metric_key}={score:.2%}")
    return best_path


def train_encoders(args, device):
    if args.phase == "radar":
        return train_radar(args, device)
    grid = asdict(GRID)
    config = {"width": 64, "levels": 0}
    clean = build_lidar_autoencoder(**config).to(device)

    def run_clean(loader, optimizer, label):
        return clean_epoch(clean, loader, device, optimizer=optimizer, threshold=.5, label=label)

    batch_size = args.batch_size if args.ssd_index else 1
    best = args.output / "autoencoders/clean_lidar/best.ckpt"
    if args.phase != "faulty":
        fit(args, clean, "clean_lidar", "clean", clean_collate, run_clean,
            {"grid": grid, "model": config}, lr=.001, batch_size=batch_size, loss_key="loss", metric_key="exact_iou")
        if args.phase == "clean":
            return
    manifest_hash = sha256(args.cache / "manifest.json")
    teacher = torch.load(best, map_location="cpu", weights_only=False)
    if teacher["identity"]["manifest_sha256"] != manifest_hash:
        raise ValueError(f"Clean teacher uses another dataset: {best}")
    clean.load_state_dict(teacher["model_state"])
    clean.eval().requires_grad_(False)
    faulty = LidarLatentEncoder("voxelnet", 64, fine_grid=True).to(device)

    def run_faulty(loader, optimizer, label):
        return faulty_epoch(faulty, clean, loader, device, optimizer, label)

    fit(args, faulty, "faulty_lidar_voxel", "faulty", clean_collate, run_faulty,
        {"variant": "voxelnet", "width": 64, "fine_grid": True, "decoder_sha256": sha256(best),
         "source_fault_manifest_sha256": {split: manifest_hash for split in ("train", "val")}},
        lr=3e-4, batch_size=batch_size, loss_key="loss", metric_key="iou")
    if args.phase == "faulty":
        return
    del faulty, clean
    torch.cuda.empty_cache()
    train_radar(args, device)


def train_radar(args, device):
    radar = RadarSelfAutoencoder(None, slots=SLOTS, encoder_width=FINE_CHANNELS, fine_grid=True).to(device)

    def run_radar(loader, optimizer, label):
        return radar_epoch(radar, loader, optimizer, device, threshold=.5, name=label, check_finite=True)

    fit(args, radar, "radar_voxel", "radar", collate_filtered_radar, run_radar,
        {"stage2_cropped_radar": True, "fine_grid": True, "slots": SLOTS, "encoder_width": FINE_CHANNELS},
        lr=1e-4, batch_size=args.batch_size if args.ssd_index else min(args.batch_size, 4),
        loss_key="total_loss", metric_key="point_f1_0p2m")
