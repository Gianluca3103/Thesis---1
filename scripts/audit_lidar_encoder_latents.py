"""Read-only adversarial audit of the clean LiDAR PointNet++/VoxelNet encoders.

Run against the saved best encoder and its exact frozen Minkowski decoder.
Only validation frames are loaded. The independent set metric counts every
predicted coordinate, including coordinates outside the Stage-II grid.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from models.lidar_encoder_ablation import LidarLatentEncoder, parent_sites
from models.lidar_minkowski_ae_data import CleanVoxelFrames
from models.lidar_minkowski_ae import SparseVoxelAutoencoder
from models.radar_lidar_stage2.minkowski_completion import decode_codes
from models.radar_lidar_stage2.sparse_geometry import GRID
from scripts.audit_autoencoder_reference import aggregate, counts
from scripts.train_lidar_encoder_ablation import _load_teacher


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bxyz(xyz: np.ndarray, device: torch.device) -> torch.Tensor:
    values = torch.as_tensor(xyz, dtype=torch.int32, device=device)
    return torch.cat((torch.zeros((len(values), 1), dtype=torch.int32,
                                  device=device), values), 1)


def _predict(decoder, parents: torch.Tensor, features: torch.Tensor,
             threshold: float) -> np.ndarray:
    decoded = decode_codes(decoder, parents, features)
    selected = decoded.coordinates[
        decoded.logits.reshape(-1) >= math.log(threshold / (1 - threshold))]
    return selected[:, 1:].cpu().numpy().astype(np.int32)


def _children(parents: np.ndarray) -> np.ndarray:
    offsets = np.asarray([[x, y, z] for x in range(2) for y in range(2)
                          for z in range(2)], dtype=np.int32)
    return (parents[:, None, 1:] + offsets[None]).reshape(-1, 3)


def evaluate(checkpoint: Path, decoder_checkpoint: Path, vod_root: Path,
             cache_root: Path, *, limit: int, threshold: float, seed: int) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    variant, width = saved["variant"], saved["width"]
    if saved["decoder_sha256"] != _sha(decoder_checkpoint):
        raise ValueError("Decoder checkpoint hash differs from encoder identity")
    if saved["grid"] != asdict(GRID):
        raise ValueError("Checkpoint grid differs from source grid")
    model = LidarLatentEncoder(variant, width).to(device).eval()
    model.load_state_dict(saved["model_state"])
    decoder = _load_teacher(decoder_checkpoint, device)
    fresh_encoder = LidarLatentEncoder(variant, width).to(device).eval()
    fresh_decoder_config = torch.load(decoder_checkpoint, map_location="cpu",
                                      weights_only=False)["model"]
    fresh_decoder = SparseVoxelAutoencoder(**fresh_decoder_config).to(device).eval()
    train = CleanVoxelFrames(vod_root, "train", cache_root=cache_root)
    data = CleanVoxelFrames(vod_root, "val", cache_root=cache_root)
    digest = lambda frames: hashlib.sha256("\n".join(
        frame.frame_id for frame in frames.frames).encode()).hexdigest()
    if (digest(train) != saved["train_ids_sha256"] or
            digest(data) != saved["val_ids_sha256"]):
        raise ValueError("VoD official split IDs differ from saved checkpoint")
    entries = []
    with torch.inference_mode():
        for i in range(min(limit or len(data), len(data))):
            row = data[i]
            fine = _bxyz(row["cells"], device)
            parents, features = model(fine)
            entries.append({"frame_id": row["frame_id"], "fine": fine.cpu(),
                            "parents": parents.cpu(), "features": features.cpu()})
    if len(entries) < 2:
        raise ValueError("Cross-scene ablation requires at least two frames")
    names = ["trained", "zero_features", "one_features", "gaussian_standard",
             "gaussian_matched", "shuffle_sites", "cross_scene_features",
             "permute_channels", "untrained_encoder", "untrained_model",
             "drop_30pct_sites",
             "add_25pct_false_sites_zero", "shift_parent_sites", "all_children",
             "original_clean_voxels"]
    names += [f"corrupt_{p}pct" for p in (10, 25, 50, 75, 100)]
    rows = {name: [] for name in names}
    detail = []
    for i, entry in enumerate(entries):
        fine = entry["fine"].to(device)
        target = fine[:, 1:].cpu().numpy()
        parents = entry["parents"].to(device)
        features = entry["features"].to(device)
        g = torch.Generator(device="cpu").manual_seed(seed + i)
        with torch.inference_mode():
            for name in names:
                sites, codes = parents, features
                active_decoder = decoder
                if name == "zero_features":
                    codes = torch.zeros_like(features)
                elif name == "one_features":
                    codes = torch.ones_like(features)
                elif name == "gaussian_standard":
                    codes = torch.randn(features.shape, generator=g).to(device)
                elif name == "gaussian_matched":
                    codes = (torch.randn(features.shape, generator=g).to(device) *
                             features.std().clamp_min(1e-8) + features.mean())
                elif name == "shuffle_sites":
                    codes = features[:, torch.randperm(features.shape[1], generator=g).to(device)] if features.ndim == 3 else features[torch.randperm(len(features), generator=g).to(device)]
                elif name == "cross_scene_features":
                    donor = entries[(i + 1) % len(entries)]["features"].to(device)
                    # Deterministic cyclic reuse when scene latent lengths differ.
                    codes = donor[torch.arange(len(features), device=device) % len(donor)]
                elif name == "permute_channels":
                    codes = features[:, torch.randperm(features.shape[-1], generator=g).to(device)]
                elif name == "untrained_encoder":
                    codes = fresh_encoder.encoder(fine, parents)
                elif name == "untrained_model":
                    codes = fresh_encoder.encoder(fine, parents)
                    active_decoder = fresh_decoder
                elif name == "drop_30pct_sites":
                    take = torch.rand(len(parents), generator=g).to(device) >= 0.3
                    sites, codes = parents[take], features[take]
                elif name == "add_25pct_false_sites_zero":
                    existing = {tuple(x) for x in parents.cpu().numpy()}
                    extra = []
                    for parent in parents.cpu().numpy():
                        proposal = parent.copy()
                        proposal[1] += 2
                        key = tuple(proposal)
                        if key not in existing and key not in extra:
                            extra.append(key)
                        if len(extra) >= max(1, len(parents) // 4):
                            break
                    if extra:
                        extra = [site for site in extra if site[1] < GRID.shape_zyx[2]]
                    if extra:
                        false_sites = torch.as_tensor(extra, dtype=parents.dtype, device=device)
                        sites = torch.cat((parents, false_sites))
                        codes = torch.cat((features, torch.zeros((len(false_sites),
                                                                  features.shape[1]), device=device)))
                elif name == "shift_parent_sites":
                    sites = parents.clone()
                    sites[:, 1] = (sites[:, 1] + 2) % GRID.shape_zyx[2]
                elif name == "all_children":
                    prediction = _children(parents.cpu().numpy())
                elif name == "original_clean_voxels":
                    prediction = target.copy()
                if name not in ("all_children", "original_clean_voxels"):
                    prediction = _predict(active_decoder, sites, codes, threshold)
                rows[name].append(counts(prediction, target))
        detail.append({"frame_id": entry["frame_id"],
                       "fine_sites": len(fine), "latent_sites": len(parents),
                       "candidate_children": 8 * len(parents)})
    report = {name: aggregate(values) for name, values in rows.items()}
    baseline = report["trained"]["iou"]
    for value in report.values():
        value["delta_iou_pp"] = (value["iou"] - baseline) * 100
    return {"checkpoint": str(checkpoint), "checkpoint_sha256": _sha(checkpoint),
            "decoder_checkpoint": str(decoder_checkpoint),
            "decoder_sha256": _sha(decoder_checkpoint),
            "checkpoint_epoch": saved["epoch"], "variant": variant,
            "split": "val", "threshold": threshold, "seed": seed,
            "frames": len(entries), "frame_stats": detail, "scenarios": report}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--decoder-checkpoint", type=Path, required=True)
    parser.add_argument("--vod-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=3103)
    args = parser.parse_args()
    if args.limit < 0 or not 0 < args.threshold < 1:
        parser.error("Invalid limit or threshold")
    result = evaluate(args.checkpoint, args.decoder_checkpoint, args.vod_root,
                      args.cache_root, limit=args.limit,
                      threshold=args.threshold, seed=args.seed)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name, row in result["scenarios"].items():
        print(f"{name}: IoU={row['iou']:.4f}, TP={row['tp']}, FP={row['fp']}, FN={row['fn']}")
    print(f"Report: {args.output_json}")


if __name__ == "__main__":
    main()
