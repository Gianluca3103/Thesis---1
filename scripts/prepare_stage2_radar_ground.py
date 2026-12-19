"""Cache clean radar supervision and audit the frozen non-ground LiDAR autoencoder."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import torch
from tqdm import tqdm

from Fault_Localization_Model.vod_dataset.vod_io import load_vod_lidar_to_camera
from models.lidar_minkowski_ae import _keys, build_lidar_autoencoder
from models.radar_lidar_stage2.fine_grid_latent import FINE_WIDTHS
from models.radar_lidar_stage2.ground_range_geometry import fault_sector
from models.radar_lidar_stage2.minkowski_completion import gather_codes, voxelize_bxyz
from models.radar_lidar_stage2.point_offsets import voxel_centers_and_scale
from models.radar_lidar_stage2.radar_ground_metrics import fraction
from models.radar_lidar_stage2.radar_ground_targets import (
    RadarGroundCache,
    RadarReconstruction,
    atomic_json,
    ground_target_mask,
    label_ground_and_regions,
    pack_ground_target,
)
from models.radar_lidar_stage2.sparse_batch import voxelize_means_batched
from models.radar_lidar_stage2.sparse_geometry import GRID
from scripts.train_stage2_minkowski_completion import _dataset


def cells_bxyz(xyz):
    return voxelize_bxyz(xyz, torch.zeros(len(xyz), dtype=torch.long, device=xyz.device))


def gate_bxyz(row, device):
    xyz = row["fine_zyx"][:, [2, 1, 0]].to(device=device, dtype=torch.int32)
    return torch.cat((torch.zeros_like(xyz[:, :1]), xyz), dim=1)


class FrozenAutoencoderAudit:
    def __init__(self):
        self.totals = Counter()
        self.full_clean = Counter()

    @staticmethod
    def accumulate_latent(total, code):
        total["latent_values"] += code.numel()
        total["latent_sum"] += float(code.sum(dtype=torch.float64))
        total["latent_squared_sum"] += float(code.square().sum(dtype=torch.float64))
        total["latent_zeros"] += int((code == 0).sum())
        total["latent_sites"] += len(code)

    @staticmethod
    def latent_statistics(total):
        n = total["latent_values"]
        mean = fraction(total["latent_sum"], n)
        square = fraction(total["latent_squared_sum"], n)
        return {"mean": mean, "std": math.sqrt(max(square - mean * mean, 0.0)),
                "rms": math.sqrt(square), "zero_fraction": fraction(total["latent_zeros"], n),
                "sites": total["latent_sites"]}

    def add(self, autoencoder, non_ground_xyz, full_cells, latent, full_latent, *, threshold):
        """Decode the AE's sibling candidates plus every labelled ground-only voxel."""
        coords, code = latent.C, latent.F
        is_ground = ~torch.isin(_keys(full_cells), _keys(coords))
        ground = full_cells[is_ground]
        # The normal decoder already tests empty siblings of occupied sparse sites.
        sibling_coords = autoencoder.decode(latent, threshold=threshold).coordinates
        query = torch.unique(torch.cat((sibling_coords, ground)), dim=0)
        codes, occupied = gather_codes(coords, code, query)
        predicted = autoencoder.decode_codes(query, codes).logits.sigmoid() >= threshold
        true_positive = query[predicted & occupied]
        hits = 0.0
        if len(true_positive):
            point_batch = torch.zeros(len(non_ground_xyz), dtype=torch.long, device=code.device)
            sites, centroids = voxelize_means_batched(non_ground_xyz, point_batch)
            target, _ = gather_codes(sites[:, [0, 3, 2, 1]], centroids, true_positive)
            centers, _ = voxel_centers_and_scale(true_positive)
            hits = float((centers - target).norm(dim=1).sum())
        total = self.totals
        total["frames"] += 1
        total["predicted"] += int(predicted.sum())
        total["target"] += len(coords)
        total["tp"] += len(true_positive)
        total["ground_only"] += len(ground)
        total["ground_fp"] += int(torch.isin(_keys(query[predicted]), _keys(ground)).sum())
        total["centroid_distance_sum_m"] += hits
        self.accumulate_latent(total, code)
        self.accumulate_latent(self.full_clean, full_latent.F)
        total["decode_candidates"] += len(query)

    def report(self, latent_scale):
        t = self.totals
        latent = self.latent_statistics(t)
        latent["active_fraction_in_decode_candidates"] = fraction(t["latent_sites"], t["decode_candidates"])
        return {
            "counts": dict(t),
            "occupancy_iou": fraction(t["tp"], t["target"] + t["predicted"] - t["tp"]),
            "precision": fraction(t["tp"], t["predicted"]),
            "recall": fraction(t["tp"], t["target"]),
            "ground_leakage_rate": fraction(t["ground_fp"], t["predicted"]),
            "ground_only_false_positive_rate": fraction(t["ground_fp"], t["ground_only"]),
            "point_position_error_m": fraction(t["centroid_distance_sum_m"], t["tp"]) if t["tp"] else None,
            "point_position_definition": "mean Euclidean voxel-center to clean non-ground centroid over true positives",
            "latent": latent,
            "full_clean_latent_reference": self.latent_statistics(self.full_clean),
            "normalized_latent": {"divisor": latent_scale, **{
                key: latent[key] / latent_scale for key in ("mean", "std", "rms")}},
        }


def prepare_frame(row, frame, region, autoencoder, config, device, audit, threshold,
                  *, save_latent=True):
    clean = row["full_clean_xyz"]
    gate = gate_bxyz(row, device)
    centers, _ = voxel_centers_and_scale(gate.cpu())
    label = frame.lidar_path.parent.parent / "label_2" / f"{frame.frame_id}.txt"
    camera = load_vod_lidar_to_camera(frame.lidar_calibration_path) if label.is_file() else None
    ground, regions = label_ground_and_regions(
        clean.numpy(), centers.numpy(), seed=3103 + int(frame.frame_id),
        label_path=label, camera_from_lidar=camera)
    if ground is None:
        return {"ground_mask": None}
    mask = torch.from_numpy(ground)
    non_ground_xyz = clean[~mask].to(device)
    non_ground_cells = cells_bxyz(non_ground_xyz)
    full_cells = cells_bxyz(clean.to(device))
    faulty = cells_bxyz(row["faulty_xyz"].to(device))
    missing = full_cells[~torch.isin(_keys(full_cells), _keys(faulty))]
    missing_centers, _ = voxel_centers_and_scale(missing.cpu())
    if region["kind"] != "full_scan":
        in_fault = fault_sector(missing_centers.numpy(), region, voxel_margin=True)
        missing = missing[torch.as_tensor(in_fault, device=device)]
    missing_non_ground = int(torch.isin(_keys(missing), _keys(non_ground_cells)).sum())
    if audit is not None or (save_latent and config.remove_ground_from_target):
        non_ground_latent = autoencoder.encode(non_ground_cells)
    if audit is not None or (save_latent and not config.remove_ground_from_target):
        full_latent = autoencoder.encode(full_cells)
    if audit is not None:
        audit.add(autoencoder, non_ground_xyz, full_cells, non_ground_latent, full_latent, threshold=threshold)
    data = {"ground_mask": mask,
            "regions": None if regions is None else torch.from_numpy(regions),
            "missing_non_ground": missing_non_ground,
            "missing_ground_only": len(missing) - missing_non_ground}
    if save_latent:
        latent = non_ground_latent if config.remove_ground_from_target else full_latent
        sites = torch.isin(_keys(latent.C), _keys(gate))
        data["latent"] = (latent.C[sites, 1:].cpu(), latent.F[sites].cpu())
    return data


def compact_ground_targets(cache: RadarGroundCache, split: str) -> None:
    saved_bytes = 0
    files = sorted(cache.path.glob("*.pt"))
    for path in tqdm(files, desc=f"Compact radar targets {split}", unit="frame"):
        saved = cache.load(path.stem)
        if "latent" in saved or saved.get("ground_mask") is not None:
            before = path.stat().st_size
            cache.save(path.stem, pack_ground_target(saved))
            saved_bytes += before - path.stat().st_size
    if files:
        print(f"{split} target cache reclaimed {saved_bytes / 2**30:.2f} GiB", flush=True)


def prepare_split(args, split, config, autoencoder, device):
    cache = RadarGroundCache(args, split, config)
    cache.path.mkdir(parents=True, exist_ok=True)
    audit_path = cache.path / "autoencoder_audit.json"
    previous_audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.is_file() else {}
    needs_audit = split == "val" and (
        previous_audit.get("cache_identity") != cache.identity or
        previous_audit.get("threshold") != args.occupancy_threshold or
        previous_audit.get("normalized_latent", {}).get("divisor") != args.latent_scale)
    if cache.manifest_path.is_file() and not needs_audit:
        report = cache.manifest()
        if all((cache.path / f"{frame}.pt").is_file() for frame in report["frame_ids"]):
            print(f"{split} radar targets ready at {cache.path}", flush=True)
            if split == "val":
                print(audit_path.read_text(encoding="utf-8"), flush=True)
            return
    audit = FrozenAutoencoderAudit() if needs_audit else None
    rows = _dataset(args, split, limit=None, targets_only=True)
    frames = rows.dataset.frames
    labelled, annotated = [], 0
    for i, frame in enumerate(tqdm(frames, desc=f"Radar targets {split}", unit="frame")):
        frame_id = frame.frame_id
        if audit is None and (cache.path / f"{frame_id}.pt").is_file():
            saved = cache.load(frame_id)
        else:
            row = rows[i]
            saved = prepare_frame(row, frame, rows.fault_regions.get(frame_id), autoencoder,
                                  config, device, audit, args.occupancy_threshold,
                                  save_latent=not args.mask_only)
            if args.mask_only:
                saved = pack_ground_target(saved)
            cache.save(frame_id, saved)
        if ground_target_mask(saved) is not None:
            labelled.append(frame_id)
            annotated += saved["regions"] is not None
    if not labelled:
        raise ValueError(f"No {split} frames had a valid ground fit")
    atomic_json(cache.manifest_path, {"identity": cache.identity,
                                    "frame_ids": [frame.frame_id for frame in frames],
                                    "labelled_frames": labelled, "annotated_frames": annotated})
    print(f"{split} radar targets: {len(labelled):,}/{len(frames):,} labelled, "
          f"{annotated:,} with object annotations | {cache.path}", flush=True)
    if audit is not None:
        report = {"cache_identity": cache.identity, "split": split, "threshold": args.occupancy_threshold,
                  "unlabelled_frames": len(frames) - len(labelled), **audit.report(args.latent_scale)}
        atomic_json(audit_path, report)
        print(json.dumps(report, indent=2), flush=True)
        print(f"Frozen LiDAR autoencoder audit: {audit_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("vod-root", "data-cache-root", "support-cache-root", "faulty-root",
                 "fault-region-root", "lidar-checkpoint", "radar-ground-cache-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--radar-reconstruction-config", type=Path)
    group.add_argument("--radar-ground-ablation", choices=tuple("ABCDE"))
    parser.add_argument("--min-distinct-radar-voxels", type=int, default=6)
    parser.add_argument("--latent-scale", type=float, default=1.0)
    parser.add_argument("--occupancy-threshold", type=float, default=0.5)
    parser.add_argument("--mask-only", action="store_true",
                        help="Pack ground masks and compute frozen target latents during training")
    args = parser.parse_args()
    args.radar_encoder = "voxel"
    if not math.isfinite(args.latent_scale) or args.latent_scale <= 0 or not 0 < args.occupancy_threshold < 1:
        parser.error("Use a positive latent divisor and an occupancy threshold between 0 and 1")
    config = (RadarReconstruction.read(args.radar_reconstruction_config)
              if args.radar_reconstruction_config else RadarReconstruction.ablation(args.radar_ground_ablation or "B"))
    if not torch.cuda.is_available():
        parser.error("CUDA is required by the frozen fine-grid Minkowski encoder")
    saved = torch.load(args.lidar_checkpoint, map_location="cpu", weights_only=True)
    spec = {"width": FINE_WIDTHS[0], "levels": 0}
    if saved["grid"] != asdict(GRID) or saved["model"] != spec:
        parser.error("Provide the frozen fine-grid LiDAR autoencoder")
    device = torch.device("cuda")
    autoencoder = build_lidar_autoencoder(**spec).to(device)
    autoencoder.load_state_dict(saved["model_state"])
    autoencoder.eval().requires_grad_(False)
    with torch.inference_mode():
        if args.mask_only:
            for split in ("val", "train", "test"):
                compact_ground_targets(RadarGroundCache(args, split, config), split)
        for split in ("val", "train", "test"):
            prepare_split(args, split, config, autoencoder, device)


if __name__ == "__main__":
    main()
