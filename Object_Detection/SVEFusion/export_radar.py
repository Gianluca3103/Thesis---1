"""Export frozen radar inference for matched detector inputs on all VoD splits."""

import argparse
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from tqdm import tqdm

from common import SPLITS, atomic, json_file, read_json, sha256
from models.lidar_minkowski_ae import build_lidar_autoencoder
from models.radar_lidar_stage2.benchmark_backbones import FINE_GRID_SPCONV, build_backbone
from models.radar_lidar_stage2.benchmark_conditioning import FrozenConditioning
from models.radar_lidar_stage2.fine_grid_latent import FINE_WIDTHS
from models.radar_lidar_stage2.sparse_geometry import GRID
from models.radar_lidar_stage2.sparse_residual import cosine_alpha_bars
from scripts.evaluate_parallel_stage2_completion import _verify_manifest, radar_added_xyz
from scripts.train_stage2_minkowski_completion import REVISION, _dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("vod-root", "cache", "checkpoint", "autoencoders", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    checkpoint_hash = sha256(args.checkpoint)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    identity, selection = saved["identity"], saved.get("iou_selection", {})
    if (identity["revision"] != REVISION or identity["architecture"] != FINE_GRID_SPCONV or
            identity["grid"] != asdict(GRID) or identity["radar_encoder"] != "voxel" or
            selection.get("objective") not in ("in_gate", "full_scene")):
        parser.error("Provide a validation-selected fine-grid voxel radar checkpoint")
    cache, autoencoders = args.cache, args.autoencoders
    paths = SimpleNamespace(
        vod_root=args.vod_root, data_cache_root=cache / "fixed_frames",
        support_cache_root=cache / "radar_support6vox_1p6m",
        faulty_root=cache / "partial_loss_faults", fault_region_root=cache / "fault_regions",
        radar_cache_root=cache / "radar_filtered_cache6vox_1p6m", radar_encoder="voxel",
        min_distinct_radar_voxels=identity["min_distinct_radar_voxels"],
        lidar_checkpoint=autoencoders / "clean_lidar/best.ckpt",
        faulty_lidar_checkpoint=autoencoders / "faulty_lidar_voxel/best.ckpt",
        radar_checkpoint=autoencoders / "radar_voxel/best.ckpt",
    )
    for key in ("lidar_checkpoint", "faulty_lidar_checkpoint", "radar_checkpoint"):
        if sha256(getattr(paths, key)) != identity[key + "_sha256"]:
            parser.error(f"Frozen encoder mismatch for {key}")
    training = identity["training"]
    if not torch.cuda.is_available():
        parser.error("Radar inference requires CUDA")
    device = torch.device("cuda")
    decoder = build_lidar_autoencoder(width=FINE_WIDTHS[0], levels=0).to(device)
    decoder.load_state_dict(torch.load(paths.lidar_checkpoint, map_location="cpu", weights_only=True)["model_state"])
    decoder.eval().requires_grad_(False)
    model = build_backbone(identity["architecture"], width=identity["backbone_width"],
                           spconv_levels=identity.get("spconv_levels", 4),
                           spconv_one_downsample=identity.get("spconv_one_downsample", False),
                           radar_only=identity.get("radar_only_features", False),
                           lidar_adapter=identity.get("lidar_feature_adapter", False),
                           spconv_wide=identity.get("spconv_wide", False),
                           spconv_initial_width=identity.get("spconv_initial_width"),
                           diffusion_channels=identity.get("diffusion_channels"),
                           point_offsets=training.get("point_offset_weight", 0) > 0).to(device)
    model.load_state_dict(saved["model"])
    model.eval().requires_grad_(False)
    conditioner = FrozenConditioning(
        radar_variant="voxel", lidar_variant=identity["faulty_lidar_encoder"],
        radar_checkpoint=paths.radar_checkpoint, lidar_checkpoint=paths.faulty_lidar_checkpoint,
        device=device, shared_grid=True, fine_grid=True,
        lidar_presence_only=identity.get("radar_only_features", False),
        expected_decoder_sha256=identity["lidar_checkpoint_sha256"],
        expected_fault_manifests={split: sha256(paths.faulty_root / split / "manifest.json")
                                  for split in ("train", "val")},
    )
    schedule = cosine_alpha_bars(device=device)
    for split in SPLITS:
        _verify_manifest(identity, paths, split)
        dataset = _dataset(paths, split, limit=None)
        ids = [frame.frame_id for frame in dataset.dataset.frames]
        root = args.output / split
        meta = {"split": split, "frame_ids": ids, "checkpoint": str(args.checkpoint.resolve()),
                "checkpoint_sha256": checkpoint_hash, "selection": selection,
                "coordinate_frame": "lidar", "provenance": "frozen_inference",
                "fault_manifest_sha256": sha256(paths.faulty_root / split / "manifest.json")}
        source = root / "source.json"
        if source.exists() and read_json(source) != meta:
            raise ValueError(f"{root} was generated with a different radar checkpoint or fault cache")
        json_file(source, meta)
        for i, frame in enumerate(tqdm(ids, desc=f"Radar detector export {split}")):
            file = root / f"{frame}.npz"
            if file.is_file():
                continue
            row = dataset[i]
            inference = {key: row[key] for key in ("frame_id", "fine_zyx", "faulty_xyz", "filtered_radar")}
            xyz, = radar_added_xyz(
                [inference], decoder, model, conditioner, schedule, device,
                scale=training["latent_scale"], steps=training["validation_steps"], seed=training["seed"],
                threshold=selection["threshold"], prediction_type=training.get("prediction_type", "epsilon"),
                x0_clip=training.get("x0_clip", 2.0))
            atomic(file, lambda stream: np.savez_compressed(stream, xyz=xyz))
        json_file(root / "manifest.json", meta)


if __name__ == "__main__":
    main()
