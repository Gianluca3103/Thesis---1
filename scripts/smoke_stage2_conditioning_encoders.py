"""Check every frozen structural encoder combination on the common sites."""

from __future__ import annotations

from pathlib import Path
import tempfile

import torch

from models.lidar_encoder_ablation import LidarLatentEncoder
from models.radar_lidar_crossmodal_v1.radar_self_autoencoder import RadarSelfAutoencoder
from models.radar_lidar_stage2.benchmark_conditioning import FrozenConditioning


def main() -> None:
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("Structural smoke test needs CUDA")
    generator = torch.Generator(device=device).manual_seed(3103)
    parents = torch.tensor([[0, x, y, z] for x in (4, 6, 8, 10)
                            for y in (70, 72) for z in (2, 4)],
                           dtype=torch.int32, device=device)
    minimum = torch.tensor((0, -16, -2), device=device)
    size = torch.tensor((0.2, 0.2, 0.25), device=device)
    faulty = minimum + (parents[:, 1:].float() + 0.4) * size
    radar_xyz = faulty.repeat_interleave(4, dim=0) + (
        torch.randn((len(faulty) * 4, 3), device=device,
                    generator=generator) * 0.04)
    radar = torch.cat((radar_xyz, torch.zeros((len(radar_xyz), 4),
                                               device=device)), 1)
    anchors = faulty[::2]
    row = {"frame_id": "00001", "filtered_radar": radar.cpu(),
           "learned_radar_xyz": anchors.cpu(),
           "learned_radar_features": torch.randn((len(anchors), 768),
                                                   device=device,
                                                   generator=generator).cpu()}
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        radar_path = root / "radar.ckpt"
        radar_model = RadarSelfAutoencoder(None)
        torch.save({"identity": {"stage2_cropped_radar": True},
                    "model": radar_model.state_dict()}, radar_path)
        del radar_model
        for variant in ("voxelnet", "pointnetpp"):
            path = root / f"{variant}.ckpt"
            model = LidarLatentEncoder(variant, 128)
            torch.save({"variant": variant, "width": 128,
                        "source_fault_manifest_sha256": {"train": "smoke"},
                        "model_state": model.state_dict()}, path)
            del model
            for radar_variant in ("voxel", "pointnet2"):
                frozen = FrozenConditioning(
                    radar_variant=radar_variant,
                    lidar_variant=("voxel" if variant == "voxelnet" else "pointnet2"),
                    radar_checkpoint=radar_path, lidar_checkpoint=path,
                    device=device)
                radar_features, lidar_features, present = frozen(
                    [row], parents, [faulty])
                if (radar_features.shape != (len(parents), 768) or
                        lidar_features.shape != (len(parents), 64) or
                        present.shape != (len(parents),) or
                        not torch.isfinite(radar_features).all() or
                        not torch.isfinite(lidar_features).all()):
                    raise RuntimeError(f"Invalid {radar_variant}/{variant} features")
                empty_row = {**row,
                             "filtered_radar": torch.empty((0, 7)),
                             "learned_radar_xyz": torch.empty((0, 3)),
                             "learned_radar_features": torch.empty((0, 768))}
                empty_radar, _, _ = frozen([empty_row], parents, [faulty])
                if not torch.equal(empty_radar, torch.zeros_like(empty_radar)):
                    raise RuntimeError(f"{radar_variant}/{variant}: empty radar leaked")
                print(f"{radar_variant}/{variant}: aligned frozen features OK",
                      flush=True)
                del frozen


if __name__ == "__main__":
    main()
