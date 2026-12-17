"""Frozen structural conditioning at the same radar-selected latent sites.

Every branch reads measured radar or surviving faulty LiDAR only. The clean
LiDAR target encoder and reconstruction decoder live in the shared trainer.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from models.lidar_encoder_ablation import LidarLatentEncoder
from models.radar_lidar_crossmodal_v1.encoder import GRID as RADAR_GRID
from models.radar_lidar_crossmodal_v1.radar_self_autoencoder import SLOTS, RadarSelfAutoencoder

from .fine_grid_latent import FINE_CHANNELS
from .minkowski_completion import (
    LATENT_CHANNELS, RADAR_CHANNELS, gather_codes, radar_anchor_features, voxelize_bxyz,
)
from .sparse_geometry import GRID


def _read_model(path: Path) -> dict:
    if not Path(path).is_file():
        raise FileNotFoundError(f"Missing frozen conditioning checkpoint: {path}")
    return torch.load(path, map_location="cpu", weights_only=False)


def require_lidar_lineage(saved: dict, decoder_sha256: str,
                          fault_manifests: dict[str, str]) -> None:
    """Prevent frozen conditioning features from using another latent teacher."""
    if saved.get("decoder_sha256") != decoder_sha256:
        raise ValueError("Faulty-LiDAR encoder was trained against another LiDAR decoder")
    if saved.get("source_fault_manifest_sha256") != fault_manifests:
        raise ValueError("Faulty-LiDAR encoder used different partial-loss frames")


def _interpolate(query_xyz: torch.Tensor, source_xyz: torch.Tensor,
                 source_features: torch.Tensor, *, chunk=2048) -> torch.Tensor:
    output = source_features.new_zeros((len(query_xyz), source_features.shape[1]))
    if not len(source_xyz) or not len(query_xyz):
        return output
    k = min(3, len(source_xyz))
    for indices in torch.arange(len(query_xyz), device=query_xyz.device).split(chunk):
        distances, nearest = torch.cdist(query_xyz[indices], source_xyz).topk(
            k, largest=False)
        weights = distances.clamp_min(0.05).reciprocal()
        weights /= weights.sum(1, keepdim=True)
        output[indices] = (source_features[nearest] * weights[..., None]).sum(1)
    return output


def _shared_radar_sites(sites, frame: int, grid=RADAR_GRID) -> tuple[torch.Tensor, torch.Tensor]:
    """Map radar BZYX sites to Stage II BXYZ indices."""
    shift = tuple(round((origin - radar_origin) / size) for origin, radar_origin, size in
                  zip(GRID.minimum_xyz, grid.minimum_xyz, GRID.voxel_xyz))
    xyz = sites.coords[:, [3, 2, 1]] * sites.stride - sites.coords.new_tensor(shift)
    inside = ((xyz >= 0) & (xyz < xyz.new_tensor(GRID.shape_zyx[::-1]))).all(dim=1)
    xyz = xyz[inside]
    return torch.cat((xyz.new_full((len(xyz), 1), frame), xyz), dim=1), sites.features[inside]


class FrozenConditioning(nn.Module):
    def __init__(self, *, radar_variant: str, lidar_variant: str,
                 radar_checkpoint: Path, lidar_checkpoint: Path,
                 device: torch.device,
                 expected_decoder_sha256: str | None = None,
                 expected_fault_manifests: dict[str, str] | None = None,
                 shared_grid: bool = False, fine_grid: bool = False,
                 lidar_presence_only: bool = False):
        super().__init__()
        if radar_variant not in ("voxel", "pointnet2") or lidar_variant not in (
                "voxel", "pointnet2"):
            raise ValueError("Unknown structural conditioning variant")
        if shared_grid and radar_variant != "voxel":
            raise ValueError("Shared-grid conditioning requires a voxel radar encoder")
        if fine_grid and (not shared_grid or lidar_variant != "voxel"):
            raise ValueError("Fine-grid conditioning requires both voxel encoders")
        if lidar_presence_only and not fine_grid:
            raise ValueError("Direct LiDAR presence requires the fine grid")
        self.radar_variant, self.lidar_variant = radar_variant, lidar_variant
        self.shared_grid = shared_grid
        self.fine_grid = fine_grid
        self.latent_channels = FINE_CHANNELS if fine_grid else LATENT_CHANNELS
        self.radar_channels = self.latent_channels if shared_grid else RADAR_CHANNELS
        if radar_variant == "voxel":
            saved = _read_model(radar_checkpoint)
            if not saved.get("identity", {}).get("stage2_cropped_radar"):
                raise ValueError("Radar voxel AE was not trained on the Stage-II radar crop")
            width = saved["identity"].get("encoder_width", 64)
            if bool(saved["identity"].get("fine_grid")) != fine_grid:
                raise ValueError("Radar checkpoint resolution does not match the denoiser")
            valid_widths = (FINE_CHANNELS,) if fine_grid else (64, 128)
            if width not in valid_widths:
                raise ValueError("Radar checkpoint channel count does not match the encoder")
            if shared_grid and not fine_grid and width != 128:
                raise ValueError("Shared-grid conditioning needs the radar encoder with 64 stride-2 channels")
            self.radar_model = RadarSelfAutoencoder(
                None, slots=saved["identity"].get("slots", SLOTS), encoder_width=width,
                fine_grid=fine_grid)
            self.radar_model.load_state_dict(saved["model"], strict=True)
            self.radar_model.to(device).eval().requires_grad_(False)
        else:
            self.radar_model = None
        saved = _read_model(lidar_checkpoint)
        if expected_decoder_sha256 is not None and expected_fault_manifests is not None:
            require_lidar_lineage(saved, expected_decoder_sha256,
                                  expected_fault_manifests)
        expected = "voxelnet" if lidar_variant == "voxel" else "pointnetpp"
        if saved.get("variant") != expected or "source_fault_manifest_sha256" not in saved:
            raise ValueError("LiDAR structural checkpoint was not trained faulty-to-faulty")
        if bool(saved.get("fine_grid")) != fine_grid:
            raise ValueError("Faulty-LiDAR checkpoint resolution does not match the denoiser")
        self.lidar_model = None
        if not lidar_presence_only:
            self.lidar_model = LidarLatentEncoder(expected, saved["width"], fine_grid=fine_grid)
            self.lidar_model.load_state_dict(saved["model_state"], strict=True)
            self.lidar_model.to(device).eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, rows: list[dict], parents: torch.Tensor,
                faulty_xyz: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor,
                                                       torch.Tensor]:
        device = parents.device
        clouds = [xyz.to(device=device, dtype=torch.float32)
                  for xyz in faulty_xyz]
        combined = torch.cat(clouds)
        batch = torch.cat([torch.full((len(xyz),), i, device=device,
                                      dtype=torch.long)
                           for i, xyz in enumerate(clouds)])
        fine = voxelize_bxyz(combined, batch)
        if self.lidar_model is None:
            _, present = gather_codes(fine, combined.new_empty((len(fine), 0)), parents)
            lidar = combined.new_zeros((len(parents), self.latent_channels))
        else:
            source_sites, source_features = self.lidar_model(fine)
            lidar, present = gather_codes(source_sites, source_features, parents)
        if self.radar_variant == "pointnet2":
            anchors = [(row["learned_radar_xyz"].to(device),
                        row["learned_radar_features"].to(
                            device=device, dtype=torch.float32,
                            non_blocking=True))
                       for row in rows]
            radar = radar_anchor_features(parents, anchors)
        else:
            radar = lidar.new_zeros((len(parents), self.radar_channels))
            minimum = lidar.new_tensor(GRID.minimum_xyz)
            size = lidar.new_tensor(GRID.voxel_xyz)
            for frame, row in enumerate(rows):
                selected = torch.where(parents[:, 0] == frame)[0]
                if not len(selected):
                    continue
                returns = row["filtered_radar"].to(device=device,
                                                   dtype=torch.float32)
                if not len(returns):
                    continue
                valid = torch.ones((1, len(returns)), device=device, dtype=torch.bool)
                if self.shared_grid:
                    sites = (self.radar_model.encoder(returns[None], valid) if self.fine_grid
                             else self.radar_model.encoder.encode_stride2(returns[None], valid))
                    source, values = _shared_radar_sites(sites, frame, self.radar_model.grid)
                    radar[selected], _ = gather_codes(source, values, parents[selected])
                    continue
                sites = self.radar_model.encoder(returns[None], valid)
                if not len(sites.coords):
                    continue
                source_xyz = sites.centers_xyz(RADAR_GRID)
                query_xyz = minimum + (parents[selected, 1:].to(lidar.dtype) + 1) * size
                values = _interpolate(query_xyz, source_xyz, sites.features)
                radar[selected] = F.pad(values, (0, RADAR_CHANNELS - values.shape[1]))
        if radar.shape != (len(parents), self.radar_channels) or lidar.shape != (
                len(parents), self.latent_channels):
            raise RuntimeError("Structural features are not aligned to shared sites")
        return radar, lidar, present
