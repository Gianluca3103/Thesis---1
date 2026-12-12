"""Sparse 3D denoising anchored on the faulty LiDAR and its RANSAC prior."""

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn

from .benchmark_backbones import SpConvGridUNet
from .minkowski_completion import voxelize_bxyz
from .sparse_geometry import GRID


RAY_CHANNELS = 11  # range-view conditioning, ray direction, subvoxel prior position
SITE_CHANNELS = RAY_CHANNELS + 3 + 2  # voxel position and observed/candidate flags


@dataclass(frozen=True)
class GroundVoxelInputs:
    sites: torch.Tensor
    pixels: torch.Tensor
    ray_sites: torch.Tensor
    ray_features: torch.Tensor
    site_features: torch.Tensor
    ray_counts: torch.Tensor


def ground_voxel_inputs(rows, condition, candidate, view, directions) -> GroundVoxelInputs:
    """Make one sparse site per fine voxel, keeping a lookup for every ray."""
    device = condition.device
    batch, row, column = candidate[:, 0].nonzero(as_tuple=True)
    pixels = (batch * candidate.shape[2] + row) * candidate.shape[3] + column
    ray = torch.as_tensor(directions, device=device)[row, column]
    range_features = condition[batch, :, row, column]
    xyz = (range_features[:, 3:4] * view.range_scale) * ray
    origin = condition.new_tensor(GRID.minimum_xyz)
    size = condition.new_tensor(GRID.voxel_xyz)
    shape = batch.new_tensor(GRID.shape_zyx[::-1])
    xyz_grid = (xyz - origin) / size
    # NumPy selected these in-grid candidates. Clamp rounding at the bounds
    # when rebuilding the RANSAC hit from the normalized range map.
    cell_xyz = torch.minimum(xyz_grid.floor().long().clamp_min(0), shape - 1)
    projected = torch.cat((batch[:, None], cell_xyz), dim=1)

    faulty = torch.as_tensor(np.concatenate([item["faulty"] for item in rows]),
                              dtype=condition.dtype, device=device)
    lengths = batch.new_tensor([len(item["faulty"]) for item in rows])
    observed_batch = torch.repeat_interleave(
        torch.arange(len(rows), device=device), lengths, output_size=len(faulty))
    observed = voxelize_bxyz(faulty, observed_batch)
    sites, mapping = torch.unique(torch.cat((projected, observed)), dim=0, return_inverse=True)
    ray_sites = mapping[:len(projected)]
    ray_features = torch.cat((range_features, ray, xyz_grid - cell_xyz - 0.5), 1)
    ray_counts = torch.bincount(ray_sites, minlength=len(sites))
    counts = ray_counts.clamp_min(1).to(condition.dtype)[:, None]
    ray_mean = condition.new_zeros((len(sites), RAY_CHANNELS)).index_add(
        0, ray_sites, ray_features) / counts
    observed_flag = condition.new_zeros(len(sites)).index_fill(0, mapping[len(projected):], 1)
    position = (sites[:, 1:] + 0.5) / shape * 2 - 1
    features = torch.cat((ray_mean, position, observed_flag[:, None],
                          (ray_counts > 0)[:, None]), dim=1)
    return GroundVoxelInputs(sites, pixels, ray_sites, ray_features, features, counts)


class GroundSpConvUNet(nn.Module):
    """Share the radar model's sparse U-Net widths with ray-level outputs."""

    base_width = SpConvGridUNet.widths[0]

    def __init__(self, *, levels: int = 4):
        super().__init__()
        width = self.base_width
        self.backbone = SpConvGridUNet(
            nn.Sequential(nn.Linear(SITE_CHANNELS + 4, width), nn.SiLU()),
            output_channels=width, latent_stride=1, levels=levels)
        self.ray_head = nn.Sequential(nn.Linear(width + RAY_CHANNELS + 1, width), nn.SiLU())
        self.noise = nn.Linear(width, 1)
        self.geometry = nn.Sequential(nn.Linear(width + 1, width), nn.SiLU(), nn.Linear(width, 4))

    def forward(self, noisy, condition, time, *, spatial: GroundVoxelInputs):
        ray_noise = noisy.reshape(-1)[spatial.pixels, None]
        voxel_noise = noisy.new_zeros((len(spatial.sites), 1)).index_add(
            0, spatial.ray_sites, ray_noise) / spatial.ray_counts
        angle = math.pi * time
        time_embedding = torch.stack((time, angle.sin(), angle.cos()), dim=1)
        features = torch.cat((spatial.site_features, voxel_noise,
                              time_embedding[spatial.sites[:, 0]]), dim=1)
        voxels = self.backbone.forward_sites(spatial.sites, self.backbone.fusion(features),
                                            len(time))
        per_ray = self.ray_head(torch.cat((voxels[spatial.ray_sites],
                                           spatial.ray_features, ray_noise), dim=1))
        predicted = noisy.new_zeros(noisy.numel()).index_copy(
            0, spatial.pixels, self.noise(per_ray)[:, 0]).view_as(noisy)
        return predicted, per_ray

    def decode(self, correction, condition, *, spatial: GroundVoxelInputs, per_ray):
        ray_correction = correction.reshape(-1)[spatial.pixels, None]
        geometry = self.geometry(torch.cat((per_ray, ray_correction), dim=1))
        output = correction.new_zeros((correction.numel(), 4)).index_copy(
            0, spatial.pixels, geometry)
        output = output.view(correction.shape[0], *correction.shape[2:], 4).permute(0, 3, 1, 2)
        return output[:, :1], 0.25 * output[:, 1:].tanh()
