"""Sub-voxel point placement for the stride-one radar denoiser."""

import torch
from torch import nn

from .sparse_geometry import GRID


class RadarPointOffsetHead(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(channels, 64), nn.SiLU(), nn.Linear(64, 3))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        # Leave a margin so floating-point roundoff cannot cross a voxel boundary.
        return 0.999 * self.layers(latent).float().tanh()


def voxel_centers_and_scale(cells: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    xyz = cells[:, 1:].float()
    size = xyz.new_tensor(GRID.voxel_xyz)
    centers = xyz.new_tensor(GRID.minimum_xyz) + (xyz + 0.5) * size
    return centers, size * 0.5


def offset_point_xyz(cells: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    centers, scale = voxel_centers_and_scale(cells)
    return centers + offsets * scale
