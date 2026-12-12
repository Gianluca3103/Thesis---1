"""Sparse features on the native Stage II voxel grid."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from models.radar_lidar_stage1.config import VoxelGrid
from .sparse_geometry import GRID


FINE_WIDTHS = (64, 128, 256)
FINE_CHANNELS = FINE_WIDTHS[-1]
FINE_GRID = VoxelGrid(GRID.minimum_xyz, GRID.maximum_xyz, GRID.voxel_xyz)


class FineVoxelLatent(NamedTuple):
    C: torch.Tensor  # BXYZ voxel indices at stride 1
    F: torch.Tensor


class FineVoxelEncoder(nn.Module):
    """Apply sparse context convolutions without changing the sites."""

    def __init__(self, input_channels: int):
        super().__init__()
        import MinkowskiEngine as ME

        self.sparse_tensor = ME.SparseTensor
        self.layers = nn.ModuleList(
            ME.MinkowskiConvolution(incoming, outgoing, kernel_size=3, dimension=3)
            for incoming, outgoing in zip((input_channels, *FINE_WIDTHS[:-1]), FINE_WIDTHS))
        self.norms = nn.ModuleList(nn.LayerNorm(width) for width in FINE_WIDTHS)

    def forward(self, coordinates: torch.Tensor, features: torch.Tensor) -> FineVoxelLatent:
        if not len(coordinates):
            return FineVoxelLatent(coordinates, features.new_empty((0, FINE_CHANNELS)))
        sparse = self.sparse_tensor(features=features, coordinates=coordinates.int())
        for layer, norm in zip(self.layers, self.norms):
            sparse = layer(sparse)
            sparse = self.sparse_tensor(features=F.silu(norm(sparse.F)),
                                        coordinate_map_key=sparse.coordinate_map_key,
                                        coordinate_manager=sparse.coordinate_manager)
        return FineVoxelLatent(sparse.C, sparse.F)
