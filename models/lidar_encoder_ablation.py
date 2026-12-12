"""PointNet++ and VoxelNet LiDAR encoders for one frozen voxel decoder.

Both encoders receive every clean occupied Stage-II voxel and emit the same
64-channel stride-2 latent layout for the frozen decoder.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from models.radar_lidar_stage2.fine_grid_latent import FINE_WIDTHS, FineVoxelEncoder
from models.radar_lidar_stage2.sparse_geometry import GRID
from scripts.radar_encoder_ablation import (
    SetAbstraction, VoxelFeatureLayer, farthest_points, gather,
)


def parent_sites(fine: torch.Tensor) -> torch.Tensor:
    """Unique BXYZ stride-2 coordinates supported by clean input voxels."""
    if fine.ndim != 2 or fine.shape[1] != 4 or not len(fine):
        raise ValueError("Expected nonempty BXYZ fine coordinates")
    parents = fine.int().clone()
    parents[:, 1:] = torch.div(parents[:, 1:], 2, rounding_mode="floor") * 2
    return torch.unique(parents, dim=0, sorted=True)


def voxel_centers(fine: torch.Tensor) -> torch.Tensor:
    lower = fine.new_tensor(GRID.minimum_xyz, dtype=torch.float32)
    size = fine.new_tensor(GRID.voxel_xyz, dtype=torch.float32)
    return lower + (fine[:, 1:].float() + 0.5) * size


def parent_centers(parents: torch.Tensor) -> torch.Tensor:
    lower = parents.new_tensor(GRID.minimum_xyz, dtype=torch.float32)
    size = parents.new_tensor(GRID.voxel_xyz, dtype=torch.float32)
    return lower + (parents[:, 1:].float() + 1.0) * size


class PointNetPPLatentEncoder(nn.Module):
    """Two set-abstraction scales and feature propagation to all parent sites."""

    def __init__(self, width: int):
        super().__init__()
        self.sa1 = SetAbstraction(1, width, (0.5, 1.0), (16, 32))
        self.sa2 = SetAbstraction(width, 2 * width, (1.0, 2.0), (16, 32))
        self.project = nn.Sequential(nn.Linear(3 * width, width), nn.ReLU(),
                                     nn.Linear(width, 64))

    def forward(self, fine: torch.Tensor, parents: torch.Tensor) -> torch.Tensor:
        features = []
        for batch in parents[:, 0].unique(sorted=True):
            source = voxel_centers(fine[fine[:, 0] == batch])[None]
            query = parent_centers(parents[parents[:, 0] == batch])[None]
            first = self.sa1(source, torch.ones((*source.shape[:2], 1),
                                                device=source.device), query)
            coarse_index = farthest_points(query.detach(),
                                           max(1, math.ceil(query.shape[1] / 4)))
            coarse_xyz = gather(query, coarse_index)
            coarse = self.sa2(query, first, coarse_xyz)
            distances, nearest = torch.cdist(query, coarse_xyz).topk(
                min(3, coarse_xyz.shape[1]), largest=False)
            weights = distances.clamp_min(1e-5).reciprocal()
            weights = weights / weights.sum(-1, keepdim=True)
            propagated = (gather(coarse, nearest) * weights[..., None]).sum(2)
            features.append(self.project(torch.cat((first, propagated), -1))[0])
        return torch.cat(features, 0)


class VoxelNetLatentEncoder(nn.Module):
    """Voxel feature encoding followed by sparse 3D context convolutions."""

    def __init__(self, width: int):
        super().__init__()
        try:
            import MinkowskiEngine as ME
        except ImportError as exc:
            raise RuntimeError("VoxelNet requires MinkowskiEngine") from exc
        self.vfe1 = VoxelFeatureLayer(7, width)
        self.vfe2 = VoxelFeatureLayer(width, width)
        self.context = nn.Sequential(
            ME.MinkowskiConvolution(width, width, 3, dimension=3),
            ME.MinkowskiBatchNorm(width), ME.MinkowskiReLU(),
            ME.MinkowskiConvolution(width, width, 3, dimension=3),
            ME.MinkowskiBatchNorm(width), ME.MinkowskiReLU())
        self.project = nn.Linear(width, 64)

    def forward(self, fine: torch.Tensor, parents: torch.Tensor) -> torch.Tensor:
        import MinkowskiEngine as ME
        parent_of_fine = fine.clone()
        parent_of_fine[:, 1:] = torch.div(fine[:, 1:], 2,
                                         rounding_mode="floor") * 2
        # Both arrays are sorted by torch.unique.
        unique, inverse = torch.unique(parent_of_fine, dim=0,
                                       return_inverse=True, sorted=True)
        center = parent_centers(unique)[inverse]
        xyz = voxel_centers(fine)
        relative = (xyz - center) / xyz.new_tensor(GRID.voxel_xyz)
        normalized = (xyz - xyz.new_tensor(GRID.minimum_xyz)) / xyz.new_tensor(
            tuple(b - a for a, b in zip(GRID.minimum_xyz, GRID.maximum_xyz)))
        point_input = torch.cat((normalized, relative,
                                 torch.ones((len(fine), 1), device=xyz.device)), 1)
        point, _ = self.vfe1(point_input, inverse, len(unique))
        _, voxel_features = self.vfe2(point, inverse, len(unique))
        sparse = ME.SparseTensor(features=voxel_features,
                                 coordinates=unique.int(), tensor_stride=(2, 2, 2))
        sparse = self.context(sparse)
        values = sparse.features_at_coordinates(parents.float())
        return self.project(values)


class LidarLatentEncoder(nn.Module):
    def __init__(self, variant: str, width: int = 128, *, fine_grid: bool = False):
        super().__init__()
        if width < 16 or width % 2:
            raise ValueError("Width must be an even integer >= 16")
        if fine_grid:
            if variant != "voxelnet" or width != FINE_WIDTHS[0]:
                raise ValueError("The fine-grid LiDAR encoder uses the voxel branch at width 64")
            self.encoder = FineVoxelEncoder(1)
        elif variant == "pointnetpp":
            self.encoder = PointNetPPLatentEncoder(width)
        elif variant == "voxelnet":
            self.encoder = VoxelNetLatentEncoder(width)
        else:
            raise ValueError(variant)
        self.variant, self.width = variant, width
        self.fine_grid = fine_grid

    def forward(self, fine: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.fine_grid:
            features = torch.ones((len(fine), 1), device=fine.device)
            return self.encoder(fine, features)
        parents = parent_sites(fine)
        return parents, self.encoder(fine, parents)
