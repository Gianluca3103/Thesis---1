"""Sparse voxel autoencoder adapted from MinkowskiEngine's generative decoder demo.

The upstream demo starts from a CAD class label. Here a learned sparse encoder
starts from VoD LiDAR occupancy. The legacy model decodes coarse coordinates.
The fine-grid model decodes one latent code per native voxel.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import math

import torch
from torch import nn
from torch.nn import functional as F

try:
    import MinkowskiEngine as ME
except ImportError as exc:
    ME = None
    _ME_ERROR = exc

from models.radar_lidar_stage2.fine_grid_latent import (
    FINE_CHANNELS, FINE_WIDTHS, FineVoxelEncoder, FineVoxelLatent,
)
from models.radar_lidar_stage2.sparse_geometry import GRID, gather_features


def _keys(coords: torch.Tensor) -> torch.Tensor:
    """Injective keys for valid BXYZ Stage-II coordinates."""
    x_size, y_size, z_size = GRID.shape_zyx[::-1]
    values = coords.long()
    return ((values[:, 0] * z_size + values[:, 3]) * y_size + values[:, 2]) * x_size + values[:, 1]


def _inside(coords: torch.Tensor) -> torch.Tensor:
    shape = coords.new_tensor(GRID.shape_zyx[::-1])
    return ((coords[:, 1:] >= 0) & (coords[:, 1:] < shape)).all(dim=1)


def _targets_at(candidates: torch.Tensor, fine: torch.Tensor, stride: int) -> torch.Tensor:
    coarse = fine.clone()
    coarse[:, 1:] = torch.div(coarse[:, 1:], stride, rounding_mode="floor") * stride
    target_keys = torch.unique(_keys(coarse))
    return _inside(candidates) & torch.isin(_keys(candidates), target_keys)


@dataclass
class Reconstruction:
    coordinates: torch.Tensor  # [N,4] BXYZ candidates, independent of target coordinates
    logits: torch.Tensor  # [N] occupancy scores on candidates
    loss: torch.Tensor | None
    latent_sites: int
    reachable_targets: int | None


class SparseVoxelAutoencoder(nn.Module):
    def __init__(self, *, width: int = 32, levels: int = 1):
        super().__init__()
        if ME is None:
            raise RuntimeError("MinkowskiEngine is required for this trial") from _ME_ERROR
        if width < 8 or levels not in (1, 2):
            raise ValueError("Use width >= 8 and one or two stride-2 levels")
        self.width, self.levels = width, levels
        encoder = [ME.MinkowskiConvolution(1, width, kernel_size=3, dimension=3),
                   ME.MinkowskiBatchNorm(width), ME.MinkowskiReLU()]
        for level in range(levels):
            cin, cout = width * 2**level, width * 2**(level + 1)
            encoder.extend((
                ME.MinkowskiConvolution(cin, cout, kernel_size=2, stride=2, dimension=3),
                ME.MinkowskiBatchNorm(cout), ME.MinkowskiReLU(),
                ME.MinkowskiConvolution(cout, cout, kernel_size=3, dimension=3),
                ME.MinkowskiBatchNorm(cout), ME.MinkowskiReLU(),
            ))
        self.encoder = nn.Sequential(*encoder)
        self.decoder = nn.ModuleList()
        self.classifier = nn.ModuleList()
        for level in reversed(range(levels)):
            cin, cout = width * 2**(level + 1), width * 2**level
            self.decoder.append(nn.Sequential(
                ME.MinkowskiGenerativeConvolutionTranspose(
                    cin, cout, kernel_size=2, stride=2, dimension=3),
                ME.MinkowskiBatchNorm(cout), ME.MinkowskiReLU(),
                ME.MinkowskiConvolution(cout, cout, kernel_size=3, dimension=3),
                ME.MinkowskiBatchNorm(cout), ME.MinkowskiReLU(),
            ))
            self.classifier.append(ME.MinkowskiConvolution(
                cout, 1, kernel_size=1, bias=True, dimension=3))
        self.pruning = ME.MinkowskiPruning()

    def encode(self, fine: torch.Tensor):
        if fine.ndim != 2 or fine.shape[1] != 4 or not bool(_inside(fine).all()):
            raise ValueError("Expected in-grid BXYZ LiDAR voxel coordinates")
        features = torch.ones((len(fine), 1), dtype=torch.float32, device=fine.device)
        source = ME.SparseTensor(features=features, coordinates=fine.int())
        latent = self.encoder(source)
        # A fresh coordinate manager prevents the decoder from consulting the
        # input-resolution coordinate map left behind by the encoder.
        return ME.SparseTensor(features=latent.F, coordinates=latent.C,
                               tensor_stride=latent.tensor_stride)

    def decode(self, latent, *, fine_targets: torch.Tensor | None = None,
               threshold: float = 0.5) -> Reconstruction:
        if not 0 < threshold < 1:
            raise ValueError("Occupancy threshold must be strictly between 0 and 1")
        state = latent
        losses = []
        reachable = None
        cutoff = math.log(threshold / (1 - threshold))
        for index, (block, classifier) in enumerate(zip(self.decoder, self.classifier)):
            state = block(state)
            logits = classifier(state).F[:, 0]
            coordinates = state.C
            if fine_targets is not None:
                labels = _targets_at(coordinates, fine_targets, state.tensor_stride[0])
                losses.append(F.binary_cross_entropy_with_logits(logits, labels.float()))
                if index == self.levels - 1:
                    reachable = int(labels.sum().item())
            if index < self.levels - 1:
                keep = _inside(coordinates) & (logits.detach() >= cutoff)
                if self.training and fine_targets is not None:
                    keep |= labels
                if not bool(keep.any()):
                    valid = _inside(coordinates)
                    if not bool(valid.any()):
                        raise RuntimeError("Generative decoder produced no in-grid candidates")
                    keep[torch.argmax(logits.detach().masked_fill(~valid, -torch.inf))] = True
                state = self.pruning(state, keep)
        return Reconstruction(coordinates, logits,
                              torch.stack(losses).mean() if losses else None,
                              latent.F.shape[0], reachable)

    def forward(self, fine: torch.Tensor, *, threshold: float = 0.5) -> Reconstruction:
        latent = self.encode(fine)
        # Targets supervise BCE only. In eval mode they never force a decoder
        # coordinate to survive; inference can call decode(latent) without them.
        return self.decode(latent, fine_targets=fine, threshold=threshold)


class FineVoxelAutoencoder(nn.Module):
    """Encode and decode 256 features per voxel at the Stage II resolution."""

    width = FINE_WIDTHS[0]
    levels = 0
    latent_stride = 1

    def __init__(self):
        super().__init__()
        self.encoder = FineVoxelEncoder(1)
        self.decoder = nn.Sequential(
            nn.Linear(FINE_CHANNELS, 128), nn.SiLU(),
            nn.Linear(128, 64), nn.SiLU(),
            nn.Linear(64, 1),
        )
        self.register_buffer("child_offsets", torch.tensor(list(product((0, 1), repeat=3))),
                             persistent=False)

    def encode(self, fine: torch.Tensor) -> FineVoxelLatent:
        if fine.ndim != 2 or fine.shape[1] != 4 or not bool(_inside(fine).all()):
            raise ValueError("Expected in-grid BXYZ LiDAR voxel coordinates")
        features = torch.ones((len(fine), 1), device=fine.device)
        return self.encoder(fine, features)

    def decode_codes(self, coordinates: torch.Tensor, codes: torch.Tensor,
                     *, occupancy_dropout: float = 0.0) -> Reconstruction:
        if codes.shape != (len(coordinates), FINE_CHANNELS) or not bool(_inside(coordinates).all()):
            raise ValueError("Invalid fine-grid latent coordinates or features")
        if occupancy_dropout:
            features = self.decoder[:-1](codes)
            # Stage-II training opts in while the decoder stays frozen in eval mode.
            logits = self.decoder[-1](F.dropout(features, p=occupancy_dropout, training=True))
        else:
            logits = self.decoder(codes)
        return Reconstruction(coordinates, logits.squeeze(1), None,
                              len(coordinates), None)

    def decode(self, latent: FineVoxelLatent, *, fine_targets: torch.Tensor | None = None,
               threshold: float = 0.5) -> Reconstruction:
        if not 0 < threshold < 1:
            raise ValueError("Occupancy threshold must be strictly between 0 and 1")
        # Empty siblings provide occupancy negatives for the zero code used by Stage II.
        blocks = latent.C.clone()
        blocks[:, 1:] = blocks[:, 1:] // 2 * 2
        blocks = torch.unique(blocks, dim=0)
        xyz = blocks[:, None, 1:] + self.child_offsets.to(blocks.dtype)[None]
        batch = blocks[:, :1].expand(-1, len(self.child_offsets)).reshape(-1, 1)
        candidates = torch.cat((batch, xyz.reshape(-1, 3)), dim=1)
        codes, _ = gather_features(latent.C[:, [0, 3, 2, 1]], latent.F,
                                   candidates[:, [0, 3, 2, 1]], GRID.shape_zyx)
        output = self.decode_codes(candidates, codes)
        output.latent_sites = len(latent.C)
        if fine_targets is not None:
            labels = _targets_at(candidates, fine_targets, 1)
            output.loss = (F.binary_cross_entropy_with_logits(output.logits, labels.float())
                           if len(labels) else output.logits.sum())
            output.reachable_targets = int(labels.sum())
        return output

    def forward(self, fine: torch.Tensor, *, threshold: float = 0.5) -> Reconstruction:
        return self.decode(self.encode(fine), fine_targets=fine, threshold=threshold)


def build_lidar_autoencoder(*, width: int, levels: int) -> nn.Module:
    if levels == 0:
        if width != FineVoxelAutoencoder.width:
            raise ValueError("The fine-grid LiDAR autoencoder uses widths 64, 128, 256")
        return FineVoxelAutoencoder()
    return SparseVoxelAutoencoder(width=width, levels=levels)
