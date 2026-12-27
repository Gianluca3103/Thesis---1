"""Stage II diffusion backbones on radar-selected sites.

The legacy backbones use 64-channel, stride-2 LiDAR latents. Fine-grid SpConv
uses 256 channels at stride 1. Each predicts only on the supplied BXYZ sites.

TFDM has no visible license in its upstream repository. The implementation
here is independently written from the published mechanism and is therefore
identified as TFDM-derived, not the exact released TFDM system.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .fine_grid_latent import FINE_CHANNELS
from .minkowski_completion import (
    LATENT_CHANNELS, RADAR_CHANNELS, SparseLatentDenoiser, gather_codes,
)
from .point_offsets import RadarPointOffsetHead
from .sparse_geometry import GRID


SHARED_GRID_SPCONV = "spconv_unet_shared_grid"
FINE_GRID_SPCONV = "spconv_unet_fine_grid"
WIDE_SPCONV_WIDTHS = (128, 256, 512)

ARCHITECTURES = (
    "minkowski_unet", "spconv_unet", "trellis_transformer",
    "voxel_mamba", "tfdm_mamba",
)


def _validate(parents, noisy, faulty, radar, present, timestep, radar_channels,
              latent_channels=LATENT_CHANNELS, latent_stride=2, faulty_channels=None):
    n = len(parents)
    if (parents.shape != (n, 4) or noisy.shape != (n, latent_channels)
            or faulty.shape != (n, faulty_channels or latent_channels) or radar.shape != (n, radar_channels)
            or present.shape != (n,) or timestep.ndim != 1):
        raise ValueError("Benchmark inputs have different sites or channels")
    if n and (parents[:, 0].min() < 0 or parents[:, 0].max() >= len(timestep)):
        raise ValueError("Batch IDs differ from timesteps")
    if latent_stride > 1 and n and not bool((parents[:, 1:] % latent_stride == 0).all()):
        raise ValueError(f"Expected stride-{latent_stride} latent coordinates")


class CommonFusion(nn.Module):
    """The baseline's radar adapter, positional/time encoding and concatenation."""

    def __init__(self, radar_channels=RADAR_CHANNELS, output_channels=96, *,
                 latent_channels=LATENT_CHANNELS, latent_stride=2, radar_only=False,
                 lidar_adapter=False, diffusion_channels=None):
        super().__init__()
        if radar_only and lidar_adapter:
            raise ValueError("A LiDAR feature adapter requires faulty-LiDAR features")
        self.radar_channels = radar_channels
        self.latent_channels = latent_channels
        self.diffusion_channels = diffusion_channels or latent_channels
        self.latent_stride = latent_stride
        self.radar_only = radar_only
        self.extra_radar_adapter = None
        self.radar_adapter = nn.Sequential(
            nn.LayerNorm(radar_channels), nn.Linear(radar_channels, 64), nn.SiLU())
        self.lidar_adapter = (nn.Sequential(nn.LayerNorm(latent_channels),
                                           nn.Linear(latent_channels, 64), nn.SiLU())
                              if lidar_adapter else None)
        lidar_channels = 0 if radar_only else (64 if lidar_adapter else latent_channels)
        self.input = nn.Linear(self.diffusion_channels + lidar_channels + 64 + 1 + 3 + 16, output_channels)

    def use_radar_pair(self):
        """K repurposes H's second 64-channel adapter without changing initialization."""
        if self.lidar_adapter is None or self.latent_channels != self.radar_channels:
            raise ValueError("Radar pair requires the two equal-width sensor adapters")
        self.extra_radar_adapter = self.lidar_adapter
        self.lidar_adapter = None

    @torch.no_grad()
    def use_context_only(self):
        """R1 retains exactly the matching noisy, position and time columns from R2."""
        if self.latent_stride != 1 or self.extra_radar_adapter is None:
            raise ValueError("Context-only fusion requires a native-grid radar pair")
        previous = self.input
        self.radar_adapter = self.extra_radar_adapter = None
        self.radar_channels = 0
        self.input = nn.Linear(self.diffusion_channels + 3 + 16, previous.out_features,
                               device=previous.weight.device, dtype=previous.weight.dtype)
        self.input.weight.copy_(torch.cat((previous.weight[:, :self.diffusion_channels],
                                           previous.weight[:, -19:]), dim=1))
        self.input.bias.copy_(previous.bias)

    @staticmethod
    def time_features(timestep, noisy):
        phase = timestep.to(noisy.dtype) / 999.0
        frequencies = 2.0 ** torch.arange(8, device=noisy.device, dtype=noisy.dtype)
        angles = phase[..., None] * frequencies * math.pi
        return torch.cat((angles.sin(), angles.cos()), -1)

    def position_features(self, parents, noisy):
        return ((parents[:, 1:].to(noisy.dtype) + self.latent_stride / 2) /
                noisy.new_tensor(GRID.shape_zyx[::-1]) * 2 - 1)

    def forward(self, parents, noisy, faulty, radar, present, timestep):
        _validate(parents, noisy, faulty, radar, present, timestep,
                  self.radar_channels, self.diffusion_channels, self.latent_stride,
                  faulty_channels=self.latent_channels)
        if not len(parents):
            return noisy.new_empty((0, self.input.out_features))
        batch = parents[:, 0].long()
        time = self.time_features(timestep[batch], noisy)
        position = self.position_features(parents, noisy)
        if self.radar_channels == 0:
            return F.silu(self.input(torch.cat((noisy, position, time), 1)))
        if self.extra_radar_adapter is not None:
            latents = (noisy, self.extra_radar_adapter(radar))
            # Missing radar sites have zero codes. Never expose measured LiDAR presence.
            present = radar.ne(0).any(dim=1)
        else:
            if self.lidar_adapter is not None:
                faulty = self.lidar_adapter(faulty)
            latents = (noisy,) if self.radar_only else (noisy, faulty)
        features = torch.cat((*latents, self.radar_adapter(radar),
                              present[:, None].to(noisy.dtype), position,
                              time), 1)
        return F.silu(self.input(features))


def _aligned(source_sites, source_values, query_sites):
    if torch.equal(source_sites, query_sites):
        return source_values
    values, found = gather_codes(source_sites, source_values, query_sites)
    if not bool(found.all()):
        raise RuntimeError("Denoiser dropped active diffusion sites")
    return values


class SpConvUNet(nn.Module):
    """One-level sparse U-Net with the baseline's kernel/width topology."""

    def __init__(self, radar_channels=RADAR_CHANNELS):
        super().__init__()
        try:
            import spconv.pytorch as spconv
        except ImportError as exc:
            raise RuntimeError("Install the CUDA SpConv package") from exc
        self.spconv = spconv
        self.fusion = CommonFusion(radar_channels)
        self.stem = spconv.SubMConv3d(96, 96, 3, padding=1,
                                     indice_key="benchmark_stem")
        self.down = spconv.SparseConv3d(96, 128, 2, stride=2,
                                        indice_key="benchmark_down")
        self.middle = spconv.SubMConv3d(128, 128, 3, padding=1,
                                       indice_key="benchmark_middle")
        self.up = spconv.SparseInverseConv3d(128, 96, 2,
                                            indice_key="benchmark_down")
        self.refine = spconv.SubMConv3d(96, 96, 3, padding=1,
                                       indice_key="benchmark_refine")
        self.norm0 = nn.LayerNorm(96)
        self.norm1 = nn.LayerNorm(128)
        self.norm2 = nn.LayerNorm(96)
        self.head = nn.Linear(96, LATENT_CHANNELS)

    def forward(self, parents, noisy, faulty, radar, present, timestep):
        features = self.fusion(parents, noisy, faulty, radar, present, timestep)
        if not len(parents):
            return noisy
        compact = torch.cat((parents[:, :1], parents[:, [3, 2, 1]] // 2), 1)
        spatial_shape = tuple((int(size) + 1) // 2 for size in GRID.shape_zyx)
        sparse = self.spconv.SparseConvTensor(
            features, compact.int(), spatial_shape,
            batch_size=len(timestep))
        stem = self.stem(sparse)
        stem = stem.replace_feature(F.silu(self.norm0(stem.features)))
        hidden = self.down(stem)
        hidden = hidden.replace_feature(F.silu(self.norm1(hidden.features)))
        hidden = self.middle(hidden)
        hidden = hidden.replace_feature(F.silu(self.norm1(hidden.features)))
        raised = self.up(hidden)
        if not torch.equal(raised.indices, stem.indices):
            raised_xyz = torch.cat((raised.indices[:, :1],
                                    raised.indices[:, [3, 2, 1]]), 1)
            stem_xyz = torch.cat((stem.indices[:, :1],
                                  stem.indices[:, [3, 2, 1]]), 1)
            raised = stem.replace_feature(_aligned(raised_xyz,
                                                    raised.features, stem_xyz))
        raised = raised.replace_feature(
            F.silu(self.norm2(raised.features + stem.features)))
        refined = self.refine(raised)
        if not torch.equal(refined.indices, raised.indices):
            raise RuntimeError("SpConv refinement changed active sites")
        output = self.head(F.silu(self.norm2(refined.features + raised.features)))
        coarse_bxyz = torch.cat((refined.indices[:, :1],
                                 refined.indices[:, [3, 2, 1]] * 2), 1)
        return _aligned(coarse_bxyz, output, parents)


class SpConvGridUNet(nn.Module):
    """Sparse U-Net returning features on its input sites."""

    widths = (64, 128, 256, 256)

    def __init__(self, fusion: nn.Module, *, output_channels: int, latent_stride: int,
                 levels: int = 4, one_downsample: bool = False,
                 widths: tuple[int, ...] | None = None):
        super().__init__()
        if levels not in (3, 4):
            raise ValueError("SpConv U-Net supports three or four levels")
        try:
            import spconv.pytorch as spconv
        except ImportError as exc:
            raise RuntimeError("Install the CUDA SpConv package") from exc
        self.spconv = spconv
        self.latent_stride = latent_stride
        self.widths = self.widths[:levels] if widths is None else widths
        self.fusion = fusion
        transitions = list(zip(self.widths[:-1], self.widths[1:]))
        self.encoder = nn.ModuleList(
            spconv.SubMConv3d(width, width, 3, padding=1, indice_key=f"shared_encoder_{level}")
            for level, width in enumerate(self.widths))
        self.encoder_norm = nn.ModuleList(nn.LayerNorm(width) for width in self.widths)
        # A pointwise projection changes channels while keeping the second level's active sites.
        same_grid_level = 1 if one_downsample else -1
        self.down = nn.ModuleList(
            spconv.SubMConv3d(low, high, 1) if level == same_grid_level else
            spconv.SparseConv3d(low, high, 2, stride=2, indice_key=f"shared_down_{level}")
            for level, (low, high) in enumerate(transitions))
        self.up = nn.ModuleList(
            spconv.SubMConv3d(high, low, 1) if level == same_grid_level else
            spconv.SparseInverseConv3d(high, low, 2, indice_key=f"shared_down_{level}")
            for level, (low, high) in enumerate(transitions))
        self.decoder = nn.ModuleList(
            spconv.SubMConv3d(width, width, 3, padding=1, indice_key=f"shared_decoder_{level}")
            for level, width in enumerate(self.widths[:-1]))
        self.skip_norm = nn.ModuleList(nn.LayerNorm(width) for width in self.widths[:-1])
        self.decoder_norm = nn.ModuleList(nn.LayerNorm(width) for width in self.widths[:-1])
        self.head = nn.Linear(self.widths[0], output_channels)

    def forward_sites(self, parents, features, batch_size, *, compact=None, scene_maps=None):
        if not len(parents):
            return features.new_empty((0, self.head.out_features))
        reuse = compact is not None
        if compact is None:
            compact = torch.cat((parents[:, :1], parents[:, [3, 2, 1]] // self.latent_stride), 1)
        spatial_shape = tuple(size // self.latent_stride for size in GRID.shape_zyx)
        sparse = self.spconv.SparseConvTensor(
            features, compact.int(), spatial_shape, batch_size=batch_size)
        skips = []
        for level, (block, norm) in enumerate(zip(self.encoder, self.encoder_norm)):
            if level:
                sparse = self.down[level - 1](sparse)
            if scene_maps is not None:
                # Sample the frozen full-scene features in the actual SpConv row
                # order. Context never adds coordinates to the active graph.
                sparse = sparse.replace_feature(self.scene_residuals(
                    level, sparse.indices, scene_maps, sparse.features))
            encoded = block(sparse)
            sparse = encoded.replace_feature(F.silu(norm(encoded.features + sparse.features)))
            skips.append(sparse)

        for level in reversed(range(len(self.up))):
            skip = skips[level]
            raised = self.up[level](sparse)
            values = raised.features
            if not (reuse and raised.indices.is_set_to(skip.indices)) and not torch.equal(
                    raised.indices, skip.indices):
                values = _aligned(raised.indices[:, [0, 3, 2, 1]], values,
                                  skip.indices[:, [0, 3, 2, 1]])
            merged = skip.replace_feature(F.silu(self.skip_norm[level](values + skip.features)))
            refined = self.decoder[level](merged)
            sparse = refined.replace_feature(
                F.silu(self.decoder_norm[level](refined.features + merged.features)))

        if reuse and sparse.indices.is_set_to(compact):
            return self.head(sparse.features)
        output_sites = torch.cat((sparse.indices[:, :1],
                                  sparse.indices[:, [3, 2, 1]] * self.latent_stride), 1)
        return _aligned(output_sites, self.head(sparse.features), parents)


class SharedGridSpConvUNet(SpConvGridUNet):
    """Fuse the noisy LiDAR latent with measured LiDAR and radar features."""

    def __init__(self, *, latent_channels=LATENT_CHANNELS, latent_stride=2, levels: int = 4,
                 one_downsample: bool = False, radar_only: bool = False,
                 widths: tuple[int, ...] | None = None, lidar_adapter: bool = False,
                 diffusion_channels: int | None = None):
        diffusion_channels = diffusion_channels or latent_channels
        first_width = self.widths[0] if widths is None else widths[0]
        super().__init__(
            CommonFusion(radar_channels=latent_channels, output_channels=first_width,
                         latent_channels=latent_channels, latent_stride=latent_stride,
                         radar_only=radar_only, lidar_adapter=lidar_adapter,
                         diffusion_channels=diffusion_channels),
            output_channels=diffusion_channels, latent_stride=latent_stride, levels=levels,
            one_downsample=one_downsample, widths=widths)
        self.diffusion_channels = diffusion_channels
        if diffusion_channels != latent_channels:
            self.latent_compressor = nn.Linear(latent_channels, diffusion_channels, bias=False)
            self.latent_expander = nn.Linear(diffusion_channels, latent_channels, bias=False)
            nn.init.orthogonal_(self.latent_compressor.weight)
            with torch.no_grad():
                self.latent_expander.weight.copy_(self.latent_compressor.weight.T)

    def prepare_radar_rollout(self, parents, noisy, faulty, radar, present, schedule):
        """Reuse only the static inputs of this rollout, including position alone in R1."""
        f = self.fusion
        if (f.radar_channels and f.extra_radar_adapter is None) or f.latent_stride != 1:
            raise ValueError("Radar reuse requires K's native-grid radar pair")
        _validate(parents, noisy, faulty, radar, present, schedule[0],
                  f.radar_channels, f.diffusion_channels, f.latent_stride, f.latent_channels)
        static = f.position_features(parents, noisy)
        if f.radar_channels:
            static = torch.cat((f.extra_radar_adapter(radar), f.radar_adapter(radar),
                                radar.ne(0).any(dim=1, keepdim=True).to(noisy.dtype), static), 1)
        compact = parents[:, [0, 3, 2, 1]].int().contiguous()
        return f.time_features(schedule, noisy), static, compact

    def radar_step(self, parents, noisy, batch, time, static, compact, scene_maps=None):
        if not len(parents):
            return noisy
        features = F.silu(self.fusion.input(torch.cat((noisy, static, time[batch]), 1)))
        if scene_maps is None:
            return self.forward_sites(parents, features, len(time), compact=compact)
        return self.forward_sites(parents, features, len(time), compact=compact, scene_maps=scene_maps)

    def forward(self, parents, noisy, faulty, radar, present, timestep, scene_maps=None):
        features = self.fusion(parents, noisy, faulty, radar, present, timestep)
        if not len(parents):
            return noisy
        if scene_maps is None:
            return self.forward_sites(parents, features, len(timestep))
        return self.forward_sites(parents, features, len(timestep), scene_maps=scene_maps)


def _window_pack(coords: torch.Tensor, values: torch.Tensor, side: int = 4):
    """Pack sparse spatial windows; batch ID is part of every window key."""
    grid = torch.div(coords[:, 1:], side, rounding_mode="floor")
    key = torch.cat((coords[:, :1], grid), 1)
    _, inverse = torch.unique(key, dim=0, sorted=True,
                              return_inverse=True)
    order = torch.argsort(inverse, stable=True)
    sizes = torch.bincount(inverse, minlength=int(inverse.max()) + 1)
    beginnings = torch.cumsum(sizes, 0) - sizes
    slot = torch.arange(len(order), device=order.device) - beginnings[inverse[order]]
    maximum = side ** 3
    if int(sizes.max()) > maximum:
        raise RuntimeError("Duplicate active coordinates in sparse window")
    packed = values.new_zeros((len(sizes), maximum, values.shape[-1]))
    valid = torch.zeros((len(sizes), maximum), device=values.device,
                        dtype=torch.bool)
    packed[inverse[order], slot] = values[order]
    valid[inverse[order], slot] = True
    return packed, valid, inverse[order], slot, order


class AdaWindowBlock(nn.Module):
    """TRELLIS-style sparse self-attention, feed-forward and timestep modulation."""

    def __init__(self, width: int, heads: int = 8):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(width)
        self.feedforward = nn.Sequential(nn.Linear(width, width * 4), nn.GELU(),
                                         nn.Linear(width * 4, width))
        self.modulation = nn.Linear(width, width * 6)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, coords, values, time, *, window_side=4):
        packed, valid, groups, slots, order = _window_pack(coords, values,
                                                             window_side)
        time_packed, _, _, _, _ = _window_pack(coords, time, window_side)
        shift1, scale1, gate1, shift2, scale2, gate2 = (
            self.modulation(time_packed).chunk(6, dim=-1))
        query = self.norm1(packed) * (1 + scale1) + shift1
        attended, _ = self.attention(query, query, query,
                                     key_padding_mask=~valid,
                                     need_weights=False)
        packed = packed + gate1 * attended
        query = self.norm2(packed) * (1 + scale2) + shift2
        packed = packed + gate2 * self.feedforward(query)
        result = torch.empty_like(values)
        result[order] = packed[groups, slots]
        return result


class TrellisSparseTransformer(nn.Module):
    """Sparse-window attention and adaptive residual blocks on shared sites."""

    def __init__(self, radar_channels=RADAR_CHANNELS, width=160, depth=5):
        super().__init__()
        self.fusion = CommonFusion(radar_channels)
        self.in_projection = nn.Linear(96, width)
        self.position = nn.Sequential(nn.Linear(3, width), nn.SiLU(),
                                      nn.Linear(width, width))
        self.time = nn.Sequential(nn.Linear(16, width), nn.SiLU(),
                                  nn.Linear(width, width))
        self.blocks = nn.ModuleList(AdaWindowBlock(width) for _ in range(depth))
        self.output = nn.Sequential(nn.LayerNorm(width),
                                    nn.Linear(width, LATENT_CHANNELS))

    def forward(self, parents, noisy, faulty, radar, present, timestep):
        features = self.fusion(parents, noisy, faulty, radar, present, timestep)
        if not len(parents):
            return noisy
        coords = torch.cat((parents[:, :1], parents[:, 1:] // 2), 1).long()
        position = coords[:, 1:].to(features.dtype)
        position = position / position.new_tensor(GRID.shape_zyx[::-1])
        values = self.in_projection(features) + self.position(position)
        phase = timestep[parents[:, 0].long()].to(features.dtype) / 999.0
        frequency = 2 ** torch.arange(8, device=phase.device, dtype=phase.dtype)
        angle = phase[:, None] * frequency[None] * math.pi
        time = self.time(torch.cat((angle.sin(), angle.cos()), 1))
        for block in self.blocks:
            values = block(coords, values, time)
        return self.output(values)


def hilbert_indices(xyz: torch.Tensor, bits: int = 10) -> torch.Tensor:
    """Vectorized 3D Hilbert transpose transform (Skilling convention)."""
    if xyz.ndim != 2 or xyz.shape[1] != 3 or bool((xyz < 0).any()) or bool((xyz >= 2**bits).any()):
        raise ValueError("Hilbert coordinates exceed the configured cube")
    values = xyz.long().clone()
    mask = 1 << (bits - 1)
    q = mask
    while q > 1:
        p = q - 1
        for axis in range(3):
            flip = (values[:, axis] & q) != 0
            values[flip, 0] ^= p
            exchange = torch.where(flip, 0,
                                   (values[:, 0] ^ values[:, axis]) & p)
            values[:, 0] ^= exchange
            values[:, axis] ^= exchange
        q >>= 1
    for axis in (1, 2):
        values[:, axis] ^= values[:, axis - 1]
    correction = torch.zeros(len(values), device=values.device, dtype=torch.long)
    q = mask
    while q > 1:
        correction ^= torch.where((values[:, 2] & q) != 0,
                                  q - 1, 0)
        q >>= 1
    values ^= correction[:, None]
    result = torch.zeros(len(values), device=values.device, dtype=torch.long)
    for shift in range(bits - 1, -1, -1):
        for axis in range(3):
            result = (result << 1) | ((values[:, axis] >> shift) & 1)
    return result


def _serialized_order(coords: torch.Tensor) -> torch.Tensor:
    spatial = hilbert_indices(coords[:, 1:])
    key = (coords[:, 0].long() << 30) | spatial
    return torch.argsort(key, stable=True)


class MambaBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        try:
            from mamba_ssm import Mamba
        except ImportError as exc:
            raise RuntimeError("Install mamba-ssm with CUDA selective scan") from exc
        self.norm = nn.LayerNorm(width)
        self.mamba = Mamba(d_model=width, d_state=16, d_conv=4, expand=2)
        self.gate = nn.Linear(width, width)

    def forward(self, values: torch.Tensor, time: torch.Tensor,
                coords: torch.Tensor) -> torch.Tensor:
        result = torch.empty_like(values)
        for batch in coords[:, 0].unique(sorted=True):
            index = torch.where(coords[:, 0] == batch)[0]
            # Each scene is a separate sequence: no cross-scene state carryover.
            sequence = self.norm(values[index])
            update = self.mamba(sequence[None])[0]
            gate = torch.sigmoid(self.gate(time[index]))
            result[index] = values[index] + gate * update
        return result


class VoxelMambaDenoiser(nn.Module):
    """Hilbert-serialized bidirectional, dual-scale voxel state-space model."""

    def __init__(self, radar_channels=RADAR_CHANNELS, width=128):
        super().__init__()
        self.fusion = CommonFusion(radar_channels)
        self.in_projection = nn.Linear(96, width)
        self.position = nn.Linear(3, width)
        self.time = nn.Sequential(nn.Linear(1, width), nn.SiLU(),
                                  nn.Linear(width, width))
        self.fine_forward = MambaBlock(width)
        self.fine_reverse = MambaBlock(width)
        self.coarse = MambaBlock(width)
        self.combine = nn.Linear(width * 3, width)
        self.output = nn.Sequential(nn.LayerNorm(width),
                                    nn.Linear(width, LATENT_CHANNELS))

    def forward(self, parents, noisy, faulty, radar, present, timestep):
        features = self.fusion(parents, noisy, faulty, radar, present, timestep)
        if not len(parents):
            return noisy
        coords = torch.cat((parents[:, :1], parents[:, 1:] // 2), 1).long()
        order = _serialized_order(coords)
        sorted_coords = coords[order]
        time = self.time((timestep[sorted_coords[:, 0]].to(features.dtype) /
                          999.0)[:, None])
        normalized = (sorted_coords[:, 1:].to(features.dtype) /
                      features.new_tensor(GRID.shape_zyx[::-1]))
        values = self.in_projection(features[order]) + self.position(normalized)
        forward = self.fine_forward(values, time, sorted_coords)
        reverse = self.fine_reverse(values.flip(0), time.flip(0),
                                    sorted_coords.flip(0)).flip(0)
        coarse_coords = sorted_coords.clone()
        coarse_coords[:, 1:] //= 2
        unique, inverse = torch.unique(coarse_coords, dim=0, sorted=True,
                                       return_inverse=True)
        counts = torch.bincount(inverse, minlength=len(unique)).to(values.dtype)
        pooled = values.new_zeros((len(unique), values.shape[1]))
        pooled.index_add_(0, inverse, values)
        pooled /= counts[:, None]
        coarse_time = time.new_zeros((len(unique), time.shape[1]))
        coarse_time.index_add_(0, inverse, time)
        coarse_time /= counts[:, None]
        coarse_order = _serialized_order(unique)
        coarse_update = self.coarse(pooled[coarse_order],
                                    coarse_time[coarse_order], unique[coarse_order])
        restored = torch.empty_like(coarse_update)
        restored[coarse_order] = coarse_update
        output = self.output(self.combine(torch.cat(
            (forward, reverse, restored[inverse]), dim=1)))
        result = torch.empty_like(noisy)
        result[order] = output
        return result


class TFDMDerivedMambaDenoiser(nn.Module):
    """Independent TFDM-derived dual-latent Mamba with time-varying FFT context."""

    def __init__(self, radar_channels=RADAR_CHANNELS, width=128):
        super().__init__()
        self.fusion = CommonFusion(radar_channels)
        self.in_projection = nn.Linear(96, width)
        self.position = nn.Linear(3, width)
        self.time = nn.Sequential(nn.Linear(1, width), nn.SiLU(),
                                  nn.Linear(width, width))
        self.local = MambaBlock(width)
        self.global_scan = MambaBlock(width)
        self.frequency_gate = nn.Sequential(nn.Linear(width * 2, width),
                                            nn.SiLU(), nn.Linear(width, width))
        self.output = nn.Sequential(nn.LayerNorm(width),
                                    nn.Linear(width, LATENT_CHANNELS))

    def forward(self, parents, noisy, faulty, radar, present, timestep):
        features = self.fusion(parents, noisy, faulty, radar, present, timestep)
        if not len(parents):
            return noisy
        coords = torch.cat((parents[:, :1], parents[:, 1:] // 2), 1).long()
        order = _serialized_order(coords)
        sorted_coords = coords[order]
        phase = timestep[sorted_coords[:, 0]].to(features.dtype) / 999.0
        time = self.time(phase[:, None])
        normalized = (sorted_coords[:, 1:].to(features.dtype) /
                      features.new_tensor(GRID.shape_zyx[::-1]))
        values = self.in_projection(features[order]) + self.position(normalized)
        local = self.local(values, time, sorted_coords)
        context = torch.empty_like(local)
        for batch in sorted_coords[:, 0].unique(sorted=True):
            index = torch.where(sorted_coords[:, 0] == batch)[0]
            spectrum = torch.fft.rfft(local[index].float(), dim=0, norm="ortho")
            # Time controls frequency attenuation, without seeing clean targets.
            bins = torch.linspace(0, 1, len(spectrum), device=values.device)
            attenuation = torch.exp(-phase[index[0]] * bins * 4)
            signal = torch.fft.irfft(spectrum * attenuation[:, None],
                                      n=len(index), dim=0, norm="ortho")
            context[index] = signal.to(values.dtype)
        gate = torch.sigmoid(self.frequency_gate(torch.cat((local, time), 1)))
        global_values = self.global_scan(local + gate * context, time,
                                         sorted_coords)
        output = self.output(global_values)
        result = torch.empty_like(noisy)
        result[order] = output
        return result


def diffusion_to_lidar(model, latent):
    expander = getattr(model, "latent_expander", None)
    return expander(latent) if expander is not None else latent


def build_backbone(architecture: str, *, radar_channels=RADAR_CHANNELS,
                   width: int | None = None, spconv_levels: int = 4,
                   point_offsets: bool = False, spconv_one_downsample: bool = False,
                   radar_only: bool = False, spconv_wide: bool = False,
                   lidar_adapter: bool = False, spconv_initial_width: int | None = None,
                   diffusion_channels: int | None = None) -> nn.Module:
    if diffusion_channels is not None and (architecture != FINE_GRID_SPCONV or diffusion_channels != 128):
        raise ValueError("A 128-channel diffusion latent requires fine-grid SpConv")
    if lidar_adapter and (architecture != FINE_GRID_SPCONV or radar_only):
        raise ValueError("The LiDAR adapter requires fine-grid SpConv with faulty-LiDAR features")
    if spconv_wide and (architecture != FINE_GRID_SPCONV or spconv_levels != 3):
        raise ValueError("128/256/512 channels require three-level fine-grid SpConv")
    if spconv_initial_width is not None and (not spconv_wide or spconv_initial_width not in (64, 128, 192)):
        raise ValueError("An initial width of 64, 128, or 192 requires wide fine-grid SpConv")
    if radar_only and architecture != FINE_GRID_SPCONV:
        raise ValueError("Radar-only feature fusion requires fine-grid SpConv")
    if spconv_one_downsample and (architecture != FINE_GRID_SPCONV or spconv_levels != 3):
        raise ValueError("One downsample requires the three-level fine-grid SpConv U-Net")
    if point_offsets and architecture != FINE_GRID_SPCONV:
        raise ValueError("Radar point offsets require the stride-one fine-grid SpConv U-Net")
    if spconv_levels != 4 and architecture not in (SHARED_GRID_SPCONV, FINE_GRID_SPCONV):
        raise ValueError("Changing SpConv levels requires a shared-grid or fine-grid SpConv U-Net")
    if architecture == "minkowski_unet":
        if width is not None:
            raise ValueError("The Minkowski baseline topology is fixed")
        return SparseLatentDenoiser(radar_channels=radar_channels)
    if architecture == "spconv_unet":
        if width is not None:
            raise ValueError("SpConv width is fixed to match the Minkowski topology")
        return SpConvUNet(radar_channels=radar_channels)
    if architecture in (SHARED_GRID_SPCONV, FINE_GRID_SPCONV):
        if width is not None:
            raise ValueError("Shared-grid SpConv uses a fixed channel progression")
        if architecture == FINE_GRID_SPCONV:
            widths = WIDE_SPCONV_WIDTHS if spconv_wide else None
            if spconv_initial_width is not None:
                widths = (spconv_initial_width, *WIDE_SPCONV_WIDTHS[1:])
            model = SharedGridSpConvUNet(latent_channels=FINE_CHANNELS, latent_stride=1,
                                       levels=spconv_levels, one_downsample=spconv_one_downsample,
                                       radar_only=radar_only, lidar_adapter=lidar_adapter,
                                       widths=widths, diffusion_channels=diffusion_channels)
            if point_offsets:
                model.point_offset_head = RadarPointOffsetHead(model.diffusion_channels)
            return model
        return SharedGridSpConvUNet(levels=spconv_levels)
    if architecture == "trellis_transformer":
        return TrellisSparseTransformer(radar_channels=radar_channels,
                                        width=width or 160)
    if architecture == "voxel_mamba":
        return VoxelMambaDenoiser(radar_channels=radar_channels,
                                  width=width or 128)
    if architecture == "tfdm_mamba":
        return TFDMDerivedMambaDenoiser(radar_channels=radar_channels,
                                        width=width or 128)
    raise ValueError(f"Unknown architecture: {architecture}")
