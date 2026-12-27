"""Full-view context for measured LiDAR and independent radar conditioning."""

import torch
from torch import nn
import torch.nn.functional as F

from models.radar_lidar_stage2.sparse_geometry import GRID


CHANNELS = (8, 32, 128)
RADAR_CONTEXTS = ("R1", "R2")
VERSION = "aura_scene_context_v1"
TAG = "aeva20_5_5_100_x0_scene_encoder"


def indices(bxyz):
    return tuple(bxyz[:, [0, 3, 2, 1]].long().unbind(1))


def target_grid(cells, batch_size, shape=GRID.shape_zyx):
    mask = torch.zeros((batch_size, *shape), device=cells.device, dtype=torch.bool)
    mask[indices(cells)] = True
    return mask


class SceneEncoder(nn.Module):
    """Encode all measured VoxelNet sites. The bottleneck mixes the entire view."""

    def __init__(self, shape=GRID.shape_zyx):
        super().__init__()
        self.shape = tuple(shape)
        if any(n % 4 for n in self.shape):
            raise ValueError("The scene dimensions must be multiples of four")
        self.project = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 8), nn.SiLU())
        self.fine = nn.Conv3d(8, 8, 3, padding=1)
        self.mid = nn.Sequential(nn.Conv3d(8, 32, 2, stride=2), nn.SiLU())
        self.coarse = nn.Sequential(nn.Conv3d(32, 96, 2, stride=2), nn.SiLU())
        # Preserve sector and height information while linking disconnected sites.
        self.scene = nn.Sequential(nn.AdaptiveAvgPool3d((2, 4, 4)), nn.Flatten(),
                                   nn.LayerNorm(96 * 32), nn.Linear(96 * 32, 32), nn.SiLU())

    def encode(self, source, codes, batch_size):
        projected = self.project(codes)
        grid = projected.new_zeros((batch_size, *self.shape, 8))
        grid[indices(source)] = projected
        grid = grid.permute(0, 4, 1, 2, 3)
        fine = grid + F.silu(self.fine(grid))
        mid = self.mid(fine)
        coarse = self.coarse(mid)
        summary = self.scene(coarse)[:, :, None, None, None]
        coarse = torch.cat((coarse, summary.expand(-1, -1, *coarse.shape[2:])), dim=1)
        return fine, mid, coarse


class SceneAutoencoder(SceneEncoder):
    """The pretrained LiDAR codec keeps its original state-dict keys."""

    def __init__(self, shape=GRID.shape_zyx):
        super().__init__(shape)
        self.decoder = nn.Sequential(nn.ConvTranspose3d(128, 32, 2, stride=2), nn.SiLU(),
                                     nn.ConvTranspose3d(32, 1, 2, stride=2))
        nn.init.constant_(self.decoder[-1].bias, -3.)

    def decode(self, bottleneck):
        # One logit per physical cell, including every empty location.
        return self.decoder(bottleneck).squeeze(1)


def load_context(path, manifest, voxel_sha, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    identity = saved["identity"]
    if (identity["version"], identity["manifest_sha256"], identity["voxel_sha256"]) != (
            VERSION, manifest, voxel_sha):
        raise ValueError(f"Different scene architecture, cache or faulty LiDAR VoxelNet in {path}")
    model = SceneAutoencoder()
    model.load_state_dict(saved["model"])
    return model.to(device).eval().requires_grad_(False)


class SceneResiduals(nn.Module):
    """B uses the complete scene bottleneck. C also uses both finer maps."""

    def __init__(self, variant, widths):
        super().__init__()
        if variant not in ("B", "C") or tuple(widths) != (64, 128, 256):
            raise ValueError("Full-view LiDAR requires context B/C and K's three resolutions")
        self.variant = variant
        self.adapters = nn.ModuleDict()
        # Coarse first so B and C have identical initial coarse projections.
        for level in ([2] if variant == "B" else [2, 1, 0]):
            projection = nn.Linear(CHANNELS[level], widths[level], bias=False)
            nn.init.zeros_(projection.weight)
            self.adapters[str(level)] = nn.Sequential(nn.LayerNorm(CHANNELS[level]), projection)

    def forward(self, level, coords_bzyx, maps, features):
        if str(level) not in self.adapters:
            return features
        grid = maps[level].permute(0, 2, 3, 4, 1)
        local = grid[tuple(coords_bzyx.long().unbind(1))]
        return features + self.adapters[str(level)](local).to(features.dtype)


class DualContext(nn.Module):
    """Train a radar pyramid from all filtered sites. Only query existing U-Net coordinates."""

    def __init__(self, variant, widths, shape=GRID.shape_zyx):
        super().__init__()
        if variant not in RADAR_CONTEXTS:
            raise ValueError(f"Unknown radar context experiment {variant}")
        self.variant = variant
        self.lidar_enabled = True
        self.lidar = SceneResiduals("C", widths)
        self.radar_encoder = SceneEncoder(shape)
        self.radar = SceneResiduals("C", widths)

    def prepare_radar(self, radar, lidar_maps, batch_size):
        # Called outside frozen VoxelNet preparation and the four checkpointed passes.
        # The same differentiable maps serve every pass of this one rollout.
        if radar.direct.shape[1] != (0 if self.variant == "R1" else 256):
            raise ValueError("Radar input and context experiment disagree")
        radar_maps = self.radar_encoder.encode(radar.coords, radar.features, batch_size)
        return radar.direct, (lidar_maps, radar_maps)

    def forward(self, level, coords_bzyx, maps, features):
        lidar_maps, radar_maps = maps
        if self.lidar_enabled:
            features = self.lidar(level, coords_bzyx, lidar_maps, features)
        return self.radar(level, coords_bzyx, radar_maps, features)
