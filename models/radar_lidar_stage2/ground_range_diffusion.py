"""LiDAR-only diffusion of range corrections around a RANSAC surface."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .ground_spconv_diffusion import GroundSpConvUNet


class ConvBlock(nn.Sequential):
    def __init__(self, input_channels: int, channels: int):
        super().__init__(
            nn.Conv2d(input_channels, channels, 3, padding=1), nn.GroupNorm(4, channels),
            nn.SiLU(), nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(4, channels), nn.SiLU())


class GroundRangeUNet(nn.Module):
    def __init__(self, width: int = 24):
        super().__init__()
        if width < 4 or width % 4:
            raise ValueError("U-Net width must be a positive multiple of four")
        # Five conditioning maps, noisy correction, and three timestep channels.
        self.encoder0 = ConvBlock(9, width)
        self.encoder1 = ConvBlock(width, width * 2)
        self.center = ConvBlock(width * 2, width * 4)
        self.decoder1 = ConvBlock(width * 6, width * 2)
        self.decoder0 = ConvBlock(width * 3, width)
        self.noise = nn.Conv2d(width, 1, 1)
        self.geometry = nn.Sequential(ConvBlock(6, width), nn.Conv2d(width, 4, 1))

    def forward(self, noisy: torch.Tensor, condition: torch.Tensor,
                time: torch.Tensor) -> torch.Tensor:
        angle = math.pi * time
        embedding = torch.stack((time, angle.sin(), angle.cos()), dim=1)
        embedding = embedding[..., None, None].expand(-1, -1, *noisy.shape[2:])
        high = self.encoder0(torch.cat((noisy, condition, embedding), dim=1))
        medium = self.encoder1(F.avg_pool2d(high, 2))
        center = self.center(F.avg_pool2d(medium, 2))
        decoded = self.decoder1(torch.cat((
            F.interpolate(center, size=medium.shape[2:], mode="bilinear",
                          align_corners=False), medium), dim=1))
        decoded = self.decoder0(torch.cat((
            F.interpolate(decoded, size=high.shape[2:], mode="bilinear",
                          align_corners=False), high), dim=1))
        return self.noise(decoded)

    def decode(self, correction: torch.Tensor, condition: torch.Tensor):
        geometry = self.geometry(torch.cat((correction, condition), dim=1))
        return geometry[:, :1], 0.25 * geometry[:, 1:].tanh()


def build_ground_model(backbone: str, width: int, *, spconv_levels: int = 4) -> nn.Module:
    if backbone == "dense":
        if spconv_levels != 4:
            raise ValueError("Changing SpConv levels requires the ground SpConv backbone")
        return GroundRangeUNet(width)
    if backbone == "spconv" and width == GroundSpConvUNet.base_width:
        return GroundSpConvUNet(levels=spconv_levels)
    raise ValueError("Ground SpConv uses a fixed channel progression starting at width 64")


def alpha_schedule(device: torch.device, timesteps: int = 1000) -> torch.Tensor:
    # Cosine schedule with bounded betas, as in the other Stage II denoisers.
    time = torch.linspace(0, 1, timesteps + 1, dtype=torch.float64, device=device)
    cumulative = ((time + 0.008) / 1.008 * math.pi / 2).cos().square()
    betas = (1 - cumulative[1:] / cumulative[:-1]).clamp(1e-5, 0.999)
    return (1 - betas).cumprod(0).float()


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (values * mask).sum() / mask.expand_as(values).sum().clamp_min(1)


def _denoised(noisy: torch.Tensor, estimate: torch.Tensor,
              alpha: torch.Tensor) -> torch.Tensor:
    return ((noisy - (1 - alpha).sqrt() * estimate) / alpha.sqrt()).clamp(-1, 1)


def _prediction(model, noisy, condition, time, spatial):
    if spatial is None:
        return model(noisy, condition, time), {}
    estimate, per_ray = model(noisy, condition, time, spatial=spatial)
    return estimate, {"spatial": spatial, "per_ray": per_ray}


def diffusion_losses(model: nn.Module, condition: torch.Tensor,
                     candidate: torch.Tensor, residual: torch.Tensor,
                     positive: torch.Tensor, target_offset: torch.Tensor,
                     schedule: torch.Tensor, *, bce_weight: float,
                     offset_weight: float, mse_weight: float = 1.0,
                     generator: torch.Generator | None = None,
                     spatial=None):
    batch = len(condition)
    step = torch.randint(len(schedule), (batch,), device=condition.device, generator=generator)
    noise = torch.randn(residual.shape, device=residual.device, generator=generator)
    alpha = schedule[step, None, None, None]
    noisy = (alpha.sqrt() * residual + (1 - alpha).sqrt() * noise) * candidate
    predicted_noise, geometry = _prediction(
        model, noisy, condition, step / (len(schedule) - 1), spatial)
    # Empty candidate rays use zero clean correction. The occupancy head learns
    # which rays actually represent ground, including those near other surfaces.
    mse = _masked_mean((predicted_noise - noise).square(), candidate)
    correction = _denoised(noisy, predicted_noise, alpha) * candidate
    # Keep the decoded correction in the forward pass. Scale the backward path
    # to cancel the 1/sqrt(alpha) gain in the one-step estimate at high noise.
    decoded_correction = correction.detach() + alpha.sqrt() * (correction - correction.detach())
    logits, offset = model.decode(decoded_correction, condition, **geometry)
    bce = _masked_mean(F.binary_cross_entropy_with_logits(
        logits, positive.float(), reduction="none"), candidate)
    position = F.smooth_l1_loss(offset, target_offset, beta=0.05, reduction="none")
    offset_loss = _masked_mean(position, positive)
    return {"mse": mse, "bce": bce, "offset": offset_loss,
            "loss": mse_weight * mse + bce_weight * bce + offset_weight * offset_loss}


@torch.no_grad()
def reconstruct(model: nn.Module, condition: torch.Tensor,
                candidate: torch.Tensor, schedule: torch.Tensor, *, steps: int,
                initial_noise: torch.Tensor, spatial=None):
    """DDIM reconstruction from Gaussian noise using only inference inputs."""
    if not 2 <= steps <= len(schedule):
        raise ValueError(f"Sampling requires 2 to {len(schedule)} steps")
    if initial_noise.shape != candidate.shape:
        raise ValueError("Expected one noise sample per candidate-map pixel")
    noisy = initial_noise * candidate
    selected = torch.linspace(len(schedule) - 1, 0, steps).round().long().tolist()
    for index, step in enumerate(selected):
        time = condition.new_full((len(condition),), step / (len(schedule) - 1))
        estimate, geometry = _prediction(model, noisy, condition, time, spatial)
        correction = _denoised(noisy, estimate, schedule[step]) * candidate
        if index + 1 < steps:
            following = schedule[selected[index + 1]]
            noisy = (following.sqrt() * correction + (1 - following).sqrt() * estimate) * candidate
    logits, offsets = model.decode(correction, condition, **geometry)
    return correction, logits.sigmoid(), offsets
