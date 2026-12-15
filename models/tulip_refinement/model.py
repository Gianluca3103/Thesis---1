"""Same-resolution adaptation of TULIP's rectangular Swin U-Net.

Based on ethz-asl/TULIP, revision 76203bfe75dfb50a5d8d07af0196f8296f243cda.
See TULIP-LICENSE.md for the upstream MIT terms.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .geometry import CHANNELS


PATCH = (1, 4)
WINDOW = (2, 8)


def windows(x):
    b, h, w, c = x.shape
    wy, wx = WINDOW
    return x.reshape(b, h // wy, wy, w // wx, wx, c).permute(0, 1, 3, 2, 4, 5).reshape(
        b, (h // wy) * (w // wx), wy * wx, c)


def unwindow(x, h, w):
    b, _, _, c = x.shape
    wy, wx = WINDOW
    return x.reshape(b, h // wy, w // wx, wy, wx, c).permute(0, 1, 3, 2, 4, 5).reshape(b, h, w, c)


def shifted_mask(h, w):
    wy, wx = WINDOW
    sy, sx = wy // 2, wx // 2
    regions = torch.zeros(1, h, w, 1, dtype=torch.int64)
    for i, ys in enumerate((slice(None, -wy), slice(-wy, -sy), slice(-sy, None))):
        for j, xs in enumerate((slice(None, -wx), slice(-wx, -sx), slice(-sx, None))):
            regions[:, ys, xs, :] = i * 3 + j
    labels = windows(regions)[0, :, :, 0]
    return labels[:, :, None] != labels[:, None, :]


class SwinBlock(nn.Module):
    """TULIP's pre-norm dot-product attention with rectangular relative bias."""

    def __init__(self, width, heads, shape, shift, drop_path):
        super().__init__()
        self.heads = heads
        self.shift = (WINDOW[0] // 2, WINDOW[1] // 2) if shift else None
        self.drop_path = drop_path
        self.norm1 = nn.LayerNorm(width, eps=1e-6)
        self.norm2 = nn.LayerNorm(width, eps=1e-6)
        self.qkv = nn.Linear(width, width * 3)
        self.out = nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, width * 4), nn.GELU(), nn.Linear(width * 4, width))
        y, x = WINDOW
        self.relative_bias = nn.Parameter(torch.empty((2 * y - 1) * (2 * x - 1), heads))
        nn.init.trunc_normal_(self.relative_bias, std=0.02)
        coords = torch.stack(torch.meshgrid(torch.arange(y), torch.arange(x), indexing="ij")).flatten(1)
        offsets = coords[:, :, None] - coords[:, None, :]
        self.register_buffer("relative_indices",
                             (offsets[0] + y - 1) * (2 * x - 1) + offsets[1] + x - 1,
                             persistent=False)
        self.register_buffer("mask", shifted_mask(*shape) if shift else None, persistent=False)

    def residual(self, x):
        if self.training and self.drop_path:
            p = 1 - self.drop_path
            x = x * (torch.rand((len(x), 1, 1, 1), device=x.device) < p) / p
        return x

    def forward(self, x):
        b, h, w, c = x.shape
        value = self.norm1(x)
        if self.shift:
            value = torch.roll(value, shifts=tuple(-s for s in self.shift), dims=(1, 2))
        value = windows(value)
        nw, tokens = value.shape[1:3]
        qkv = self.qkv(value).reshape(b, nw, tokens, 3, self.heads, c // self.heads)
        q, k, v = qkv.permute(3, 0, 1, 4, 2, 5).unbind()
        scores = (q * ((c // self.heads) ** -0.5)) @ k.transpose(-2, -1)
        bias = self.relative_bias[self.relative_indices].permute(2, 0, 1).to(scores.dtype)
        scores = scores + bias[None, None]
        if self.mask is not None:
            scores = scores.masked_fill(self.mask[None, :, None], float("-inf"))
        value = (scores.softmax(dim=-1) @ v).transpose(2, 3).reshape(b, nw, tokens, c)
        value = unwindow(self.out(value), h, w)
        if self.shift:
            value = torch.roll(value, shifts=self.shift, dims=(1, 2))
        x = x + self.residual(value)
        return x + self.residual(self.mlp(self.norm2(x)))


class Merge(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(4 * width, eps=1e-6)
        self.reduce = nn.Linear(4 * width, 2 * width, bias=False)

    def forward(self, x):
        merged = torch.cat((x[:, ::2, ::2], x[:, 1::2, ::2], x[:, ::2, 1::2], x[:, 1::2, 1::2]), dim=-1)
        return self.reduce(self.norm(merged))


class Refiner(nn.Module):
    def __init__(self, shape, width=96, depths=(2, 2, 2, 2)):
        super().__init__()
        if width < 3 or width % 3 or not depths or min(depths) < 2:
            raise ValueError("Use a width divisible by 3 and at least two blocks per stage")
        self.shape = tuple(shape)
        scale = 2 ** (len(depths) - 1)
        stride = (PATCH[0] * WINDOW[0] * scale, PATCH[1] * WINDOW[1] * scale)
        self.padded = tuple(math.ceil(n / s) * s for n, s in zip(self.shape, stride))
        self.register_buffer("columns", torch.arange(self.padded[1]) % shape[1], persistent=False)
        self.patch = nn.Conv2d(CHANNELS, width, kernel_size=PATCH, stride=PATCH)
        self.patch_norm = nn.LayerNorm(width, eps=1e-6)
        self.encoder, self.merge = nn.ModuleList(), nn.ModuleList()
        self.decoder, self.skip, self.expand = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        rates = torch.linspace(0, 0.1, sum(depths)).tolist()

        def stage(level):
            c, n = width * 2**level, depths[level]
            offset = sum(depths[:level])
            shape = tuple(v // s // 2**level for v, s in zip(self.padded, PATCH))
            return nn.Sequential(*(SwinBlock(c, 3 * 2**level, shape, i % 2, rates[offset + i])
                                   for i in range(n)))

        for level in range(len(depths)):
            self.encoder.append(stage(level))
            if level < len(depths) - 1:
                self.merge.append(Merge(width * 2**level))
        for level in reversed(range(len(depths) - 1)):
            c = width * 2**level
            self.expand.append(nn.Sequential(nn.Conv2d(2 * c, 4 * c, 1), nn.PixelShuffle(2)))
            self.skip.append(nn.Linear(2 * c, c))
            self.decoder.append(stage(level))
        coarsest = width * scale
        self.scene_norm = nn.LayerNorm(coarsest, eps=1e-6)
        self.scene_attention = nn.MultiheadAttention(coarsest, 3 * scale, batch_first=True)
        self.final_norm = nn.LayerNorm(width, eps=1e-6)
        self.range_delta = nn.Linear(width, PATCH[1])
        self.apply(self.init_weights)
        nn.init.zeros_(self.range_delta.weight)

    @staticmethod
    def init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x):
        if tuple(x.shape[-2:]) != self.shape:
            raise ValueError("Input and checkpoint native range grids differ")
        x = x.index_select(-1, self.columns)
        x = F.pad(x, (0, 0, 0, self.padded[0] - self.shape[0]))
        x = self.patch_norm(self.patch(x).permute(0, 2, 3, 1))
        levels = []
        for merge, stage in zip(self.merge, self.encoder):
            x = stage(x)
            levels.append(x)
            x = merge(x)
        x = self.encoder[-1](x)
        scene = self.scene_norm(x).flatten(1, 2)
        context, _ = self.scene_attention(scene, scene, scene, need_weights=False)
        x = x + context.reshape_as(x)
        for expand, skip, stage, reference in zip(self.expand, self.skip, self.decoder, reversed(levels)):
            x = expand(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
            x = stage(skip(torch.cat((x, reference), dim=-1)))
        # Undo only the original row tokenization. No angular super-resolution.
        return self.range_delta(self.final_norm(x)).flatten(2)[:, :self.shape[0], :self.shape[1]]


def bounded_ranges(delta, base, lower, upper):
    span = upper - lower
    anchor = ((base - lower) / span.clamp_min(1e-6)).clamp(1e-4, 1 - 1e-4)
    range_m = lower + span * torch.sigmoid(delta.float() + torch.logit(anchor))
    return torch.where(span > 0, range_m, base)


def masked_l1(prediction, target, mask):
    return (prediction[mask] - target[mask]).abs().sum(), mask.sum()
