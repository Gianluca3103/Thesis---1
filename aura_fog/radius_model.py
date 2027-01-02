"""Append the XGBoost probability to each active site at all four denoising steps."""
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from HDD_Model.fast_spconv import FastInputs
from HDD_Model.train import attach_context, new_denoiser
from .r2_compare import core
from .r2_metrics import require


class FaultInputs(FastInputs):
    def scene_maps(self, rows, device):
        lidar = super().scene_maps(rows,device)
        probability = torch.cat([r["fault_p"] for r in rows]).to(device, non_blocking=True)
        return lidar, probability[:,None]


class ProbabilityR2(nn.Module):
    """Reuse the pinned R2 DDIM sampler, multiscale conditioning and sparse backbone."""
    k_reuse, k_recompute = True, 4
    supervise_each_x0 = True

    def __init__(self, base):
        super().__init__()
        self.net = base
        self.diffusion_channels = base.diffusion_channels
        f = base.fusion
        width = {"R1": 147, "R2": 276}.get(base.scene_residuals.variant)
        require(f.input.in_features == width, "Unexpected radar context or fusion width")
        if width == 147:
            require(f.radar_channels == 0 and f.radar_adapter is None and
                    f.extra_radar_adapter is None, "Direct radar still connected in R1")
        f.input = nn.Linear(width + 1, f.input.out_features, device=f.input.weight.device,
                            dtype=f.input.weight.dtype)

    @property
    def latent_compressor(self):
        return self.net.latent_compressor

    @property
    def latent_expander(self):
        return self.net.latent_expander

    @property
    def scene_residuals(self):
        return self.net.scene_residuals

    def prepare_radar_rollout(self, *args):
        return self.net.prepare_radar_rollout(*args)

    def radar_step(self, parents, noisy, batch, time, static, compact, scene_maps):
        # DualContext.prepare_radar passes through the LiDAR payload and appends its radar maps.
        (lidar, probability), radar = scene_maps
        require(probability.shape == (len(noisy),1), "Incorrect fault probability alignment")
        features = torch.cat((noisy, static, time[batch], probability.to(noisy.dtype)), dim=1)
        features = F.silu(self.net.fusion.input(features))
        return self.net.forward_sites(parents, features, len(time), compact=compact,
                                      scene_maps=(lidar, radar))

    def forward(self, parents, noisy, faulty, radar, present, timestep, scene_maps):
        # Evaluation and the OOM fallback use the same concatenation as cached training.
        times, static, compact = self.prepare_radar_rollout(
            parents, noisy, faulty, radar, present, timestep[None,:])
        return self.radar_step(parents,noisy,parents[:,0].long(),times[0],static,compact,scene_maps)


def ema_copy(model, optimizer, device, decay):
    base = new_denoiser(device)
    base.fusion.use_radar_pair()
    attach_context(base,model.scene_residuals.variant,device)
    ema = ProbabilityR2(base).eval().requires_grad_(False)
    if hasattr(model, "intensity_head"):
        from copy import deepcopy
        ema.intensity_head = deepcopy(model.intensity_head).eval().requires_grad_(False)
        ema.intensity_scale = model.intensity_scale
    if hasattr(model, "point_offset_head"):
        from copy import deepcopy
        ema.point_offset_head = deepcopy(model.point_offset_head).eval().requires_grad_(False)
    ema.load_state_dict(model.state_dict())
    source = dict(model.named_parameters())
    destination = dict(ema.named_parameters())
    require(destination.keys() == source.keys(), "EMA parameter mismatch")
    src = list(source.values())
    dst = [destination[k] for k in source]

    @torch.no_grad()
    def update(*_):
        torch._foreach_lerp_(dst, src, 1.-decay)
        for target, buf in zip(ema.buffers(),model.buffers()):
            target.copy_(buf)

    optimizer.register_step_post_hook(update)
    return ema


def paired_noise(rows):
    # The pinned generator depends on tensor length. Draw once in wide-gate
    # order per view and gather shared sites even when a batch is split.
    original = core._frame_noise
    by_id = {r["frame_id"]:r for r in rows}
    def draw(model, parents, faulty, ids, seed, counts):
        require(counts == [len(by_id[f]["fine_zyx"]) for f in ids], "Changed sparse ordering")
        if all("noise_index" not in by_id[f] for f in ids):
            return original(model,parents,faulty,ids,seed,counts)
        output = faulty.new_empty((len(parents),model.diffusion_channels))
        start = 0
        for fid,count in zip(ids,counts):
            row = by_id[fid]
            n = row["wide_size"]
            empty = faulty.new_empty((n,0))
            noise = original(model,empty,empty,[fid],seed,[n])
            order = row["noise_index"].to(device=faulty.device,dtype=torch.long,non_blocking=True)
            output[start:start+count] = noise[order]
            start += count
        return output
    return patch.object(core,"_frame_noise",draw)
