"""Connected AURA diffusion ablations. I predicts epsilon and J predicts velocity."""

import hashlib

import torch
from torch.utils.checkpoint import checkpoint


MSE_KEYS = {"x0": "x0_mse", "epsilon": "noise_mse", "velocity": "velocity_mse"}
MAX_T = 998
STEPS = 4
PURE = -1  # A marker only, never a timestep or an index into alpha_bars.


def forward_times(frame_ids, seed, *, mixed):
    """Draw uniform t for q(x_t|x_0). In training reserve half the batch for generation."""
    draws = [hashlib.blake2b(f"ij:{seed}:{fid}".encode(), digest_size=16).digest()
             for fid in frame_ids]
    times = [int.from_bytes(draw[:8], "little") % (MAX_T + 1) for draw in draws]
    if mixed:
        # A separate random ordering gives both losses even in small batches.
        order = sorted(range(len(times)), key=lambda i: draws[i][8:])
        for i in order[:len(times) // 2]:
            times[i] = PURE
    return times


def training_plan(rows, seed):
    """Choose starts and normalize MSE once, before any OOM microbatch splits."""
    times = forward_times([r["frame_id"] for r in rows], seed, mixed=True)
    sites = sum(len(r["fine_zyx"]) for r, t in zip(rows, times) if t != PURE)
    return times, sites


def decode(xt, prediction, alpha, prediction_type, clip):
    signal, sigma = alpha.sqrt(), (1 - alpha).sqrt()
    if prediction_type == "epsilon":
        x0 = (xt - sigma * prediction) / signal
        epsilon = prediction
    elif prediction_type == "velocity":
        x0 = signal * xt - sigma * prediction
        epsilon = sigma * xt + signal * prediction
    else:
        raise ValueError(f"Unknown I/J prediction type {prediction_type}")
    return x0.clamp(-clip, clip), epsilon


def rollout(model, parents, faulty, present, radar, alpha_bars, noise, times, *,
            prediction_type, x0_clip, target=None, supervised_sites=None,
            activation_checkpoint=False, mse_only=False):
    """Return the final latent and the MSE at the known forward corruption.

    Only the first input is an actual draw from the forward process. Later
    DDIM states come from the network and have no ground-truth noise label.
    """
    if len(alpha_bars) != 1000 or not times or any(t < PURE or t > MAX_T for t in times):
        raise ValueError("Expected a 1000-step cosine schedule with starts in [0,998] or PURE")
    if (target is None and (mse_only or any(t != PURE for t in times))) or (
            target is not None and supervised_sites is None):
        raise ValueError("Forward corruption requires a target and a supervised site count")
    view = parents[:, 0].long()
    starts = parents.new_tensor([MAX_T if t == PURE else t for t in times], dtype=torch.long)
    schedule = (starts, (2 * starts + 1) // 3, (starts + 1) // 3, torch.zeros_like(starts))
    xt, mse = noise, None
    if target is not None:
        with torch.no_grad():
            active = parents.new_tensor([t != PURE for t in times], dtype=torch.bool)[view]
            clean = model.latent_compressor(target)
            a = alpha_bars[starts][view, None]
            signal, sigma = a.sqrt(), (1 - a).sqrt()
            xt = torch.where(active[:, None], signal * clean + sigma * noise, noise)
            expected = noise if prediction_type == "epsilon" else signal * noise - sigma * clean
            del clean
    for i, t in enumerate(schedule):
        inputs = (parents, xt, faulty, radar, present, t)
        prediction = (checkpoint(model, *inputs, use_reentrant=False)
                      if activation_checkpoint and torch.is_grad_enabled() else model(*inputs))
        if i == 0 and target is not None:
            errors = (prediction - expected).square().mean(1)
            mse = (errors * active).sum() / max(supervised_sites, 1)
            if mse_only:
                return None, mse
        a = alpha_bars[t][view, None]
        x0, epsilon = decode(xt, prediction, a, prediction_type, x0_clip)
        if i == STEPS - 1:
            return x0, mse
        next_t = schedule[i + 1]
        b = alpha_bars[next_t][view, None]
        proposal = b.sqrt() * x0 + (1 - b).sqrt() * epsilon
        # t=0,1,2 have fewer than four distinct integer times. A repeated time
        # is an identity update, including when clipping is active.
        xt = torch.where((next_t == t)[view, None], xt, proposal)
