"""R2 training and label-free prediction share the clean latent and frozen decoder."""
from types import SimpleNamespace
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from aura_fog.r2_compare import core
from aura_fog.radius_model import FaultInputs, ProbabilityR2, ema_copy
from HDD_Model.train import build_spconv
from vod_a import train
from vod_wide import loss_trials
from vod_wide.narrow import settings
from . import cache, ops


def config(name, steps=None, path=Path(__file__).with_name("experiments.json")):
    table = json.loads(path.read_text())
    if steps is None:
        steps = table["defaults"]["steps"]
    c = SimpleNamespace(**(table["defaults"] | table["variants"][name] | dict(steps=steps, name=name)))
    if not (steps in (1, 2, 4) and len(c.weights) == len(c.radii)+1 and
            0 < c.epsilon < .5 and c.normalization_m > 0 and c.positive_weight > 0 and
            c.ste in ("gradient_separated", "classic") and 0 <= c.threshold <= 1 and
            c.merge_radius_m >= 0 and c.batch >= 1 and c.beta >= 0 and
            all(a < b for a,b in zip([0]+c.radii, c.radii)) and
            c.radius_m <= max(c.radii) and ((c.radius_m > 0) if name != "baseline" else c.radius_m == 0)):
        raise ValueError("Invalid adaptive settings")
    return c


def sample(net, cells, faulty, present, radar, alpha, ids, sizes, maps, seed, clip, cfg,
           clean=None, supervise=False):
    steps = cfg.steps
    intermediates = []
    training = clean is not None
    if steps == 4 or not training:
        # Unmodified reference implementation, including its endpoint shortcut.
        x0 = core._sample(net, cells, faulty, present, radar, alpha, ids,
            steps=steps, seed=seed, gradient_steps=steps if training else 0,
            activation_checkpoint=cfg.recompute and training, prediction_type="x0",
            x0_clip=clip, site_counts=sizes, training_latent=clean, training_min_timestep=700,
            scene_maps=maps, intermediate_x0=intermediates if supervise and steps == 4 else None)
        return x0, intermediates
    radar, maps = net.scene_residuals.prepare_radar(radar, maps, len(ids))
    batch = cells[:, 0].long()
    starts = cells.new_tensor(core._h_start_steps(ids, seed, 700), dtype=torch.long)
    with torch.no_grad():
        noise = core._frame_noise(net, cells, faulty, ids, seed, sizes)
        a = alpha[starts][batch, None]
        mixed = a.sqrt()*net.latent_compressor(clean) + (1-a).sqrt()*noise
        xt = torch.where((starts == 999)[batch, None], noise, mixed)
    schedule = starts[None] if steps == 1 else torch.stack((starts, torch.zeros_like(starts)))
    times, static, compact = net.prepare_radar_rollout(cells, xt, faulty, radar, present, schedule)
    for i in range(steps):
        args = (cells, xt, batch, times[i], static, compact, maps)
        pred = (checkpoint(net.radar_step, *args, use_reentrant=False)
                if cfg.recompute and steps > 1 else net.radar_step(*args))
        x0 = pred.clamp(-clip, clip)
        if i+1 == steps:
            return x0, intermediates
        intermediates.append(x0)
        eps = (xt - a.sqrt()*x0)/(1-a).sqrt()
        xt = alpha[0].sqrt()*x0 + (1-alpha[0]).sqrt()*eps


def make(source, cfg, version, device):
    args = settings(source)
    decoder, cond, base, opt, alpha, identity = build_spconv(args, device)
    train.enable_ground(opt, identity, version)
    if opt.mirror_yaw_augmentation:
        raise ValueError("This correspondence cache requires the original unaugmented VoD grid")
    identity["training"].update(batch_size=cfg.batch, rollout_steps=cfg.steps,
        gradient_steps=cfg.steps, validation_steps=cfg.steps, activation_checkpoint=cfg.recompute and cfg.steps>1,
        loss_on="adaptive_"+cfg.name, x0_mse_step_weights=[1./cfg.steps]*cfg.steps,
        input_channels=277, occupied_weight=cfg.positive_weight, threshold=cfg.threshold)
    if base.diffusion_channels != 128 or opt.latent_scale != 1 or len(alpha) != 1000:
        raise ValueError("Unexpected pinned R2 model")
    net = ProbabilityR2(base)
    if cfg.radius_m:
        net.point_offset_head = ops.AdaptiveHead(cfg).to(device)
    else:
        loss_trials.attach(net, device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=.01)
    ema = ema_copy(net, optimizer, device, args.ema_decay)
    return SimpleNamespace(net=net, ema=ema, optimizer=optimizer, decoder=decoder.eval(),
        fast=FaultInputs(cond.eval(), batched=True), opt=opt, alpha=alpha, device=device,
        cfg=cfg, identity=dict(r2=identity, adaptive=vars(cfg), cache=version))


def forward(m, rows, epoch=0, losses=False, profile=None):
    """No clean target is given to the sampling path during evaluation."""
    net = m.net if epoch else m.ema
    cfg = m.cfg
    sizes = [len(r["fine_zyx"]) for r in rows]
    if not sum(sizes):
        return None
    fields = ("frame_id","faulty_xyz","filtered_radar","fine_zyx","fault_p")
    inputs = [{k:r[k] for k in fields} for r in rows]
    if losses:
        for i,r in enumerate(rows):
            inputs[i]["radar_target_xyz"] = r["radar_target_xyz"]
    with torch.no_grad():
        fine, cells, target, _, faulty, present, radar, _, observed = m.fast.prepare_fine_batch(
            inputs, m.decoder, m.device, losses)
        maps = m.fast.scene_maps(inputs, m.device)
    x0, previous = sample(net, cells, faulty, present, radar, m.alpha,
        [r["frame_id"] for r in rows], sizes, maps, m.opt.seed+epoch, m.opt.x0_clip, cfg,
        target if epoch else None, losses)
    latent = net.latent_expander(x0)
    decoded = core.decode_codes(m.decoder, cells, latent)
    logits = decoded.logits if decoded.coordinates is fine else core.gather_logits(
        decoded.coordinates, decoded.logits, fine)
    valid = ~observed
    logits = logits.reshape(-1)[valid].float()
    selected = x0[valid]
    if not losses:
        d = net.point_offset_head(selected)
        if not cfg.radius_m:
            d = d*(d.new_tensor(ops.STEP)*.5)
        return logits, d, valid
    if cfg.steps == 4:
        mse = core._per_step_mse(net, previous, latent, target, activation_checkpoint=bool(epoch)).mean()
    else:
        values = [torch.nn.functional.mse_loss(latent, target)]
        values.extend(torch.nn.functional.mse_loss(net.latent_expander(x), target) for x in previous)
        mse = torch.stack(values).mean()
    labels = cache.targets(rows, cfg, m.device)
    if profile is not None:
        # Verify the exact GPU gather order once in the smoke run.
        anchor = ops.index(fine[valid, 0], fine[valid, 1:])
        expected = np.concatenate([r["adaptive"]["ids"].astype("i8")+i*ops.SIZE
                                   for i,r in enumerate(rows)])
        np.testing.assert_array_equal(anchor.cpu().numpy(), expected)
        profile[0].record()
    result = ops.objective(selected, logits, fine[valid], net.point_offset_head, labels, mse, cfg)
    if profile is not None:
        profile[1].record()
    return logits, result[1], valid, result[0], result[2], result[3]
