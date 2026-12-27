"""Compare AURA x0 and occupancy gradients at a frozen snapshot, without optimizer steps."""

import argparse
import json
import math
from itertools import islice
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch
from tqdm import tqdm

from .shards import make_loader
from .train import build_spconv, sha256


def show_validation(path):
    if not path.is_file():
        return
    print("Recent validation epochs | occupied and empty BCE averaged separately")
    print("Epoch     BCE   occupied   empty    positive %    P       R      IoU")
    for line in path.read_text().splitlines()[-10:]:
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            print("Skipping incomplete validation history row")
            continue
        val = record["validation"]
        if val.get("validation_occupied_bce") is None or val.get("validation_empty_bce") is None:
            continue
        counts = val["missing_cell_additions"]
        tp = counts["exact_tp"]
        pos = val["validation_occupied_voxels"]
        total = pos + val["validation_empty_voxels"]
        print(f"{record['epoch']:5d}  {val['generated_bce']:.5f}  "
              f"{val['validation_occupied_bce']:.5f}  {val['validation_empty_bce']:.5f}  "
              f"{pos / max(total, 1):9.2%}   {tp / max(counts['predicted'], 1):6.2%}  "
              f"{tp / max(counts['eligible_target'], 1):6.2%}  {counts['iou']:6.2%}")


def norm_stats(mse_grads, bce_grads, wm, wb):
    # Keep disconnected parameters at zero for the global norms, e.g. the
    # latent compressor only participates in the forward-noised MSE pass.
    pairs = [(m, b) for m, b in zip(mse_grads, bce_grads) if m is not None or b is not None]
    zero = next(x for pair in pairs for x in pair if x is not None).new_zeros(())

    def dot(left, right):
        return sum((torch.dot(x.reshape(-1), y.reshape(-1))
                    for x, y in zip(left, right) if x is not None and y is not None), zero)

    m, b = zip(*pairs)
    mm, bb, mb = torch.stack((dot(m, m), dot(b, b), dot(m, b))).tolist()
    if not all(map(math.isfinite, (mm, bb, mb))):
        raise FloatingPointError("Nonfinite gradient statistic")
    mn, bn = math.sqrt(mm), math.sqrt(bb)
    ratio = bn / mn if mn else (math.inf if bn else math.nan)
    cosine = mb / (mn * bn) if mn and bn else math.nan
    combined = math.sqrt(max(0., wm**2 * mm + wb**2 * bb + 2 * wm * wb * mb))
    return (mn, bn, wm * mn, wb * bn, ratio * wb / wm, ratio, cosine, combined)


def checkpoint_settings(work, identity):
    """Rebuild the AURA options from a saved experiment without entering training."""
    t = identity["training"]
    cache = work / "cache"
    return SimpleNamespace(
        encoders=work / "aeva20_5_5_100_x0_t999/models/autoencoders",
        cache=cache, ssd_index=work / "ssd_index" / sha256(cache / "manifest.json"),
        forward_timestep=t["forward_timestep"], forward_min_timestep=t.get("forward_min_timestep", 0),
        equal_loss_weights=(t["mse_weight"], t["bce_weight"]) == (1., 1.),
        occupied_weight=t.get("occupied_weight", 1.),
        ablation_f=t.get("zero_latent", False),
        ablation_g=t.get("ablation") == "G",
        ablation_h=t.get("ablation") == "H",
        ablation_i=t.get("ablation") == "I",
        ablation_j=t.get("ablation") == "J",
        ablation_k=t.get("ablation") == "K",
        scene_context=t.get("scene_context"), loss_trial=t.get("loss_trial"),
        activation_checkpoint=t["activation_checkpoint"], batch_size=t["batch_size"],
        lr=identity["lr"], seed=t["seed"], buffer_mib=identity["buffer_mib"], benchmark_frames=0,
        ema_decay=t.get("ema_decay"))


def probe(work, checkpoint, batches, device, *, collect_gradients=None):
    from scripts.train_stage2_minkowski_completion import _losses, _prepare

    snapshot = torch.load(checkpoint, map_location="cpu", weights_only=True)
    identity = snapshot["identity"]
    epoch = snapshot["epoch"]
    args = checkpoint_settings(work, identity)
    if args.ablation_f or args.ablation_g or args.scene_context == "C_direct":
        raise ValueError("Occupancy-only training has no MSE gradient to compare")
    decoder, conditioner, model, options, alpha, expected = build_spconv(args, device)
    if getattr(args, "scene_context", None):
        from .fast_spconv import FastInputs
        conditioner = FastInputs(conditioner, batched=True)
    if expected != identity:
        raise ValueError("AURA cache, frozen encoders or model settings differ from checkpoint")
    model.load_state_dict(snapshot["model"])
    del snapshot
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    data = make_loader(args.cache, "train", args.batch_size, workers=0, seed=args.seed, index=args.ssd_index)
    data.dataset.set_epoch(epoch + 1)
    wm, wb = options.mse_weight, options.bce_weight
    print(f"Epoch {epoch} | {checkpoint} | {wm:g} {options.prediction_type} MSE + {wb:g} BCE "
          f"(occupied weight {args.occupied_weight:g}) | batch {args.batch_size}")
    show_validation(checkpoint.parent / "history.jsonl")
    # H/I/J use one shared graph. Only the earlier independent passes allow reusing
    # the same BCE gradient across different forward timestep ranges.
    results = {options.forward_min_timestep: []} if options.connected else {0: [], 700: [], 999: []}
    for i, rows in enumerate(tqdm(islice(data, batches), total=min(len(data), batches),
                                  desc="Gradient check", unit="batch")):
        prepared = _prepare(rows, decoder, device, training_target=True, conditioner=conditioner)
        if prepared is None:
            raise RuntimeError("Empty training gate")
        for low, values in results.items():
            torch.manual_seed(args.seed + 10000 + i)
            mse, bce, _ = _losses(
                rows, decoder, model, alpha, device, latent_scale=options.latent_scale,
                rollout_steps=options.rollout_steps, gradient_steps=options.gradient_steps,
                connected=options.connected, seed=args.seed + epoch + 1,
                generated_bce=low == 0 or options.connected, deterministic_noise=False, conditioner=conditioner,
                forward_min_timestep=low, activation_checkpoint=args.activation_checkpoint,
                occupied_weight=args.occupied_weight,
                prediction_type=options.prediction_type, x0_clip=options.x0_clip, prepared=prepared,
                remove_ground=options.ground_reconstruction.remove_ground_from_target)
            if low == 0 or options.connected:
                if not bce.requires_grad:
                    raise RuntimeError("No eligible BCE sites in batch")
                bg = torch.autograd.grad(bce, params, allow_unused=True, retain_graph=options.connected)
            mg = torch.autograd.grad(mse, params, allow_unused=True)
            values.append(norm_stats(mg, bg, wm, wb))
            if collect_gradients is not None:
                names = [name for name, p in model.named_parameters() if p.requires_grad]
                collect_gradients(i, names, mg, bg, wm, wb)
            del mse, bce, mg
        del bg, prepared
    print("Median per-batch L2 norms before clipping. Ratios are BCE / MSE.")
    print("Forward t   raw MSE    raw BCE    wt MSE     wt BCE     wt ratio    1:1 ratio   cosine   clipped")
    for low, values in results.items():
        if not values:
            raise RuntimeError("No training batches")
        mn, bn, mw, bw, ratio, equal, cosine, _ = map(median, zip(*values))
        clips = sum(row[-1] > 1 for row in values)
        label = f"{identity['training']['ablation']} mixed" if options.connected else f"{low:3d}-999"
        if args.scene_context == "C_refine4":
            label = "C_refine4"
        print(f"{label}    {mn:9.3g}  {bn:9.3g}  {mw:9.3g}  {bw:9.3g}  "
              f"{ratio:10.3g}  {equal:10.3g}  {cosine:+7.3f}   {clips}/{len(values)}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--batches", type=int, default=32)
    args = parser.parse_args()
    if args.batches < 1:
        parser.error("--batches must be positive")
    path = args.checkpoint or args.work / "aeva20_5_5_100_x0_cosine/models/spconv/best_in_gate_iou.ckpt"
    probe(args.work, path, args.batches, torch.device("cuda"))


if __name__ == "__main__":
    main()
