"""Validation counterfactuals and training-gradient diagnostics. No optimizer steps."""

from collections import Counter, defaultdict

import numpy as np
import torch
from tqdm import tqdm

from .audit_cache import csv_rows, require, ratio, side
from .audit_scores import counts, metrics
from .compare_thresholds import scene_map
from .gradient_probe import probe
from .shards import write_json
from .ssd_cache import IndexedRows


@torch.no_grad()
def encoder_checks(m, out, workers):
    """Run the original self-reconstruction evaluator for each frozen encoder."""
    from .encoders import clean_collate, clean_epoch, faulty_epoch, collate_filtered_radar, radar_epoch
    from .shards import make_loader

    frozen, a = m.conditioner.encoder, m.args
    results = {}
    for split in ("val", "test"):
        for view in ("clean", "faulty", "radar"):
            label = f"{view} self-reconstruction {split}"
            loader = make_loader(a.cache, split, a.batch_size, seed=a.seed, workers=workers, view=view,
                                 index=a.ssd_index, collate=collate_filtered_radar if view == "radar" else clean_collate)
            if view == "clean":
                stats = clean_epoch(m.decoder, loader, m.device, optimizer=None, threshold=.5, label=label)
            elif view == "faulty":
                stats = faulty_epoch(frozen.lidar_model, m.decoder, loader, m.device, None, label)
            else:
                stats = radar_epoch(frozen.radar_model, loader, None, m.device, threshold=.5, name=label)
            require(stats["frames"] == len(loader.dataset), f"Incomplete {label}")
            results[f"{view}_{split}"] = stats
            write_json(out / "encoder_checks.json", results)
        if hasattr(frozen, "scene_codec"):
            from .train_scene_context import epoch
            loader = make_loader(a.cache, split, a.batch_size, seed=a.seed, workers=workers, view="faulty",
                                 index=a.ssd_index, collate=clean_collate)
            results[f"scene_{split}"] = epoch(frozen.lidar_model, frozen.scene_codec, loader,
                                              m.device, f"Full-view LiDAR encode/decode {split}")
            write_json(out / "encoder_checks.json", results)
    return results


def gradient_report(work, checkpoint, batches, device, out):
    result = probe(work, checkpoint, batches, device)
    columns = ["mse_norm", "wbce_norm", "weighted_mse_norm", "weighted_wbce_norm",
               "weighted_ratio", "raw_ratio", "cosine", "combined_norm"]
    rows = [dict(batch=i, t_min=t, **dict(zip(columns, values)))
            for t, group in result.items() for i, values in enumerate(group)]
    csv_rows(out / "gradients.csv", rows)
    return dict(batches=len(rows), clipping_fraction=np.mean([r["combined_norm"] > 1 for r in rows]).item(),
                **{k:float(np.median([r[k] for r in rows])) for k in columns})


def sample_views(dataset, count, seed):
    # Pick from different scene/side pairs before adding a second example from a pair.
    rng = np.random.default_rng(seed)
    buckets = defaultdict(list)
    for i, (path, fid, *_) in enumerate(dataset.records):
        buckets[(path.stem.rsplit("-", 1)[0], side(fid))].append(i)
    for group in buckets.values():
        rng.shuffle(group)
    chosen = []
    while len(chosen) < min(len(dataset), count):
        available = [group for group in buckets.values() if group]
        for j in rng.permutation(len(available)):
            chosen.append(available[j].pop())
            if len(chosen) == count:
                break
    return chosen


def latent_stats(code):
    x = code.float()
    require(bool(torch.isfinite(x).all()), "Nonfinite encoder or denoiser output")
    nonzero = x.ne(0).any(1)
    active = x[nonzero]
    result = dict(sites=len(x), channels=x.shape[1], active=int(nonzero.sum()),
                  rms=float(x.square().mean().sqrt()), max_abs=float(x.abs().max()))
    if len(active):
        result.update(active_rms=float(active.square().mean().sqrt()),
                      active_std=float(active.std(dim=0, unbiased=False).mean()),
                      constant_channels=int((active.amax(0) == active.amin(0)).sum()))
        # Bound work for large gates. Participation ratio is 1 for rank-one variation.
        sample = active[::max(1, (len(active)+2047)//2048)]
        centered = sample - sample.mean(0)
        gram = centered.T @ centered
        energy = float(gram.square().sum())
        result.update(rank_sample=len(sample), effective_rank=ratio(float(gram.trace())**2, energy))
    return result


@torch.no_grad()
def probe_views(m, cutoff, out, number):
    from scripts import train_stage2_minkowski_completion as stage
    a, o = m.args, m.options
    net = m.net.eval()
    data = IndexedRows(a.cache, a.ssd_index, "val", "stage2", a.seed)
    records, features = [], []
    totals = defaultdict(Counter)
    context = hasattr(net, "scene_residuals")
    selected = sample_views(data, number, a.seed)
    if context:
        scenes = scene_map(data.records)
    for position, index in enumerate(tqdm(selected, desc="Validation feature and diffusion probes")):
        row = data[index]
        fid = row["frame_id"]
        # Remove every label field when constructing inference inputs.
        inputs = [{k:row[k] for k in ("frame_id", "fine_zyx", "filtered_radar", "faulty_xyz")}]
        prepared = stage._prepare(inputs, m.decoder, m.device, training_target=False, conditioner=m.conditioner)
        fine, parents, _, _, faulty, present, radar, _, measured = prepared
        valid = ~measured
        if not bool(valid.any()):
            continue

        def decode(code):
            decoded = stage.decode_codes(m.decoder, parents, code * o.latent_scale)
            logits = decoded.logits if decoded.coordinates is fine else stage.gather_logits(
                decoded.coordinates, decoded.logits, fine)
            return logits[valid].float().sigmoid()

        maps = stage._scene_maps(net, m.conditioner, inputs, m.device)

        def run(lidar=faulty, flag=present, rad=radar, seed=a.seed, scene=maps, disable=()):
            # Bypass the residual exactly, including its learned normalization bias.
            def bypass(module, args, result):
                return args[3] if args[0] in disable else result
            handle = net.scene_residuals.register_forward_hook(bypass) if disable else None
            try:
                x = stage._sample(net, parents, lidar / o.latent_scale, flag, rad, m.alpha, [fid],
                                  steps=o.validation_steps, seed=seed, gradient_steps=0, scene_maps=scene,
                                  prediction_type="x0", x0_clip=o.x0_clip, zero_latent=o.zero_latent,
                                  site_counts=[len(fine)])
            finally:
                if handle is not None:
                    handle.remove()
            return stage.diffusion_to_lidar(net, x)

        steps = []

        def capture(_, args, prediction):
            steps.append((int(args[5][0]), prediction.detach()))

        handle = net.register_forward_hook(capture)
        try:
            baseline_code = run()
            baseline = decode(baseline_code)
        finally:
            handle.remove()
        require(len(steps) == o.validation_steps, "Unexpected number of denoiser calls")
        clean = m.conditioner.clean_cells([row], m.device)
        target, occupied = stage._clean_target_codes([row], m.decoder, clean, parents)
        target = target / o.latent_scale
        y = occupied[valid]
        require(torch.equal(y, m.conditioner.occupied([row], fine, m.device, "radar_target_xyz")[valid]),
                "Frozen encoder support differs from clean voxel mask")
        y_cpu = y.cpu().numpy()
        ref = baseline >= cutoff
        meta = dict(view=fid, side=side(fid), fault=row["fault_kind"])

        def score(name, code, probability=None, **extra):
            p = decode(code) if probability is None else probability
            require(bool(torch.isfinite(p).all()), f"Nonfinite {name} probability")
            pred = p >= cutoff
            c = counts(pred.cpu().numpy(), y_cpu)
            totals[name].update(c)
            err = (code[valid] - target[valid]).square().mean(1)
            records.append(dict(**meta, probe=name, **metrics(c), flips=int((pred != ref).sum()),
                                mean_abs_delta=float((p-baseline).abs().mean()),
                                latent_mse=float(err.mean()),
                                latent_mse_positive=float(err[y].mean()) if bool(y.any()) else None,
                                latent_mse_negative=float(err[~y].mean()) if bool((~y).any()) else None,
                                **extra))

        score("baseline", baseline_code, baseline)
        codes_to_check = [("radar", radar), ("clean_target", target), ("prediction", baseline_code),
                          ("radar_adapter", net.fusion.radar_adapter(radar))]
        if context:
            codes_to_check.append(("second_radar_adapter", net.fusion.extra_radar_adapter(radar)))
            for level, grid in enumerate(maps):
                indices = tuple((parents[:, [3, 2, 1]].long() // (2 ** level)).unbind(1))
                sampled = grid[0].permute(1, 2, 3, 0)[indices]
                codes_to_check.append((f"context_level_{level}", sampled))
        else:
            codes_to_check.extend([("faulty", faulty), ("lidar_adapter", net.fusion.lidar_adapter(faulty))])
        for name, code in codes_to_check:
            features.append(dict(**meta, feature=name, **latent_stats(code)))
        for i, (t, raw) in enumerate(steps, start=1):
            x = raw.clamp(-o.x0_clip, o.x0_clip)
            features.append(dict(**meta, feature=f"step_{i}", **latent_stats(raw)))
            if o.connected:
                score(f"step_{i}_t{t}", stage.diffusion_to_lidar(net, x), timestep=t,
                      clamped_fraction=float((raw.abs() >= o.x0_clip).float().mean()))
        no_l, no_r, no_p = torch.zeros_like(faulty), torch.zeros_like(radar), torch.zeros_like(present)
        score("no_radar_code", run(rad=no_r))
        if context:
            for label, levels in (("no_lidar_context", (0, 1, 2)), ("no_fine", (0,)),
                                  ("no_middle", (1,)), ("no_coarse", (2,)), ("coarse_only", (0, 1))):
                score(label, run(disable=levels))
            score("no_sensor_codes", run(rad=no_r, disable=(0, 1, 2)))
            # Keep orientation and active gate fixed while breaking scene correspondence.
            candidates = selected[position+1:] + selected[:position]
            other = next((i for i in candidates if side(data.records[i][1]) == side(fid)
                          and scenes[data.records[i][1]] != scenes[fid]), None)
            if other is not None:
                other_maps = m.conditioner.scene_maps([{"faulty_xyz": data[other]["faulty_xyz"]}], m.device)
                score("other_scene_lidar", run(scene=other_maps))
                mixed = torch.cat((maps[2][:, :96], other_maps[2][:, 96:]), dim=1)
                score("other_scene_global_only", run(scene=(*maps[:2], mixed)))
                del other_maps, mixed
        else:
            score("no_lidar_code_or_flag", run(no_l, no_p))
            score("no_sensor_codes", run(no_l, no_p, no_r))
        for length in (1, 5, 10):
            recent = row["filtered_radar"]
            recent = recent[recent[:, 6] > -length]
            sparse = m.conditioner._radar([{"filtered_radar": recent}], parents) if len(recent) else no_r
            score(f"filtered_last_{length}_sweeps", run(rad=sparse), radar_points=len(recent))
        active = radar.ne(0).any(1)
        shuffled = radar.clone()
        rng = torch.Generator(device=m.device).manual_seed(a.seed + index)
        codes = radar[active]
        shuffled[active] = codes[torch.randperm(len(codes), generator=rng, device=m.device)]
        score("shuffle_radar_keep_support", run(rad=shuffled))
        if o.connected:
            for n in (1, 2, 3):
                score(f"alternate_noise_{n}", run(seed=a.seed+n))
            score("oracle_compress_expand", stage.diffusion_to_lidar(net, net.latent_compressor(target)))
        score("oracle_clean_codes", target)
        score("decoder_zeros", torch.zeros_like(target))
    require(records, "No eligible sampled views")
    csv_rows(out / "probe_views.csv", records)
    csv_rows(out / "feature_stats.csv", features)
    diagnostics = {}
    for name, c in totals.items():
        subset = [r for r in records if r["probe"] == name]
        stats = metrics(c)
        stats.update(views=len(subset), flips=sum(r["flips"] for r in subset),
                     flip_rate=ratio(sum(r["flips"] for r in subset), c["sites"]),
                     mean_abs_delta=float(np.mean([r["mean_abs_delta"] for r in subset])))
        diagnostics[name] = stats
    csv_rows(out / "probe_summary.csv", [dict(probe=k, **r) for k,r in diagnostics.items()])
    diagnostics["features"] = {}
    for key in sorted({r["feature"] for r in features}):
        rows = [r for r in features if r["feature"] == key]
        diagnostics["features"][key] = dict(nonzero_fraction=ratio(sum(r["active"] for r in rows),
                                                                   sum(r["sites"] for r in rows)),
                                             median_rms=float(np.median([r["rms"] for r in rows])))
    write_json(out / "probes.json", diagnostics)
    return diagnostics
