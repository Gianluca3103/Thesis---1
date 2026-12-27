"""Train the existing 64/128/256 SpConv radar head from AURA shards."""

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import torch

from .shards import make_loader, write_json
from .context_e_losses import GradNorm, VARIANTS, configure
from .scene_context import CHANNELS, RADAR_CONTEXTS, DualContext, SceneResiduals


IJ_MAX_EPOCHS = 40
IJ_PATIENCE = 10
CONTEXT_CONTROLS = ("C_direct", "C_refine4")


def update_wbce_stop(previous, epoch, wbce):
    """A strict new minimum resets patience. A tie consumes one epoch."""
    if not math.isfinite(wbce):
        raise RuntimeError(f"Nonfinite validation WBCE at epoch {epoch}")
    improved = previous is None or wbce < previous["best_wbce"]
    best_epoch = epoch if improved else previous["best_epoch"]
    return {"best_wbce": wbce if improved else previous["best_wbce"], "best_epoch": best_epoch,
            "stale_epochs": epoch - best_epoch, "patience": IJ_PATIENCE,
            "stopped": epoch - best_epoch >= IJ_PATIENCE}


def iou_stop(epoch, best_epoch, patience):
    """Use the exact checkpoint selection epoch, including across restarts."""
    if not 1 <= best_epoch <= epoch or patience < 1:
        raise ValueError("Invalid IoU selection epoch or patience")
    return {"best_epoch": best_epoch, "stale_epochs": epoch - best_epoch,
            "patience": patience, "stopped": epoch - best_epoch >= patience}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_checkpoint(path, payload):
    temporary = path.with_suffix(".part")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_history(folder, record):
    with (folder / "history.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")
    if "wbce" in record["train"]:
        row = {"epoch": record["epoch"]}
        for prefix, metrics in (("train", record["train"]),
                                ("raw_val", record.get("raw_validation", record["validation"])),
                                ("ema_val", record["validation"] if "raw_validation" in record else None)):
            if metrics is None:
                continue
            for key in ("x0_mse", "noise_mse", "velocity_mse", "wbce", "total_loss"):
                if key not in metrics:
                    continue
                row[f"{prefix}_{key}"] = metrics[key]
            for step, value in enumerate(metrics.get("x0_mse_steps", ()), 1):
                row[f"{prefix}_x0_mse_step{step}"] = value
            for step, value in enumerate(metrics.get("wbce_steps_234", ()), 2):
                row[f"{prefix}_wbce_step{step}"] = value
            if "task_weights" in metrics:
                row[f"{prefix}_mse_weight"], row[f"{prefix}_wbce_weight"] = metrics["task_weights"]
            if prefix != "train":
                row[f"{prefix}_iou_at_0.5"] = metrics["missing_cell_additions"]["iou"]
        if "early_stop" in record:
            row.update(record["early_stop"])
        with (folder / "losses.csv").open("a", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=row.keys())
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerow(row)


def publish_best(source, destination):
    if destination is None:
        return
    destination.parent.mkdir(exist_ok=True, parents=True)
    tmp = destination.with_suffix(".ckpt.part")
    try:
        shutil.copyfile(source, tmp)
        os.replace(tmp, destination)
    finally:
        tmp.unlink(missing_ok=True)


def new_denoiser(device):
    from models.radar_lidar_stage2.benchmark_backbones import FINE_GRID_SPCONV, build_backbone
    return build_backbone(FINE_GRID_SPCONV, spconv_levels=3, lidar_adapter=True,
                          diffusion_channels=128, point_offsets=False).to(device)


def attach_context(model, variant, device):
    if variant in RADAR_CONTEXTS:
        model.scene_residuals = DualContext(variant, model.widths).to(device)
        if variant == "R1":
            model.fusion.use_context_only()
    else:
        model.scene_residuals = SceneResiduals(variant, model.widths).to(device)


def track_ema(model, optimizer, device, decay):
    # Construct a second denoiser because the SpConv model holds a module
    # reference that cannot be deep-copied. Both models share frozen inputs.
    average = new_denoiser(device).eval().requires_grad_(False)
    variant = getattr(getattr(model, "scene_residuals", None), "variant", None)
    if variant == "R1" or getattr(getattr(model, "fusion", None), "extra_radar_adapter", None) is not None:
        average.fusion.use_radar_pair()
    if variant:
        attach_context(average, variant, device)
        average.eval().requires_grad_(False)
    if getattr(model, "deterministic_refinement", False):
        average.deterministic_refinement = True
    if getattr(model, "supervise_each_x0", False):
        average.supervise_each_x0 = True
    average.load_state_dict(model.state_dict())
    source, target = list(model.parameters()), list(average.parameters())

    @torch.no_grad()
    def update(*_):
        torch._foreach_lerp_(target, source, 1. - decay)
        for dst, src in zip(average.buffers(), model.buffers()):
            dst.copy_(src)

    optimizer.register_step_post_hook(update)
    return average


def selected_checkpoint(payload):
    if "ema_model" not in payload:
        return payload
    # Keep raw parameters and their optimizer together in last.ckpt only.
    return {**{k: v for k, v in payload.items() if k not in ("optimizer", "ema_model", "gradnorm_state")},
            "model": payload["ema_model"], "weights": "ema"}


def build_spconv(args, device):
    from models.lidar_minkowski_ae import build_lidar_autoencoder
    from models.radar_lidar_stage2.benchmark_backbones import FINE_GRID_SPCONV
    from models.radar_lidar_stage2.benchmark_conditioning import FrozenConditioning
    from models.radar_lidar_stage2.radar_ground_targets import RadarReconstruction
    from models.radar_lidar_stage2.sparse_geometry import GRID
    from models.radar_lidar_stage2.sparse_residual import cosine_alpha_bars

    encoder_root = args.encoders or args.output / "autoencoders"
    clean = encoder_root / "clean_lidar/best.ckpt"
    faulty = encoder_root / "faulty_lidar_voxel/best.ckpt"
    radar = encoder_root / "radar_voxel/best.ckpt"
    manifest_hash = sha256(args.cache / "manifest.json")
    for path in (clean, faulty, radar):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run the encoders phase or supply --encoders.")
        if args.ssd_index:
            checkpoint = torch.load(path, map_location="meta", weights_only=False)
            if checkpoint["identity"]["manifest_sha256"] != manifest_hash:
                raise ValueError(f"Encoder trained with a different AURA cache: {path}")
    clean_hash = sha256(clean)
    saved_clean = torch.load(clean, map_location="cpu", weights_only=False)
    ae_config = {"width": 64, "levels": 0}
    if saved_clean.get("grid") != asdict(GRID) or saved_clean.get("model") != ae_config:
        raise ValueError(f"Expected a native-grid 64/128/256 LiDAR autoencoder in {clean}")
    decoder = build_lidar_autoencoder(**ae_config).to(device)
    decoder.load_state_dict(saved_clean["model_state"])
    decoder.eval().requires_grad_(False)
    conditioner = FrozenConditioning(
        radar_variant="voxel", lidar_variant="voxel", radar_checkpoint=radar,
        lidar_checkpoint=faulty, device=device, shared_grid=True, fine_grid=True,
        expected_decoder_sha256=clean_hash,
    )
    model = new_denoiser(device)
    scene = getattr(args, "scene_context", None)
    direct, refine = scene == "C_direct", scene == "C_refine4"
    radar_pair = getattr(args, "ablation_k", False) or bool(scene)
    if radar_pair:
        model.fusion.use_radar_pair()
        if scene:
            from .scene_context import TAG, load_context
            codec_path = args.cache.parent / TAG / "best.ckpt"
            conditioner.scene_codec = load_context(codec_path, manifest_hash, sha256(faulty), device)
            variant = "C" if scene in CONTEXT_CONTROLS or scene == "E" else scene
            attach_context(model, variant, device)
            if scene in RADAR_CONTEXTS:
                conditioner.radar_context = scene
            if scene == "E" or scene in RADAR_CONTEXTS:
                model.supervise_each_x0 = True
            if refine:
                model.deterministic_refinement = True
        else:
            conditioner.lidar_model = None
        if args.activation_checkpoint:
            # Runtime storage choices only. Old K checkpoints can resume with any of them.
            model.k_reuse = getattr(args, "k_reuse", False)
            model.k_recompute = getattr(args, "k_recompute", 4)
    prediction = ("epsilon" if getattr(args, "ablation_i", False) else
                  "velocity" if getattr(args, "ablation_j", False) else "x0")
    ij = prediction != "x0"
    connected = ij or (radar_pair and not direct) or getattr(args, "ablation_h", False)
    steps = 4 if connected else 1
    t_min = 0 if ij or scene in CONTEXT_CONTROLS else (
        700 if connected else getattr(args, "forward_min_timestep", 0))
    mse_weight, bce_weight = (1., 1.) if connected or getattr(args, "equal_loss_weights", False) else (.5, 1.5)
    zero_latent = direct or getattr(args, "ablation_f", False)
    occupancy_only = zero_latent or getattr(args, "ablation_g", False)
    if occupancy_only:
        mse_weight, bce_weight = 0., 1.
    if occupancy_only or connected:
        # F/G bypass the compressor. H/I/J keep the training corruption projection fixed.
        model.latent_compressor.requires_grad_(False)
    options = SimpleNamespace(
        architecture=FINE_GRID_SPCONV, latent_scale=1., x0_clip=8., prediction_type=prediction,
        rollout_steps=steps, gradient_steps=steps, validation_steps=steps, forward_timestep=args.forward_timestep,
        forward_min_timestep=t_min, point_offset_weight=0., mse_weight=mse_weight, bce_weight=bce_weight,
        occupied_weight=getattr(args, "occupied_weight", 3.5 if connected or direct else 1.),
        zero_latent=zero_latent, occupancy_only=occupancy_only, connected=connected,
        activation_checkpoint=args.activation_checkpoint,
        ground_reconstruction=RadarReconstruction.ablation("B"), exact_in_gate_only=True,
        configuration_id=None, seed=args.seed, batch_size=args.batch_size,
        train_microbatch_size=None if args.benchmark_frames else args.batch_size,
        benchmark_frames=args.benchmark_frames,
        benchmark_timing=True, mirror_yaw_augmentation=False,
    )
    alpha = None if occupancy_only or refine else cosine_alpha_bars(device=device)
    identity = {"dataset": manifest_hash, "grid": asdict(GRID),
                "architecture": FINE_GRID_SPCONV, "widths": [64, 128, 256],
                "lidar_checkpoint_sha256": clean_hash, "faulty_lidar_checkpoint_sha256": sha256(faulty),
                "radar_checkpoint_sha256": sha256(radar), "diffusion_channels": 128,
                "lr": args.lr, "buffer_mib": args.buffer_mib,
                "training": {"seed": args.seed, "batch_size": args.batch_size, "threshold": .5,
                             "rollout_steps": steps, "prediction_type": prediction, "mse_weight": mse_weight,
                             "bce_weight": bce_weight, "latent_scale": 1., "x0_clip": 8.,
                             "ground_ablation": "B", "forward_timestep": args.forward_timestep}}
    if scene in CONTEXT_CONTROLS:
        identity["training"].update(
            schedule="none", initial_latent="zeros", pass_tags=[999] if direct else [999, 666, 333, 0],
            gradient_steps=steps, validation_steps=steps, pure_noise_probability=0.,
            loss_on="occupancy_only" if direct else "final_x0")
    elif zero_latent:
        identity["training"].update(ablation="F", zero_latent=True, input_timestep=999)
    elif occupancy_only:
        identity["training"].update(ablation="G", zero_latent=False, input_timestep=999,
                                    input_noise="gaussian")
    elif ij:
        identity["training"].update(
            ablation="I" if prediction == "epsilon" else "J", gradient_steps=steps, validation_steps=steps,
            schedule="cosine", forward_min_timestep=0, forward_max_timestep=998,
            pure_noise_fraction=.5, inference_timesteps=[998, 665, 333, 0],
            target_projection="frozen", loss_on="first_corruption_and_final_occupancy",
            max_epochs=IJ_MAX_EPOCHS, early_stop_metric="ema_val_wbce" if getattr(args, "ema_decay", None)
            is not None else "val_wbce", patience=IJ_PATIENCE)
    elif connected:
        identity["training"].update(ablation="H", gradient_steps=steps, validation_steps=steps,
                                    schedule="cosine", pure_noise_probability=.5,
                                    target_projection="frozen", loss_on="final_x0")
    if radar_pair:
        identity["training"].update(ablation="K", conditioning="radar_only",
                                    radar_adapter_widths=[64, 64], presence="radar_nonzero")
    if scene:
        identity["training"].update(ablation="Context_"+scene, conditioning="radar_and_full_faulty_view",
                                    scene_context=scene, scene_sha256=sha256(codec_path))
        if scene in RADAR_CONTEXTS:
            identity["training"].update(
                radar_context="full_filtered_view_v1", radar_context_channels=list(CHANNELS),
                radar_context_trainable=True, input_channels=model.fusion.input.in_features,
                radar_adapter_widths=[] if scene == "R1" else [64, 64],
                presence="none" if scene == "R1" else "radar_nonzero")
        if scene == "E" or scene in RADAR_CONTEXTS:
            identity["training"].update(loss_on="mean_x0_all_steps_final_wbce",
                                        x0_mse_step_weights=[.25] * 4)
    if options.occupied_weight != 1.:
        identity["training"]["occupied_weight"] = options.occupied_weight
    if t_min:
        identity["training"]["forward_min_timestep"] = t_min
    if getattr(args, "ema_decay", None) is not None:
        identity["training"]["ema_decay"] = args.ema_decay
    if args.ssd_index:
        identity["storage"] = "aura_ssd_index_v1"
        identity["training"]["activation_checkpoint"] = args.activation_checkpoint
    if getattr(args, "loss_trial", None):
        configure(args.loss_trial, model, options, identity)
    return decoder, conditioner, model, options, alpha, identity


def validation_bce(validation, occupied_weight):
    """Keep the original plain BCE for comparisons and weight only the positive term."""
    plain = validation["validation_generated_bce"]
    if occupied_weight == 1.:
        return plain
    occupied = validation["validation_occupied_voxels"]
    sites = occupied + validation["validation_empty_voxels"]
    occupied_sum = occupied * (validation["validation_occupied_bce"] or 0.)
    return plain + (occupied_weight - 1.) * occupied_sum / max(sites, 1)


def train_spconv(args, device):
    from scripts.aura_ij import MSE_KEYS
    from scripts.train_stage2_minkowski_completion import _benchmark_training, _epoch, _evaluate

    decoder, conditioner, model, options, alpha, identity = build_spconv(args, device)
    mse_key = MSE_KEYS[options.prediction_type]
    ij = options.prediction_type != "x0"
    epochs = min(args.epochs, IJ_MAX_EPOCHS) if ij else args.epochs
    evaluate_only = getattr(args, "evaluate_only", False)
    patience = getattr(args, "iou_patience", 0)
    stopping = None
    trial_name = getattr(args, "loss_trial", None)
    if getattr(options, "gradnorm", False):
        options.loss_balancer = GradNorm()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    if hasattr(model, "k_recompute") and options.connected:
        print(f"Training | reuse static inputs={model.k_reuse} | "
              f"recompute {model.k_recompute}/4 steps in backward")
    ema = None
    if getattr(args, "ema_decay", None) is not None:
        ema = track_ema(model, optimizer, device, args.ema_decay)
        print(f"EMA decay {args.ema_decay:g} after each optimizer step | selecting by EMA IoU")
    folder = args.output / "spconv"
    start, best, best_epoch = 1, -1., 0
    if not args.benchmark_frames:
        folder.mkdir(parents=True, exist_ok=True)
    latest = folder / "last.ckpt"
    if evaluate_only and not latest.is_file():
        raise FileNotFoundError(f"Evaluation requires an existing run at {latest}")
    speed = getattr(args, "spconv_speed", "original")
    copy_to = getattr(args, "best_copy", None)
    if getattr(args, "benchmark_resume", False):
        trial = torch.load(latest, map_location="cpu", weights_only=False)
        # Only disposable benchmarking processes may vary these two settings.
        original = trial["identity"]["training"]
        expected = {**identity, "training": {**identity["training"],
                    "batch_size": original["batch_size"],
                    "activation_checkpoint": original["activation_checkpoint"]}}
        if trial["identity"] != expected:
            raise ValueError(f"Different training settings at {latest}")
        model.load_state_dict(trial["model"])
        if ema is not None:
            ema.load_state_dict(trial["ema_model"])
        optimizer.load_state_dict(trial["optimizer"])
        del trial
    if latest.is_file() and not args.benchmark_frames:
        saved = torch.load(latest, map_location="cpu", weights_only=False)
        if saved["identity"] != identity:
            raise ValueError(f"Saved training settings or cache differ at {latest}")
        model.load_state_dict(saved["model"])
        if ema is not None:
            ema.load_state_dict(saved["ema_model"])
        optimizer.load_state_dict(saved["optimizer"])
        if getattr(options, "gradnorm", False):
            options.loss_balancer.load_state_dict(saved["gradnorm_state"])
        start, best = saved["epoch"] + 1, saved["best_val_iou"]
        if ij:
            stopping = saved["early_stop"]
        best_epoch = saved["iou_selection"]["epoch"]
        best_path = folder / "best_in_gate_iou.ckpt"
        if saved["epoch"] == saved["iou_selection"]["epoch"]:
            present = torch.load(best_path, map_location="meta", weights_only=False) if best_path.is_file() else {}
            if present.get("epoch") != saved["epoch"] or present.get("identity") != identity:
                atomic_checkpoint(best_path, selected_checkpoint(saved))
        if best_path.is_file():
            publish_best(best_path, copy_to)
        del saved

    def loader(split):
        return make_loader(args.cache, split, args.batch_size, buffer_mib=args.buffer_mib,
                           workers=args.workers, seed=args.seed, index=args.ssd_index)

    train = loader("train")
    if speed != "original":
        from .fast_spconv import FastInputs
        conditioner = FastInputs(conditioner, batched=speed == "batched")
        print(f"Optimized fine-grid inputs ({speed}), joint validation")
    if args.benchmark_frames and (speed != "original" or hasattr(model, "k_recompute")):
        from .fast_spconv import check_equivalence
        check_equivalence(train.dataset, loader("val").dataset, decoder, model, alpha,
                          device, options, conditioner)
        torch.cuda.empty_cache()
    if args.benchmark_frames and args.ssd_index:
        from .benchmark import measure

        def run(batches, opt, label):
            return _epoch(batches, decoder, model, opt, alpha, device, options, 1, label=label,
                          conditioner=conditioner, batch_total=None, timing_limit=0)

        measure(args, train, model, optimizer, run)
        return
    if args.benchmark_frames:
        train.dataset.set_epoch(1)
        report = _benchmark_training(train, decoder, model, optimizer, alpha, device, options, 1, conditioner)
        args.output.mkdir(parents=True, exist_ok=True)
        report["cache_manifest"] = str(args.cache / "manifest.json")
        report["workers"] = args.workers
        write_json(args.output / f"benchmark-batch{args.batch_size}.json", report)
        print(json.dumps(report, indent=2))
        return

    val = loader("val")
    timestep = args.forward_timestep
    if timestep is None:
        timestep = f"uniform [{options.forward_min_timestep},999]"
    bce_name = "wbce" if options.occupied_weight != 1. else "bce"
    occupancy_only = options.occupancy_only
    scene = identity["training"].get("scene_context")
    if scene in CONTEXT_CONTROLS:
        mode = (f"Context {scene}, full faulty LiDAR at all scales + radar (2 x 64), "
                "zero initial latent, no diffusion, " +
                ("one pass, no MSE, " if occupancy_only else "4 refinement passes, final latent 1 MSE + "))
    elif options.zero_latent:
        mode = "F, one pass, zero 128-channel input, no diffusion, no MSE, "
    elif occupancy_only:
        mode = "G, one denoising pass, 128-channel Gaussian noise, t=999, no forward noising or MSE, "
    elif ij:
        mode = (f"{identity['training']['ablation']}, 4 DDIM steps, 50% pure noise / "
                f"50% uniform cosine t=0–998, 1 {mse_key} + ")
    elif options.connected:
        name = "K, radar only (2 x 64)" if identity["training"]["ablation"] == "K" else "H"
        if hasattr(model, "scene_residuals"):
            name = f"Context {model.scene_residuals.variant}, full faulty LiDAR view + radar (2 x 64)"
        objective = "final latent 1 MSE"
        if scene == "E" or scene in RADAR_CONTEXTS:
            if scene in RADAR_CONTEXTS:
                direct = "no direct radar" if scene == "R1" else "plus direct radar (2 x 64)"
                name = (f"Context {scene}, multiscale LiDAR and trainable multiscale radar, "
                        f"{direct}, input {model.fusion.input.in_features} -> 64")
            else:
                name = "Context E, Context C full-view LiDAR + radar (2 x 64)"
            objective = f"{options.mse_weight:g} mean x0 MSE over four steps"
        mode = (f"{name}, 4 DDIM steps with gradients, 128-channel x0, 50% pure noise / "
                f"50% cosine t=700–998, {objective} + ")
    else:
        mode = f"one reverse step, 128-channel x0, forward t={timestep}, {options.mse_weight:g} MSE + "
    print(f"Stage II {options.architecture}, 64/128/256 widths, {mode}"
          f"{options.bce_weight:g} {bce_name.upper()} "
          f"(occupied weight {options.occupied_weight:g}) · "
          f"{len(train.dataset):,} train / {len(val.dataset):,} val examples · "
          f"completed {start - 1}/{epochs} epochs")
    if trial_name:
        settings = identity["training"]
        print(f"Loss trial {trial_name} | MSE {settings['x0_mse_step_weights']} | "
              f"WBCE {settings['wbce_step_weights']} | GradNorm {settings.get('gradnorm', 'off')}")
        print("Validation always reports mean four-step MSE + final WBCE for comparison")
    if evaluate_only:
        print(f"Evaluation only | last completed epoch {start - 1} | best epoch {best_epoch} ({best:.3%})")
        epochs = start - 1
    if patience:
        print(f"Stopping after {patience} epochs without higher EMA validation exact in-gate IoU @0.5")
        if start > 1 and iou_stop(start - 1, best_epoch, patience)["stopped"]:
            print(f"Patience already reached at resume. Evaluating best epoch {best_epoch}.")
            epochs = start - 1
    if ij:
        print(f"Early stop after {IJ_PATIENCE} epochs without a lower "
              f"{identity['training']['early_stop_metric']}. Best checkpoint by exact in-gate IoU @0.5.")
        if stopping and stopping["stopped"]:
            print(f"Already stopped for WBCE at epoch {start - 1}. Skipping training.")
            epochs = start - 1

    def mse_text(metrics):
        return "" if occupancy_only else f"{mse_key}={metrics[mse_key]:.5f} "

    def validate(network, epoch, label):
        combined = not occupancy_only and (options.connected or speed != "original")
        if not occupancy_only and not combined:
            forward = _epoch(val, decoder, network, None, alpha, device, options, epoch,
                             label=f"{label} x0 MSE {epoch:03d}", conditioner=conditioner, batch_total=len(val))
        validation = _evaluate(val, decoder, network, alpha, device, options, threshold=.5,
                               split="val", conditioner=conditioner, include_bce=True,
                               **({"include_forward_mse": True} if combined else {}))
        if validation["validation_frames"] != len(val.dataset):
            raise RuntimeError("Incomplete validation losses")
        val_bce = validation_bce(validation, options.occupied_weight)
        val_loss = options.bce_weight * val_bce
        if not occupancy_only:
            forward_frames = validation["forward_frames"] if combined else forward["frames"]
            if forward_frames != len(val.dataset):
                raise RuntimeError("Incomplete validation MSE")
            if not combined:
                validation[mse_key] = forward[mse_key]
            val_loss += options.mse_weight * validation[mse_key]
        if trial_name:
            val_loss = validation[mse_key] + val_bce
        validation.update(generated_bce=val_bce, total_loss=val_loss)
        if options.connected or scene:
            validation["wbce"] = val_bce
        if validation["missing_cell_additions"]["frames"] != len(val.dataset):
            raise RuntimeError("Incomplete validation IoU")
        return validation

    for epoch in range(start, epochs + 1):
        train.dataset.set_epoch(epoch)
        torch.manual_seed(args.seed + epoch)
        begin = time.perf_counter()
        training = _epoch(train, decoder, model, optimizer, alpha, device, options, epoch,
                          label=f"train {epoch:03d}", conditioner=conditioner, batch_total=len(train),
                          timing_limit=24 if epoch == start else 0)
        if options.connected or scene:
            training["wbce"] = training["generated_bce"]
        if trial_name:
            training.setdefault("task_weights", [options.mse_weight, options.bce_weight])
            wm, wb = training["task_weights"]
            last_wbce = training.get("wbce_steps_234", [training["wbce"]])[-1]
            print(f"Mean loss weights | MSE {wm:.5f} WBCE {wb:.5f} | final train WBCE {last_wbce:.5f}")
        validation = validate(model, epoch, "val")
        extra, summary = {}, ""
        if ema is not None:
            extra["raw_validation"] = validation
            summary = (f"raw val IoU={validation['missing_cell_additions']['iou']:.2%} "
                       f"{bce_name}={validation['generated_bce']:.5f} {mse_text(validation)}| EMA ")
            deterministic = options.zero_latent or scene in CONTEXT_CONTROLS
            print("Validating EMA on the same frames" + ("" if deterministic else " and noise seeds"))
            validation = validate(ema, epoch, "EMA val")
        val_bce, val_loss = validation["generated_bce"], validation["total_loss"]
        score = validation["missing_cell_additions"]["iou"]
        if patience and not math.isfinite(score):
            raise RuntimeError(f"Nonfinite EMA validation IoU at epoch {epoch}")
        if training["frames"] != len(train.dataset):
            raise RuntimeError("Incomplete SpConv epoch")
        if score > best:
            best_epoch = epoch
        best = max(best, score)
        selection = {"objective": "in_gate", "epoch": best_epoch, "threshold": .5, "iou": best}
        payload = {"identity": identity, "epoch": epoch, "model": model.state_dict(),
                   "optimizer": optimizer.state_dict(), "best_val_iou": best, "iou_selection": selection}
        if ema is not None:
            payload["ema_model"] = ema.state_dict()
            selection["weights"] = "ema"
        if getattr(options, "gradnorm", False):
            payload["gradnorm_state"] = options.loss_balancer.state_dict()
        progress = ""
        if patience:
            stopping = iou_stop(epoch, best_epoch, patience)
            payload["iou_stop"] = extra["iou_stop"] = stopping
            progress = f" | IoU patience {stopping['stale_epochs']}/{patience}"
        if ij:
            stopping = update_wbce_stop(stopping, epoch, val_bce)
            payload["early_stop"] = extra["early_stop"] = stopping
            progress = (f" | best WBCE={stopping['best_wbce']:.6f} (epoch {stopping['best_epoch']})"
                        f" | patience {stopping['stale_epochs']}/{IJ_PATIENCE}")
        atomic_checkpoint(latest, payload)
        if ij and stopping["best_epoch"] == epoch:
            atomic_checkpoint(folder / "best_val_wbce.ckpt", selected_checkpoint(payload))
        if epoch == best_epoch:
            atomic_checkpoint(folder / "best_in_gate_iou.ckpt", selected_checkpoint(payload))
            publish_best(folder / "best_in_gate_iou.ckpt", copy_to)
        elapsed = time.perf_counter() - begin
        if hasattr(model, "k_recompute") and options.connected:
            extra.update(k_recompute=model.k_recompute, k_reuse=model.k_reuse)
        write_history(folder, {"epoch": epoch, "train": training, "validation": validation,
                               "seconds": elapsed, "best": selection, **extra})
        plain = f"plain_bce={validation['validation_generated_bce']:.5f} " if options.occupied_weight != 1. else ""
        train_name = "progressive_wbce" if getattr(model, "progressive_wbce", False) else bce_name
        print(f"Epoch {epoch:03d} | train loss={training['total_loss']:.5f} "
              f"{mse_text(training)}{train_name}={training['generated_bce']:.5f} "
              f"| {summary}val loss={val_loss:.5f} {mse_text(validation)}{bce_name}={val_bce:.5f} {plain}"
              f"| val exact in-gate @0.5={score:.2%} | best={best:.2%} (epoch {best_epoch})"
              f"{progress} | {elapsed:.1f}s")
        if scene == "E" or scene in RADAR_CONTEXTS:
            def steps(metrics):
                return " / ".join(f"{value:.6f}" for value in metrics["x0_mse_steps"])
            print(f"x0 MSE steps 1–4 | train {steps(training)} | "
                  f"{'EMA ' if ema is not None else ''}val {steps(validation)}")
        if patience and stopping["stopped"]:
            print(f"Early stop at epoch {epoch}. EMA validation IoU last improved at epoch {best_epoch}.")
            break
        if ij and stopping["stopped"]:
            print(f"Early stop at epoch {epoch}. Validation WBCE last improved at epoch {stopping['best_epoch']}.")
            break

    best_path = folder / "best_in_gate_iou.ckpt"
    manifest = json.loads((args.cache / "manifest.json").read_text(encoding="utf-8"))
    report = getattr(args, "report_thresholds", False)
    if report and not best_path.is_file():
        raise FileNotFoundError(f"Missing selected checkpoint at {best_path}")
    if best_path.is_file() and manifest["splits"].get("test"):
        selected = torch.load(best_path, map_location="cpu", weights_only=False)
        if selected["identity"] != identity or selected["epoch"] != best_epoch:
            raise RuntimeError("The selected checkpoint does not match this run")
        model.load_state_dict(selected["model"])
        collector = None
        baseline = None
        if hasattr(model, "scene_residuals") and not trial_name:
            # Hold EMA weights, gates, radar and initial state fixed while disabling LiDAR context.
            adapters = model.scene_residuals
            if scene in RADAR_CONTEXTS:
                adapters.lidar_enabled = False
            else:
                del model.scene_residuals
            try:
                masked = _evaluate(val, decoder, model, alpha, device, options, threshold=.5,
                                   split="val", conditioner=conditioner, include_bce=False)
            finally:
                if scene in RADAR_CONTEXTS:
                    adapters.lidar_enabled = True
                else:
                    model.scene_residuals = adapters
            baseline = masked["missing_cell_additions"]
            if baseline["frames"] != len(val.dataset):
                raise RuntimeError("Incomplete context-disabled validation")
        if report:
            from .occupancy_diagnostics import Scores, TransferredThreshold, report_thresholds
            print(f"Selecting threshold on validation only for best epoch {best_epoch}")
            scores = Scores()
            reference = _evaluate(val, decoder, model, alpha, device, options, threshold=.5,
                                  split="val", conditioner=conditioner, include_bce=True,
                                  collect_additions=scores)
            if reference["missing_cell_additions"]["frames"] != len(val.dataset):
                raise RuntimeError("Incomplete threshold validation")
            directory = folder / "thresholds"
            directory.mkdir(exist_ok=True)
            stats = scores.summarize(directory, reference)
            threshold = stats["best_grid"]["threshold"]
            print(f"Scoring test at 0.500 and validation-selected {threshold:.3f}")
            collector = TransferredThreshold(threshold, device)
        if baseline is not None:
            if report and baseline["eligible_target"] != reference["missing_cell_additions"]["eligible_target"]:
                raise RuntimeError("The evaluation targets changed when context was disabled")
            enabled = stats["fixed"]["iou"] if report else best
            delta = 100 * (enabled - baseline["iou"])
            print(f"Same selected epoch {best_epoch} | val @0.5 with LiDAR context {enabled:.3%} "
                  f"disabled {baseline['iou']:.3%} | difference {delta:+.3f} pp")
            write_json(folder / "context_ablation.json", dict(
                checkpoint_epoch=best_epoch, threshold=.5, with_context=enabled,
                without_context=baseline, delta_pp=delta))
        result = _evaluate(loader("test"), decoder, model, alpha, device, options, threshold=.5,
                           split="test", conditioner=conditioner, include_bce=False, collect_additions=collector)
        if result["missing_cell_additions"]["frames"] != sum(s["count"] for s in manifest["splits"]["test"]):
            raise RuntimeError("Incomplete test evaluation")
        write_json(folder / "test.json", {"checkpoint_epoch": selected["epoch"], **result})
        print(f"Test exact in-gate @0.5={result['missing_cell_additions']['iou']:.2%}")
        if report:
            report_thresholds(folder, selected, stats, collector.summarize(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("clean", "faulty", "radar", "encoders", "spconv", "all"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--encoders", type=Path, help="Use an existing compatible encoder trio for spconv")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--encoder-epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--ssd-index", type=Path)
    parser.add_argument("--activation-checkpoint", action="store_true")
    parser.add_argument("--k-recompute", type=int, choices=range(5), default=4,
                        help="How many of K's four steps to checkpoint during training")
    parser.add_argument("--k-reuse", action="store_true", help="Share K's radar inputs within each rollout")
    parser.add_argument("--benchmark-report", type=Path)
    parser.add_argument("--buffer-mib", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=3103)
    forward = parser.add_mutually_exclusive_group()
    forward.add_argument("--forward-timestep", type=int, choices=range(1000), metavar="0–999")
    forward.add_argument("--forward-min-timestep", type=int, choices=range(1000), default=0, metavar="0–999",
                         help="Sample cosine forward timesteps uniformly from this value through 999")
    parser.add_argument("--equal-loss-weights", action="store_true", help="Use 1 MSE + 1 BCE for SpConv")
    forward.add_argument("--ablation-f", action="store_true",
                         help="Zero latent input, one SpConv pass, occupancy loss only")
    forward.add_argument("--ablation-g", action="store_true",
                         help="Pure Gaussian input, one SpConv pass, occupancy loss only")
    forward.add_argument("--ablation-h", action="store_true",
                         help="Four connected DDIM steps with equal final latent MSE and WBCE weights")
    forward.add_argument("--ablation-i", action="store_true", help="Cosine noise prediction and final WBCE")
    forward.add_argument("--ablation-j", action="store_true", help="Cosine velocity prediction and final WBCE")
    forward.add_argument("--ablation-k", action="store_true", help="H with both sensor adapters fed by radar")
    forward.add_argument("--scene-context", choices=("B", "C", "E", *RADAR_CONTEXTS, *CONTEXT_CONTROLS),
                         help="Full-view LiDAR at the bottleneck (B) or all scales (C). "
                              "E adds x0 supervision at each of C's four DDIM steps. "
                              "R1 and R2 add multiscale radar to E, without and with direct radar inputs. "
                              "C_direct and C_refine4 start from zeros without diffusion.")
    control = parser.add_mutually_exclusive_group()
    control.add_argument("--evaluate-only", action="store_true",
                         help="Skip training and score the selected context checkpoint")
    control.add_argument("--iou-patience", type=int, default=0,
                         help="Stop context training after N epochs without improving EMA validation IoU")
    parser.add_argument("--occupied-weight", type=float,
                        help="Multiplier for occupied BCE terms, with mean over all eligible voxels")
    parser.add_argument("--report-thresholds", action="store_true",
                        help="After training, evaluate 0.5 and the validation-selected threshold on test")
    parser.add_argument("--ema-decay", type=float, help="Track EMA and select by EMA validation IoU")
    parser.add_argument("--benchmark-frames", type=int, default=0)
    parser.add_argument("--spconv-speed", choices=("original", "serial", "batched"), default="original")
    parser.add_argument("--benchmark-resume", action="store_true")
    parser.add_argument("--best-copy", type=Path)
    parser.add_argument("--loss-trial", choices=VARIANTS)
    args = parser.parse_args()
    if args.loss_trial and (args.scene_context != "E" or args.benchmark_frames
                            or args.benchmark_resume or not args.ema_decay):
        parser.error("--loss-trial requires Context E training with EMA")
    if args.iou_patience < 0:
        parser.error("--iou-patience must be nonnegative")
    if (args.evaluate_only or args.iou_patience) and (
            not args.scene_context or not args.ema_decay or args.benchmark_frames):
        parser.error("Context run controls require --scene-context and --ema-decay without benchmarking")
    pair = args.ablation_k or bool(args.scene_context)
    connected = args.ablation_h or args.ablation_i or args.ablation_j or pair
    if args.scene_context and (not args.ssd_index or args.spconv_speed == "original"):
        parser.error("Use --ssd-index and --spconv-speed batched or serial for scene context")
    if args.scene_context and args.benchmark_frames and not args.activation_checkpoint:
        parser.error("Use --activation-checkpoint for the K rollout benchmark")
    if connected and args.phase != "spconv":
        parser.error("Ablations H/I/J/K require the SpConv phase")
    if args.occupied_weight is None:
        args.occupied_weight = 3.5 if connected else 1.
    if (args.ablation_f or args.ablation_g) and (args.phase != "spconv" or args.equal_loss_weights):
        parser.error("Ablations F/G require SpConv with only the occupancy loss")
    if not 0 < args.occupied_weight < float("inf") or (args.occupied_weight != 1. and args.phase != "spconv"):
        parser.error("--occupied-weight requires SpConv and a finite positive weight")
    if args.report_thresholds and (args.phase != "spconv" or args.benchmark_frames):
        parser.error("--report-thresholds requires SpConv training")
    if (args.k_reuse or args.k_recompute != 4) and not (pair and args.activation_checkpoint):
        parser.error("K execution options require the radar pair with --activation-checkpoint")
    if args.ema_decay is not None and (not 0 < args.ema_decay < 1 or args.phase != "spconv" or
                                       (args.benchmark_frames and not (pair and args.ssd_index))):
        parser.error("--ema-decay requires SpConv training and a decay strictly between 0 and 1")
    if args.benchmark_resume and not (args.ssd_index and args.benchmark_frames and args.phase == "spconv"):
        parser.error("--benchmark-resume requires a SpConv SSD benchmark")
    if args.spconv_speed != "original" and not (args.ssd_index and args.phase == "spconv"):
        parser.error("Optimized inputs require the SpConv SSD phase")
    if min(args.epochs, args.encoder_epochs, args.batch_size, args.buffer_mib) < 1 or args.lr <= 0:
        parser.error("Epochs, batch size, buffer size, and learning rate must be positive")
    if args.workers < 0 or (args.ssd_index is None and args.workers > 1):
        parser.error("Multiple data workers require --ssd-index")
    if args.benchmark_frames < 0 or args.benchmark_frames % args.batch_size:
        parser.error("Benchmarking requires a whole number of batches")
    if args.benchmark_frames:
        if args.phase in ("all", "encoders") or (args.phase != "spconv" and not args.ssd_index):
            parser.error("Benchmark one stage at a time with the SSD index")
        if args.ssd_index and not args.benchmark_report:
            parser.error("Supply --benchmark-report for SSD trials")
    if args.encoders and args.phase != "spconv":
        parser.error("--encoders is for the spconv phase")
    if not (args.cache / "manifest.json").is_file():
        parser.error("Build the HDD cache before training")
    if args.ssd_index and args.ssd_index.name != sha256(args.cache / "manifest.json"):
        parser.error("SSD index belongs to a different cache")
    manifest = json.loads((args.cache / "manifest.json").read_text(encoding="utf-8"))
    required = ("train",) if args.benchmark_frames else ("train", "val")
    if args.report_thresholds:
        required += ("test",)
    if any(not manifest["splits"].get(split) for split in required):
        parser.error("The cache has no usable examples in a required split")
    if not torch.cuda.is_available():
        parser.error("Training requires the Ubuntu CUDA/MinkowskiEngine/spconv environment")
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    if args.phase != "spconv":
        from .encoders import train_encoders
        train_encoders(args, device)
    if args.phase in ("all", "spconv"):
        train_spconv(args, device)


if __name__ == "__main__":
    main()
