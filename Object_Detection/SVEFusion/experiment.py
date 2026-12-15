"""Train, smoke-test, or evaluate a frozen SVEFusion model on matched VoD inputs."""

import argparse
import csv
from functools import partial
from itertools import islice
import json
from math import ceil
from pathlib import Path
import pickle
import subprocess
import sys
import time

import numpy as np
import torch
from tensorboardX import SummaryWriter
from torch.utils.data import DataLoader
from tqdm import tqdm

from common import CLASSES, INTEGRATION, MODES, UPSTREAM, atomic, json_file, read_json, sha256
from detector import make_dataset
from metrics import THRESHOLDS, evaluation
from pcdet.models import build_network, load_data_to_gpu, model_fn_decorator
from pcdet.utils.loss_utils import SigmoidFocalClassificationLoss
from pcdet.utils.common_utils import mask_points_by_range
from pcdet.utils.common_utils import set_random_seed
from train_utils.optimization import build_optimizer, build_scheduler


def collate_microbatches(frames, *, collate, size):
    return [collate(frames[start:start + size]) for start in range(0, len(frames), size)]


def loader(dataset, batch, workers, *, shuffle=False, seed=666, micro_batch=None):
    collate = dataset.collate_batch
    if micro_batch is not None and micro_batch < batch:
        collate = partial(collate_microbatches, collate=collate, size=micro_batch)
    return DataLoader(dataset, batch_size=batch, num_workers=workers, pin_memory=True,
                      shuffle=shuffle, collate_fn=collate,
                      generator=torch.Generator().manual_seed(seed))


@torch.inference_mode()
def predict(model, dataset, workers, batch, output=None):
    model.eval()
    torch.cuda.reset_peak_memory_stats()
    results, elapsed = [], 0.0
    for sample in tqdm(loader(dataset, batch, workers), desc="VoD inference", unit="batch"):
        load_data_to_gpu(sample)
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        predictions, _ = model(sample)
        stop.record()
        stop.synchronize()
        elapsed += start.elapsed_time(stop)
        results.extend(dataset.generate_prediction_dicts(sample, predictions, list(CLASSES), output_path=output))
    if [row["frame_id"] for row in results] != [i["point_cloud"]["lidar_idx"] for i in dataset.vod_infos]:
        raise ValueError("Validation prediction IDs/order differ")
    return results, {"inference_ms_frame": elapsed / len(results),
                     "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024 ** 3,
                     "parameters": sum(p.numel() for p in model.parameters())}


def load_experiment(args, mode, split, training=False, limit=None):
    cfg, dataset = make_dataset(args.data / "configs" / f"{mode}_{split}.yaml", training, limit)
    if not len(dataset):
        raise ValueError(f"No {split} dataset infos. Run prepare first.")
    return cfg, dataset


def startup():
    if not torch.cuda.is_available():
        raise RuntimeError("The pinned SVEFusion model requires a working CUDA environment")
    info = torch.cuda.get_device_properties(0)
    return dict(python=sys.version.split()[0], torch=torch.__version__, cuda=torch.version.cuda,
                gpu=info.name, compute_capability=[info.major, info.minor],
                free_gpu_bytes=torch.cuda.mem_get_info()[0], upstream=UPSTREAM, integration=INTEGRATION)


def smoke_identity(args):
    env = startup()
    return {"data": sha256(args.data / "dataset.json"), "integration": INTEGRATION,
            "driver": sha256(Path(__file__)), "gpu": env["gpu"], "cuda": env["cuda"],
            "torch": env["torch"], "precision": training_precision(args),
            "batch_size_override": args.batch_size, "micro_batch_size_override": args.micro_batch_size}


def latest_checkpoint(path, payload):
    atomic(path, lambda handle: torch.save(payload, handle))


def training_precision(args):
    if args.bf16:
        return "bf16"
    return "fp16" if args.amp else "fp32"


def focal_inputs_fp32(_module, inputs):
    # The upstream backbone sums focal outputs over all occupied voxels before dividing.
    # Keep both the per-voxel math and the reduction out of FP16.
    return tuple(value.float() for value in inputs)


def training_model(cfg, dataset, precision):
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("The selected CUDA device does not support BF16")
    model = build_network(cfg.MODEL, len(CLASSES), dataset).cuda()
    for module in model.modules():
        if isinstance(module, SigmoidFocalClassificationLoss):
            module.register_forward_pre_hook(focal_inputs_fp32)
    return model


def batch_loss(forward, model, sample, precision):
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    with torch.cuda.amp.autocast(enabled=precision != "fp32", dtype=dtype):
        loss, components, _ = forward(model, sample)
    if not torch.isfinite(loss):
        bad = {name: value for name, value in components.items()
               if isinstance(value, (float, np.floating)) and not np.isfinite(value)}
        raise FloatingPointError(f"Nonfinite {precision} loss at sample {sample['frame_id']}. "
                                 f"Nonfinite components: {bad}")
    return loss, components


def backward_batch(forward, model, sample, optimizer, scaler, precision, grad_clip):
    optimizer.zero_grad()
    if isinstance(sample, list) and len(sample) > 1:
        frame_count = sum(part["batch_size"] for part in sample)
        total_loss, components = 0.0, {}
        for index, part in enumerate(sample):
            if index:
                # The upstream forward increments this buffer. Count each effective batch once.
                model.global_step.sub_(1)
            # OpenPCDet populates the batch dict with GPU tensors during forward.
            loss, terms = batch_loss(forward, model, part.copy(), precision)
            weight = part["batch_size"] / frame_count
            scaler.scale(loss * weight).backward()
            total_loss = total_loss + loss.detach() * weight
            for name, value in terms.items():
                if isinstance(value, torch.Tensor) and value.numel() == 1:
                    value = value.detach()
                elif not np.isscalar(value):
                    continue
                components[name] = components.get(name, 0.0) + value * weight
            del loss, terms
    else:
        part = sample[0] if isinstance(sample, list) else sample
        loss, components = batch_loss(forward, model, part, precision)
        scaler.scale(loss).backward()
        total_loss = loss.detach()
    scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    return total_loss, components, bool(torch.isfinite(norm))


def train(args, mode, smoke=False):
    versions = startup()
    set_random_seed(args.seed)
    precision = training_precision(args)
    smoke_frames = max(4, args.batch_size or 4)
    cfg, training = load_experiment(args, mode, "val", True, limit=smoke_frames if smoke else None)
    _, validation = load_experiment(args, mode, "val", limit=3 if smoke else None)
    batch = args.batch_size or cfg.OPTIMIZATION.BATCH_SIZE_PER_GPU
    micro_batch = args.micro_batch_size or batch
    if micro_batch > batch:
        raise ValueError("Microbatch size must be at most the batch size")
    splits = read_json(args.data / "dataset.json")["splits"]
    schedule_epochs = args.epochs or cfg.OPTIMIZATION.NUM_EPOCHS
    epochs = 1 if smoke else schedule_epochs
    train_batches = loader(training, batch, args.workers, shuffle=True, seed=args.seed, micro_batch=micro_batch)
    model = training_model(cfg, training, precision)
    optimizer = build_optimizer(model, cfg.OPTIMIZATION)
    # Keep the first update on the full OneCycle schedule when smoke uses only a few frames.
    schedule_batches = ceil(len(splits["train"]) / batch) if smoke else len(train_batches)
    scheduler, _ = build_scheduler(optimizer, schedule_batches, schedule_epochs, -1, cfg.OPTIMIZATION)
    scaler = torch.cuda.amp.GradScaler(
        enabled=precision == "fp16", init_scale=cfg.OPTIMIZATION.get("LOSS_SCALE_FP16", 2**16))
    forward = model_fn_decorator()
    root = args.output / ("smoke" if smoke else "outputs") / mode
    root.mkdir(parents=True, exist_ok=True)
    latest = root / "latest.pth"
    run = dict(mode=mode, seed=args.seed, batch=batch, micro_batch_size=micro_batch,
               epochs=epochs, amp=args.amp, precision=precision,
               steps_per_epoch=len(train_batches), val_every=args.val_every,
               config_sha256=sha256(args.data / "configs" / f"{mode}_val.yaml"),
               data_sha256=sha256(args.data / "dataset.json"), upstream=UPSTREAM, integration=INTEGRATION)
    start, iteration, best = 1, 0, -1.0
    if args.resume and latest.is_file() and not smoke:
        state = torch.load(latest, map_location="cpu", weights_only=True)
        previous = dict(state["identity"])
        previous.setdefault("precision", "fp16" if previous["amp"] else "fp32")
        previous.setdefault("micro_batch_size", previous["batch"])
        previous_precision = previous["precision"]
        previous_micro_batch = previous["micro_batch_size"]
        change_precision = previous_precision != precision and (
            (args.resume_fp32 and precision == "fp32") or (args.resume_bf16 and precision == "bf16"))
        if change_precision:
            previous.update(precision=precision, amp=args.amp)
        if args.resume_fp32:
            previous["micro_batch_size"] = micro_batch
        if previous != run:
            raise ValueError("Resume must use the original configuration, data, and schedule")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if change_precision:
            print(f"{mode}: switching from {previous_precision} to {precision} after epoch {state['epoch']}",
                  flush=True)
        else:
            scaler.load_state_dict(state["scaler"])
        if previous_micro_batch != micro_batch:
            print(f"{mode}: accumulating microbatches of {micro_batch} for each batch of {batch}",
                  flush=True)
        start, iteration, best = state["epoch"] + 1, state["global_step"], state["best"]
    elif latest.exists() and not smoke:
        raise FileExistsError(f"Existing checkpoints under {root}. Use --resume.")
    json_file(root / "identity.json", run)
    json_file(root / "environment.json", versions)
    atomic(root / "dependencies.txt",
           lambda stream: stream.write(subprocess.check_output([sys.executable, "-m", "pip", "freeze"])))
    atomic(root / "config.yaml",
           lambda stream: stream.write((args.data / "configs" / f"{mode}_val.yaml").read_bytes()))
    json_file(root / "splits.json", splits)
    with SummaryWriter(str(root / "tensorboard")) as writer:
        for epoch in range(start, epochs + 1):
            set_random_seed(args.seed + epoch)
            train_batches.generator.manual_seed(args.seed + epoch)
            model.train()
            running = []
            batches = islice(train_batches, 1) if smoke else train_batches
            total = 1 if smoke else len(train_batches)
            for sample in tqdm(batches, total=total, desc=f"{mode} epoch {epoch}/{epochs}", unit="batch"):
                scheduler.step(iteration, epoch - 1)
                # The upstream scheduler produces NumPy scalars. Store plain floats in checkpoints.
                optimizer.lr = float(optimizer.lr)
                optimizer.mom = float(optimizer.mom)
                loss, components, finite_gradients = backward_batch(
                    forward, model, sample, optimizer, scaler, precision, cfg.OPTIMIZATION.GRAD_NORM_CLIP)
                if not finite_gradients and (smoke or precision != "fp16"):
                    parts = sample if isinstance(sample, list) else [sample]
                    frames = [frame for part in parts for frame in part["frame_id"]]
                    raise RuntimeError(f"Nonfinite {mode} gradients at frames {frames}")
                if smoke:
                    changed = next(param for param in model.parameters()
                                   if param.grad is not None and bool(param.grad.abs().max() > 0))
                    previous = changed.detach().clone()
                scaler.step(optimizer)
                scaler.update()
                if smoke and torch.equal(changed, previous):
                    raise RuntimeError("Smoke optimizer update did not change parameters")
                running.append(float(loss.detach()))
                writer.add_scalar("train/loss", running[-1], iteration)
                for key, value in components.items():
                    if np.isscalar(value) or isinstance(value, torch.Tensor) and value.numel() == 1:
                        writer.add_scalar("train/" + key, value, iteration)
                writer.add_scalar("train/lr", optimizer.lr, iteration)
                iteration += 1
            row = {"epoch": epoch, "train_loss": float(np.mean(running)), "precision": precision,
                   "micro_batch_size": micro_batch}
            improved = False
            if smoke or epoch % args.val_every == 0 or epoch == epochs:
                preds, resources = predict(model, validation, args.workers, 1)
                row["val"] = evaluation(validation.vod_infos, preds, {})["entire_area"]
                row["resources"] = resources
                score = row["val"]["3d_map"]
                if score is None:
                    raise ValueError("The validation subset has no eligible VoD ground truth")
                writer.add_scalar("val/3d_map", score, epoch)
                for name, ap in row["val"]["3d_ap"].items():
                    if ap is not None:
                        writer.add_scalar(f"val/{name}_3d_ap", ap, epoch)
                improved = score > best
                best = max(best, score)
            if not smoke:
                state = {"identity": run, "epoch": epoch, "global_step": iteration, "best": best,
                         "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                         "scaler": scaler.state_dict()}
                if improved:
                    latest_checkpoint(root / "best_map.pth", state)
                if epoch % args.save_every == 0 or epoch == epochs:
                    latest_checkpoint(root / f"epoch_{epoch:03d}.pth", state)
                latest_checkpoint(latest, state)
            with (root / "history.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
            print(mode, json.dumps(row), flush=True)


def smoke(args):
    references = []
    for mode in MODES:
        _, dataset = load_experiment(args, mode, "val", limit=2)
        samples = [dataset[i] for i in range(len(dataset))]
        for i, sample in enumerate(samples):
            if mode == "clean":
                references.append(sample)
                frame = str(sample["frame_id"])
                info = dataset.vod_infos[i]
                l_calib, r_calib = dataset.get_calib(frame, True)
                radar = dataset.get_pc(frame)[1]
                radar[:, :3] = l_calib.rect_to_lidar(r_calib.lidar_to_rect(radar[:, :3]))
                if dataset.dataset_cfg.FOV_POINTS_ONLY:
                    flag = dataset.get_fov_flag(l_calib.lidar_to_rect(radar[:, :3]),
                                                info["image"]["image_shape"], l_calib)
                    radar = radar[flag]
                if not len(radar):
                    radar = np.array([[0.1, 0.0, -2.9, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
                radar = radar[mask_points_by_range(radar, dataset.point_cloud_range)]
                np.testing.assert_allclose(sample["radar_points"], radar, atol=1e-4)
                boxes = info["annos"]
                keep = np.isin(boxes["name"], CLASSES)
                l, h, w = boxes["dimensions"][keep].T
                xyz = l_calib.rect_to_lidar(boxes["location"][keep])
                xyz[:, 2] += h / 2
                targets = np.column_stack((xyz, l, w, h, -np.pi / 2 - boxes["rotation_y"][keep]))
                np.testing.assert_allclose(sample["gt_boxes"][:, :7], targets, atol=1e-4)
            else:
                for key in ("frame_id", "radar_points", "gt_boxes"):
                    if not np.array_equal(references[i][key], sample[key]):
                        raise ValueError(f"Violated shared radar/calibration/box inputs in {mode}: {key}")
        train(args, mode, smoke=True)
    marker = args.output / "smoke" / "passed.json"
    json_file(marker, smoke_identity(args))
    print(f"All three SVEFusion smoke tests passed. Saved {marker}", flush=True)


def matrix(args):
    startup()
    root = args.output / "matrix" / args.split
    rows = []
    for trained in MODES:
        checkpoint = args.output / "outputs" / trained / "best_map.pth"
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["identity"]["data_sha256"] != sha256(args.data / "dataset.json"):
            raise ValueError(f"Data mismatch for {checkpoint}")
        for condition in (*MODES, "clean_raw") if args.raw_clean else MODES:
            cfg, dataset = load_experiment(args, condition, args.split)
            model = build_network(cfg.MODEL, len(CLASSES), dataset).cuda()
            model.load_state_dict(state["model"])
            out = root / trained / condition
            labels = out / "kitti"
            labels.mkdir(parents=True, exist_ok=True)
            predictions, resources = predict(model, dataset, args.workers, args.eval_batch_size, labels)
            atomic(out / "predictions.pkl", lambda stream: pickle.dump(predictions, stream))
            has_labels = all("annos" in row for row in dataset.vod_infos)
            scores = evaluation(dataset.vod_infos, predictions,
                                read_json(args.data / "faults" / f"{args.split}.json"), detailed=True) if has_labels else {}
            report = {"trained": trained, "input": condition, "frames": len(predictions),
                      "epoch": state["epoch"], "checkpoint_sha256": sha256(checkpoint),
                      "labels_available": has_labels, "iou_thresholds": dict(zip(CLASSES, THRESHOLDS)),
                      "scores": scores, **resources}
            json_file(out / "report.json", report)
            rows.append(report)
            print(trained, condition, scores.get("entire_area", "Prediction export only"), flush=True)
            del model
    json_file(root / "matrix.json", rows)
    table = []
    for item in rows:
        for scope, scores in (item["scores"] or {"unlabeled": {}}).items():
            row = {key: item[key] for key in ("trained", "input", "frames", "epoch", "inference_ms_frame",
                                               "peak_gpu_gib", "parameters")}
            row.update(scope=scope, map_3d=scores.get("3d_map"), map_bev=scores.get("bev_map"))
            for name in CLASSES:
                for metric, field in (("ap_3d", "3d_ap"), ("ap_bev", "bev_ap"), ("eligible", "eligible_gt")):
                    row[f"{name}_{metric}"] = scores.get(field, {}).get(name)
            table.append(row)
    with (root / "matrix.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "train", "matrix"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--micro-batch-size", type=int,
                        help="Split one optimizer batch into smaller forward/backward batches")
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--val-every", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=666)
    precision_options = parser.add_mutually_exclusive_group()
    precision_options.add_argument("--amp", action="store_true", help="Use FP16 autocast")
    precision_options.add_argument("--bf16", action="store_true", help="Use BF16 autocast")
    parser.add_argument("--resume", action="store_true")
    resume_precision = parser.add_mutually_exclusive_group()
    resume_precision.add_argument("--resume-fp32", action="store_true",
                                  help="Resume a checkpoint in FP32 while keeping its training schedule")
    resume_precision.add_argument("--resume-bf16", action="store_true",
                                  help="Resume with BF16 autocast while keeping the training schedule")
    parser.add_argument("--raw-clean", action="store_true")
    args = parser.parse_args()
    settings = [args.epochs, args.batch_size, args.micro_batch_size,
                args.eval_batch_size, args.val_every, args.save_every]
    if args.workers < 0 or any(value is not None and value < 1 for value in settings):
        parser.error("Provide valid epochs, batch sizes, workers and checkpoint intervals")
    if args.resume_fp32 or args.resume_bf16:
        if args.phase != "train" or args.amp or (args.resume_fp32 and args.bf16):
            parser.error("Use --resume-fp32 or --resume-bf16 with train and its matching precision")
        args.bf16 = args.resume_bf16
        args.resume = True
    if args.phase == "smoke":
        smoke(args)
    elif args.phase == "train":
        passed = args.output / "smoke" / "passed.json"
        if not passed.is_file() or read_json(passed) != smoke_identity(args):
            parser.error("Run the three-mode smoke on these inputs, GPU, AMP and batch settings first")
        for mode in (args.mode,) if args.mode else MODES:
            train(args, mode)
    else:
        matrix(args)
