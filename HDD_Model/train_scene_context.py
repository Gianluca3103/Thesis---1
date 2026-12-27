"""Train the measured-scene codec before either AURA context experiment."""

import argparse
import csv
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

from models.lidar_encoder_ablation import LidarLatentEncoder
from .encoders import clean_collate
from .scene_context import VERSION, TAG, SceneAutoencoder, target_grid
from .shards import make_loader, write_json
from .train import atomic_checkpoint, sha256

OCCUPIED_WEIGHT = 3.5


def reconstruction_counts(logits, truth):
    if logits.shape != truth.shape or truth.dtype != torch.bool:
        raise ValueError("Expected aligned occupancy logits and boolean targets")
    pred = logits.detach() >= 0  # sigmoid >= 0.5
    return torch.stack(((pred & truth).sum(), (pred & ~truth).sum(), (~pred & truth).sum()))


def summary(counts):
    tp, fp, fn = map(int, counts)
    return dict(tp=tp, fp=fp, fn=fn, exact_iou=tp/max(1,tp+fp+fn),
                precision=tp/max(1,tp+fp), recall=tp/max(1,tp+fn))


def epoch(voxel, net, loader, device, label, optimizer=None):
    net.train(optimizer is not None)
    voxel.eval()
    totals = torch.zeros(3, device=device, dtype=torch.long)
    total_loss = torch.zeros((), device=device, dtype=torch.float64)
    weight = torch.tensor(OCCUPIED_WEIGHT, device=device)
    frames = 0
    with torch.set_grad_enabled(optimizer is not None):
        for batch in tqdm(loader, desc=label, unit="batch", dynamic_ncols=True):
            cells = batch["coordinates"].to(device, non_blocking=True)
            n = len(batch["frame_ids"])
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                source, codes = voxel(cells)
            latent = net.encode(source, codes, n)[-1]
            logits = net.decode(latent)
            truth = target_grid(cells, n, net.shape)
            loss = F.binary_cross_entropy_with_logits(logits, truth.float(), pos_weight=weight)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite scene loss on {batch['frame_ids']}")
            totals += reconstruction_counts(logits, truth)
            total_loss += loss.detach() * n
            frames += n
            if optimizer is not None:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
    if frames != len(loader.dataset) or not frames:
        raise RuntimeError(f"Incomplete {label}: {frames} views")
    return dict(frames=frames, loss=float(total_loss)/frames, **summary(totals.tolist()))


def train(work, device, epochs=5, batch_size=4, workers=2, seed=3103, *, skip_test=False):
    root = work / TAG
    root.mkdir(exist_ok=True)
    cache = work / "cache"
    digest = sha256(cache / "manifest.json")
    index = work / "ssd_index" / digest
    encoders = work / "aeva20_5_5_100_x0_t999/models/autoencoders"
    source_path = encoders / "faulty_lidar_voxel/best.ckpt"
    saved = torch.load(source_path, map_location="cpu", weights_only=True)
    if (saved["identity"]["manifest_sha256"] != digest or saved["variant"] != "voxelnet"
            or not saved["fine_grid"] or saved["decoder_sha256"] != sha256(encoders / "clean_lidar/best.ckpt")):
        raise ValueError("Faulty VoxelNet does not match the cache or frozen clean decoder")
    identity = dict(version=VERSION, manifest_sha256=digest, voxel_sha256=sha256(source_path),
                    batch_size=batch_size, seed=seed, lr=.001, pos_weight=OCCUPIED_WEIGHT)
    torch.manual_seed(seed)
    voxel = LidarLatentEncoder("voxelnet", 64, fine_grid=True)
    voxel.load_state_dict(saved["model_state"])
    voxel.to(device).eval().requires_grad_(False)
    net = SceneAutoencoder().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=identity["lr"], weight_decay=1e-4)
    latest, best = root/"last.ckpt", root/"best.ckpt"
    start, best_iou, best_epoch, history = 1, -math.inf, 0, []
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError(f"Incompatible run at {latest}")
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        start, best_iou, best_epoch = state["epoch"]+1, state["best_iou"], state["best_epoch"]
        if not best.is_file() and state["epoch"] != best_epoch:
            raise FileNotFoundError(f"Missing earlier selected weights {best}")
        if state["epoch"] == best_epoch and (not best.exists() or
                torch.load(best, map_location="meta", weights_only=True)["epoch"] != best_epoch):
            atomic_checkpoint(best, {k:v for k,v in state.items() if k != "optimizer"})
    elif best.exists():
        raise RuntimeError(f"Missing resume checkpoint alongside {best}")

    def loader(split):
        return make_loader(cache, split, batch_size, seed=seed, workers=workers, view="faulty",
                           index=index, collate=clean_collate)

    training, validation = loader("train"), loader("val")
    print(f"Frozen measured LiDAR VoxelNet | context AE | {len(training.dataset):,} train / "
          f"{len(validation.dataset):,} val | full-grid exact voxel IoU @0.5 | completed {start-1}/{epochs}")
    for i in range(start, epochs+1):
        training.dataset.set_epoch(i)
        torch.manual_seed(seed+i)
        a = epoch(voxel, net, training, device, f"LiDAR encode/decode train {i:03d}", optimizer)
        v = epoch(voxel, net, validation, device, f"LiDAR encode/decode val {i:03d}")
        improved = v["exact_iou"] > best_iou
        if improved:
            best_epoch, best_iou = i, v["exact_iou"]
        record = {"epoch":i, **{f"{split}_{k}":value for split, result in (("train",a),("val",v))
                                 for k,value in result.items()}}
        history.append(record)
        state = dict(identity=identity, model=net.state_dict(), epoch=i, best_iou=best_iou,
                     best_epoch=best_epoch, history=history)
        atomic_checkpoint(latest, {**state, "optimizer":optimizer.state_dict()})
        if improved:
            atomic_checkpoint(best, state)
        with (root/"history.csv").open("w", newline="", encoding="utf-8") as file:
            csv_out = csv.DictWriter(file, fieldnames=record.keys())
            csv_out.writeheader()
            csv_out.writerows(history)
        print(f"Epoch {i:03d} | train WBCE={a['loss']:.5f} exact IoU={a['exact_iou']:.3%} | "
              f"val WBCE={v['loss']:.5f} exact IoU={v['exact_iou']:.3%} "
              f"P/R={v['precision']:.3%}/{v['recall']:.3%} | best={best_iou:.3%} epoch {best_epoch}")
    selected = torch.load(best, map_location="cpu", weights_only=True)
    if selected["identity"] != identity or selected["epoch"] != best_epoch:
        raise RuntimeError(f"Wrong selected scene encoder in {best}")
    if skip_test:
        return best
    net.load_state_dict(selected["model"])
    test = epoch(voxel, net, loader("test"), device, "LiDAR encode/decode test")
    write_json(root/"test.json", dict(epoch=best_epoch, val_exact_iou=best_iou, **test))
    print(f"Selected epoch {best_epoch} | val {best_iou:.3%} | test exact IoU={test['exact_iou']:.3%} "
          f"P/R={test['precision']:.3%}/{test['recall']:.3%} | {best}")
    return best


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--skip-test", action="store_true")
    a = p.parse_args()
    if min(a.epochs, a.batch_size) < 1 or a.workers < 0:
        p.error("Expected positive epochs/batch size and nonnegative worker count")
    if not torch.cuda.is_available():
        p.error("Use the Stage II CUDA environment")
    train(a.work, torch.device("cuda"), a.epochs, a.batch_size, a.workers, skip_test=a.skip_test)
