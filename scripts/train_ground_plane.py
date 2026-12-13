"""Train the direct LiDAR-only RANSAC plane-band experiment."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.radar_lidar_stage2.ground_plane_direct import (
    VERSION, DirectGround, centres, objective, plane_inputs, predict, reconstruct, supervise)
from models.radar_lidar_stage2.parallel_threshold_sweep import best_iou_breakpoints
from scripts.train_ground_lidar_completion import (
    GroundFrames, RangeView, _occupancy, _rows, _save, _summary, occupancy_counts)
from scripts.validation_early_stop import advance, halve_lr_on_plateau, restore


class PlaneFrames(GroundFrames):
    def __init__(self, cache, split, limit=None):
        config = SimpleNamespace(data_cache_root=cache / "fixed_frames",
                                 faulty_root=cache / "partial_loss_faults",
                                 fault_region_root=cache / "fault_regions", seed=3103)
        super().__init__(config, split, RangeView(), limit)

    def sample(self, index, *, scans=False):
        frame, region, faulty, clean = self.read_scans(index)
        seed = self.seed + int(frame)
        inputs = plane_inputs(faulty, region, seed)
        labels = supervise(inputs, clean, region, seed)
        row = dict(frame_id=frame, **inputs, **labels)
        if scans:
            row.update(clean=clean, faulty=faulty)
        return row

    def __getitem__(self, index):
        return self.sample(index)


class Validation:
    """Ground IoU uses labelled frames. Full-scene IoU includes every frame."""
    def __init__(self):
        self.base_tp = self.base_union = self.labelled = self.frames = 0
        self.counts = dict(predicted=0, eligible_target=0, exact_tp=0, tolerant_tp_0p2m=0)
        self.ground_scores, self.ground_hits, self.full_scores, self.full_hits = [], [], [], []
        self.prior_error = self.height_error = 0.

    def add(self, row, scores, geometry):
        tp, union = row["baseline"]
        self.frames += 1
        self.base_tp += tp
        self.base_union += union
        self.full_scores.append(scores)
        self.full_hits.append(row["full_hits"])
        if not row["labelled"]:
            return
        self.labelled += 1
        positive = row["positive"]
        self.ground_scores.append(scores)
        self.ground_hits.append(positive)
        self.prior_error += float(np.abs(row["targets"][positive, 2]).sum())
        if len(scores):
            xyz = reconstruct(row["cells"], row["plane"], geometry)
            truth = centres(row["cells"])[positive]
            truth[:, :2] += row["targets"][positive, :2]
            truth[:, 2] = truth[:, :2] @ row["plane"][:2] + row["plane"][2] + row["targets"][positive, 2]
            self.height_error += float(np.abs(xyz[positive, 2] - truth[:, 2]).sum())
        else:
            xyz = np.empty((0, 3))
        counts = occupancy_counts(_occupancy(xyz[scores >= .5]), _occupancy(row["reference"]))
        for key in counts:
            self.counts[key] += counts[key]

    def finish(self):
        target = self.counts["eligible_target"]
        if not target or not self.base_union:
            raise ValueError("No validation ground reference or empty scene")
        ground_hits = np.concatenate(self.ground_hits)
        covered = int(ground_hits.sum())
        ground, = best_iou_breakpoints(np.concatenate(self.ground_scores), ground_hits, ((0, target),))
        full, = best_iou_breakpoints(np.concatenate(self.full_scores), np.concatenate(self.full_hits),
                                     ((self.base_tp, self.base_union),))
        baseline = self.base_tp / self.base_union
        return dict(frames=self.frames, labelled=self.labelled, reference=target, covered=covered,
                    prior_mae_m=self.prior_error / max(covered, 1),
                    predicted_mae_m=self.height_error / max(covered, 1),
                    fixed=_summary(self.counts), ground=ground, full_scene=full,
                    baseline=baseline, full_gain=full["iou"] - baseline)


def run_epoch(model, loader, device, epoch, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals = np.zeros(3)
    steps = 0
    validation = None if training else Validation()
    desc = f"Ground plane {'train' if training else 'val'} {epoch:03d}"
    for batch in tqdm(loader, desc=desc, unit="batch"):
        rows = [r for r in batch if len(r["cells"]) and (not training or r["labelled"])]
        if not training:
            for r in batch:
                if not len(r["cells"]):
                    validation.add(r, np.empty(0, np.float32), np.empty((0, 3)))
        if not rows:
            continue
        with torch.set_grad_enabled(training):
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits, offsets = predict(model, rows, device)
            if any(r["labelled"] for r in rows):
                mask = torch.as_tensor(np.concatenate([np.full(len(r["cells"]), r["labelled"])
                                                       for r in rows]), device=device)
                pos = torch.as_tensor(np.concatenate([r["positive"] for r in rows]), device=device)
                target = torch.as_tensor(np.concatenate([r["targets"] for r in rows]), device=device)
                terms = objective(logits[mask], offsets[mask], pos[mask], target[mask])
                if training:
                    terms[0].backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                    optimizer.step()
                totals += torch.stack(terms).detach().cpu().numpy()
                steps += 1
            if not training:
                scores, geometry = logits.sigmoid().cpu().numpy(), offsets.cpu().numpy()
                start = 0
                for r in rows:
                    end = start + len(r["cells"])
                    validation.add(r, scores[start:end], geometry[start:end])
                    start = end
    if not steps or not np.isfinite(totals).all():
        raise RuntimeError(f"No valid loss for {desc}")
    result = dict(zip(("loss", "bce", "geometry"), (totals / steps).tolist()))
    if not training:
        print("Selecting exact IoU thresholds for ground and full scene", flush=True)
        result.update(validation.finish())
    return result


def display(epoch, train, val):
    print(f"Epoch {epoch:03d} | " + " | ".join(
        name + " " + " ".join(f"{k}={part[k]:.5f}" for k in ("loss", "bce", "geometry"))
        for name, part in (("train", train), ("val", val))))
    fixed = val["fixed"]
    print(f"  Ground @0.5 | exact IoU={fixed['exact_iou']:.2%} IoU@0.2m={fixed['iou_0p2m']:.2%} "
          f"P/R={fixed['precision']:.2%}/{fixed['recall']:.2%} FP={fixed['false_additions']:,}")
    print(f"  Labelled {val['labelled']}/{val['frames']} | band covers "
          f"{val['covered']:,}/{val['reference']:,} ground voxels ({val['covered']/val['reference']:.2%}) "
          f"| height MAE on positive sites {val['prior_mae_m']:.4f} -> {val['predicted_mae_m']:.4f} m")
    for mode in ("ground", "full_scene"):
        row = val[mode]
        threshold = "no additions" if row["threshold"] is None else f"{row['threshold']:.9g}"
        extra = (f" | faulty={val['baseline']:.2%} gain={100*val['full_gain']:+.3f} pp"
                 if mode == "full_scene" else "")
        print(f"  Tuned {mode} @{threshold} | exact IoU={row['iou']:.3%} "
              f"added TP={row['exact_tp']:,} FP={row['false_positive']:,}{extra}", flush=True)


def train(args, device):
    torch.manual_seed(3103)
    train_set = PlaneFrames(args.cache, "train", 16 if args.smoke else None)
    val_set = PlaneFrames(args.cache, "val", 8 if args.smoke else None)
    identity = dict(version=VERSION, train=train_set.identity, val=val_set.identity)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    last = out / "last.ckpt"
    saved = torch.load(last, map_location="cpu", weights_only=True) if last.exists() else None
    if saved and saved["identity"] != identity:
        raise ValueError("Plane-run checkpoint does not match this cache")
    model = DirectGround().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    state = restore(saved, 15)
    best = {}
    start = 1
    if saved:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        best = saved["best"]
        start = saved["epoch"] + 1
        print(f"Resuming after epoch {start-1}")
    if state["stopped"] or start > args.epochs:
        print("Training already complete")
        return

    def loader(dataset, shuffle):
        return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle, collate_fn=_rows,
                          num_workers=args.workers, persistent_workers=args.workers > 0)

    train_loader, val_loader = loader(train_set, True), loader(val_set, False)
    print(f"Direct ground SpConv 64/128/256 | {sum(p.numel() for p in model.parameters()):,} parameters "
          f"| {len(train_set)} train / {len(val_set)} val | 1.5 BCE + 0.5 Smooth L1 | {out}")
    for epoch in range(start, args.epochs + 1):
        torch.manual_seed(3103 + epoch)
        trained = run_epoch(model, train_loader, device, epoch, optimizer)
        val = run_epoch(model, val_loader, device, epoch)
        state = advance(state, val["loss"], epoch)
        halve_lr_on_plateau(optimizer, state, 5)
        metrics = dict(epoch=epoch, train=trained, val=val, lr=optimizer.param_groups[0]["lr"])
        payload = dict(identity=identity, epoch=epoch, model=model.state_dict(), metrics=metrics)
        for mode in ("ground", "full_scene"):
            if mode not in best or val[mode]["iou"] > best[mode]["iou"]:
                best[mode] = dict(epoch=epoch, **val[mode])
                _save(out / f"best_{mode}_iou.ckpt", dict(payload, selection=best[mode]))
                print(f"  Saved best {mode} checkpoint at epoch {epoch}")
        _save(last, dict(payload, best=best, optimizer=optimizer.state_dict(), early_stop=state))
        with (out / "history.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(metrics) + "\n")
        display(epoch, trained, val)
        if state["stopped"]:
            print("Stopping after 15 epochs without validation loss improvement")
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=75)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.output = args.output / "smoke"
        args.epochs = 1
    if not torch.cuda.is_available():
        parser.error("CUDA and SpConv are required for direct training")
    train(args, torch.device("cuda"))


if __name__ == "__main__":
    main()
