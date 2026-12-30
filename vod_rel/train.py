"""Run in the existing Linux detector environment, never the R2 environment."""
import argparse
from copy import deepcopy
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from tqdm import tqdm

from vod_a import detectors as det
from vod_a.release import CLASSES, EVAL, SEED, fixed, read, sha, write
from vod_a.scores import ap
from pcdet.models.detectors.detector3d_template import Detector3DTemplate
from pcdet.models.dense_heads.anchor_head_single import AnchorHeadSingle

from .model import Backbone, GRID, EXTENT
from .protocol import best_epoch, local_inputs, measurements

trainer = det.trainer


class FogDataset(det.VoD):
    """Reuse the calibrated VoD loader. Do not silently resample negative frames."""

    def __init__(self, cfg, scans, infos, arm, train=False, beta="0.200"):
        self.arm = arm
        self.epoch_seed = 0
        super().__init__(cfg, scans, "L4DR", infos, train)
        self.beta = beta
        if arm == "rel":
            # Use all calibrated returns. REL constructs its own 3D voxels.
            self.data_processor.data_processor_queue = self.data_processor.data_processor_queue[:1]

    def __getitem__(self, i):
        if self.training:
            # Keep flips, rotation and scaling paired across arms even though
            # the L4DR point sampler consumes additional random numbers.
            fid = int(self.vod_infos[i]["point_cloud"]["lidar_idx"])
            np.random.seed([self.epoch_seed, fid])
        return super().__getitem__(i)

    def get_pc(self, idx):
        if self.added is not None:
            raise RuntimeError("Experiment B cannot consume R2 predictions")
        return measurements(self.scans, idx, self.beta, self.training)

    def prepare_data(self, data_dict):
        # OpenPCDet normally substitutes a different random frame for a frame
        # without GT. Preserve the split and let the head score negatives.
        if self.arm == "rel":
            # The legacy VoD sampler inserts a synthetic row on empty scans.
            for name in ("lidar_points", "radar_points"):
                points = data_dict[name]
                if (len(points) == 1 and np.allclose(points[0, :3], [.1, 0., -2.9])
                        and not points[0, 3:].any()):
                    data_dict[name] = points[:0]
        if self.training:
            calib = data_dict["calib"]
            data_dict["gt_boxes_mask"] = np.isin(data_dict["gt_names"], self.class_names)
            data_dict = self.data_augmentor.forward(data_dict=data_dict)
            data_dict["calib"] = calib
            names = data_dict.pop("gt_names")
            classes = np.array([self.class_names.index(n)+1 for n in names], dtype=np.float32)
            data_dict["gt_boxes"] = np.column_stack((data_dict["gt_boxes"], classes))
        elif "gt_boxes" in data_dict:
            raise RuntimeError("Evaluation inputs must not include ground truth")
        return self.data_processor.forward(data_dict=self.point_feature_encoder.forward(data_dict))


class REL(Detector3DTemplate):
    def __init__(self, cfg, dataset):
        super().__init__(cfg.MODEL, len(CLASSES), dataset)
        self.backbone = Backbone()
        head = deepcopy(cfg.MODEL.DENSE_HEAD)
        head.pop("USE_DIRECTION_CLASSIFIER", None)
        head.LOSS_CONFIG.LOSS_WEIGHTS.loc_weight = 1.
        self.dense_head = AnchorHeadSingle(
            head, self.backbone.output_channels, len(CLASSES), list(CLASSES),
            np.array(GRID[::-1]), np.array(EXTENT), predict_boxes_when_training=False)

    def forward(self, batch):
        values = self.backbone(batch["lidar_points"], batch["radar_points"], batch["batch_size"])
        batch["spatial_features_2d"] = values
        self.dense_head(batch)
        if self.training:
            loss, terms = self.dense_head.get_loss()
            return {"loss": loss}, terms, {}
        return self.post_processing(batch)


def evaluate(model, dataset, infos, workers):
    if dataset.training or any("annos" in x for x in dataset.vod_infos):
        raise RuntimeError("Evaluation loader contains labels")
    trainer.set_random_seed(SEED)
    if isinstance(model, REL):
        predictions, resources = trainer.predict(model, dataset, workers, 1)
    else:
        # PointPillarMask uses its stored dataset for the radar voxel cap.
        previous = model.dataset
        try:
            model.dataset = dataset
            predictions, resources = trainer.predict(model, dataset, workers, 1)
        finally:
            model.dataset = previous
    if any(not np.isfinite(row[key]).all() for row in predictions
           for key in ("score", "boxes_lidar")):
        raise FloatingPointError("Nonfinite predictions")
    return ap([i["annos"] for i in infos], predictions), resources


def train_epoch(model, loader, optimizer, scheduler, epoch, smoke):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total = 0.
    forward = trainer.model_fn_decorator()
    for i, batch in enumerate(tqdm(loader, desc="L4 train %03d" % epoch, unit="batch"), 1):
        loss, _, _ = forward(model, batch)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite loss at "+str(batch["frame_id"]))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
        if smoke and isinstance(model, REL):
            for block in model.backbone.virtual:
                if block.vlg[-1].weight.grad is None:
                    raise RuntimeError("No gradient for VLG")
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        total += float(loss.detach())
        if smoke:
            break
    return total/i


def seed_all(seed):
    random.seed(seed)
    trainer.set_random_seed(seed)


def save(path, state):
    det.atomic(path, lambda f: torch.save(state, f))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("rel", "l4dr"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    arm = args.arm
    seed = int(os.getenv("SEED", "3103"))
    epochs = int(os.getenv("EPOCHS", "100"))
    batch = int(os.getenv("BATCH", "8"))
    workers = int(os.getenv("WORKERS", "4"))
    if epochs < 1 or batch < 1 or workers < 0:
        raise ValueError("Invalid training settings")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required in the detector environment")
    source = Path(os.environ["L4_SOURCE"])/"radar5"
    base = Path(os.environ["B_WORK"])
    out = base/arm/("seed%d" % seed)
    out.mkdir(parents=True, exist_ok=True)
    vod = Path(os.environ["VOD"])
    upstream = Path(os.environ["DETECTOR"])/"upstream"
    scans, groups = local_inputs(vod, source)
    print("B", arm, "L4 | five sweeps |", {k:len(v) for k,v in groups.items()},
          "| GPU", torch.cuda.get_device_name(), "|", out)
    fixed(base/"split.json", groups)
    cfg = det.config(upstream, out, scans, "L4DR")
    if (tuple(cfg.DATA_CONFIG.POINT_CLOUD_RANGE) != EXTENT or
            cfg.DATA_CONFIG.SENSOR != "Fusion" or
            any(a["feature_map_stride"] != 2 for a in cfg.MODEL.DENSE_HEAD.ANCHOR_GENERATOR_CONFIG)):
        raise ValueError("Unexpected VoD detector geometry")
    origin = Path(__file__).parent
    identity = dict(arm=arm, seed=seed, batch=batch, epochs=epochs, workers=workers,
                    training_beta="0.200", sweeps=5, selection="inner L4 AP_R40 moderate mAP",
                    split=sha(base/"split.json"), release=sha(source/"release.json"),
                    config=sha(out/"L4DR.yaml"), source=sha(source/"run.json"),
                    code={p.name:sha(p) for p in origin.glob("*.py")},
                    detector=sha(Path(det.__file__)), scoring=sha(origin.parent/"vod_a/scores.py"),
                    torch_version=str(torch.__version__))
    if not args.smoke:
        fixed(out/"experiment.json", identity)
    seed_all(seed)
    empty = det.VoD(cfg, scans, "L4DR", [])

    def infos(part):
        ids = groups[part]
        if args.smoke:
            ids = ids[:max(8,batch)]
            part += "_smoke_%d" % batch
        return det.annotations(empty, ids, part, base, max(1, workers))

    fitting = infos("train")
    tuning = infos("tune")
    train = FogDataset(cfg, scans, fitting, arm, train=True)
    val = FogDataset(cfg, scans, tuning, arm)
    model = REL(cfg, train).cuda() if arm=="rel" else trainer.training_model(cfg, train, "fp32")
    train.epoch_seed = seed+1
    loader = trainer.loader(train, batch, workers, shuffle=True, seed=seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01, betas=(.9,.99))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=.003, epochs=epochs, steps_per_epoch=len(loader), pct_start=.4,
        div_factor=10., base_momentum=.85, max_momentum=.95)
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters | batch {batch} | "
          f"{workers} workers | {epochs} epochs | FP32")
    if args.smoke:
        loss = train_epoch(model, loader, optimizer, scheduler, 1, True)
        peak = torch.cuda.max_memory_allocated()/2**30
        scores, _ = evaluate(model, val, tuning, workers)
        print(f"Smoke passed: train loss {loss:.4f}, inner scoring {scores['R40_moderate']}, "
              f"training peak {peak:.2f} GiB. No weights saved.")
        return
    last, best = out/"last.pth", out/"best.pth"
    history = []
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError("Incompatible checkpoint")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history = state["history"]
        del state
        if best_epoch(history)==len(history) and (not best.exists() or
                torch.load(best, map_location="cpu", weights_only=True)["epoch"] != len(history)):
            # Also repairs a stop between writing last and best.
            save(best, dict(identity=identity, epoch=len(history), model=model.state_dict()))
        write(out/"history.json", history)
        print("Resuming after epoch", len(history))
    for epoch in range(len(history)+1, epochs+1):
        seed_all(seed+epoch)
        train.epoch_seed = seed+epoch
        loader.generator.manual_seed(seed+epoch)
        start = time.monotonic()
        loss = train_epoch(model, loader, optimizer, scheduler, epoch, False)
        scores, _ = evaluate(model, val, tuning, workers)
        tune = scores["R40_moderate"]
        if not math.isfinite(tune["mAP"]):
            raise FloatingPointError("Invalid tuning AP")
        history.append(dict(epoch=epoch, train_loss=loss, tune=tune, seconds=time.monotonic()-start))
        selected = best_epoch(history)
        # Older torch releases include a Python annealing function. Recreate
        # that from the checked OneCycle configuration on resume.
        schedule = {k:v for k,v in scheduler.state_dict().items() if not callable(v)}
        save(last, dict(identity=identity, history=history, model=model.state_dict(),
                        optimizer=optimizer.state_dict(), scheduler=schedule))
        if epoch==selected:
            save(best, dict(identity=identity, epoch=epoch, model=model.state_dict()))
        write(out/"history.json", history)
        print(f"{arm} epoch {epoch}/{epochs} | loss {loss:.4f} | inner L4 mAP {tune['mAP']:.2f} | "
              f"best {history[selected-1]['tune']['mAP']:.2f} epoch {selected} | "
              f"{history[-1]['seconds']:.1f}s")

    selected = best_epoch(history)
    state = torch.load(best, map_location="cpu", weights_only=True)
    if state["identity"] != identity or state["epoch"] != selected:
        raise ValueError("Missing or stale best checkpoint")
    model.load_state_dict(state["model"])
    del state
    signature = sha(best)
    print(arm, "selected epoch", selected, "| scoring official validation")
    official = infos("official")
    for level, beta in enumerate(EVAL):
        file = out/("L%d.json" % level)
        if file.exists() and read(file)["checkpoint"] == signature:
            continue
        test = FogDataset(cfg, scans, official, arm, beta=beta)
        scores, resources = evaluate(model, test, official, workers)
        write(file, dict(arm=arm, seed=seed, checkpoint=signature, epoch=selected,
                         beta=beta, frames=len(official), ids=sha(source/"ids.json"),
                         scoring=identity["scoring"], config=identity["config"],
                         AP_3d=scores, resources=resources))
        print(arm, "L%d" % level, scores["R40_moderate"])


if __name__ == "__main__":
    main()
