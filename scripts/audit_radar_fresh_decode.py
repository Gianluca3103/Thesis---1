"""Three-process radar test: export anchor latent, decode without input, score.

The radar latent is the pair (sampled input anchor XYZ, learned features). The
decode phase has no access to the sampled or full radar input, or target.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.audit_autoencoder_reference import counts, rates
from scripts.official_dpcc_radar_data import GRID_MIN, GRID_SIZE


def _indices(points: np.ndarray) -> np.ndarray:
    return np.floor((np.asarray(points)[:, :3] - GRID_MIN) / GRID_SIZE).astype(np.int32)


def export(args) -> None:
    from scripts.pointnetpp_stage2_radar_data import Stage2RadarFrames, Stage2RadarScale
    from scripts.radar_encoder_ablation import farthest_points, gather
    from scripts.train_pointnetpp_stage2_radar import FixedRadarInput, build_model

    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    identity = saved["identity"]
    frames = Stage2RadarFrames(args.cache_root, "val")
    if frames.sha256() != identity["val_manifest"]:
        raise ValueError("Radar validation cache differs from checkpoint")
    scale = Stage2RadarScale.from_json(identity["scale"])
    sample = FixedRadarInput(frames, scale, identity["input_points"],
                             training=False)[args.frame_index]
    if not sample["usable"]:
        raise ValueError("Selected validation frame has no filtered radar returns")
    model = build_model(identity).eval()
    model.load_state_dict(saved["model"])
    with torch.inference_mode():
        x = sample["input"][None].cuda()
        xyz = (x[..., :3] + 1) * ((model.maximum[:3] - model.minimum[:3]) / 2) + model.minimum[:3]
        selected = farthest_points(xyz.detach(), model.anchors)
        centers = gather(x[..., :3], selected)
        features = model.encoder(xyz, x[..., 3:], selected)
    args.latent.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.latent, centers=centers.cpu().numpy(),
                        features=features.cpu().numpy(),
                        frame_id=frames.ids[args.frame_index])
    args.target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.target, points=sample["raw"].numpy(),
                        frame_id=frames.ids[args.frame_index])
    print(f"Exported {centers.shape[1]} radar anchors for {frames.ids[args.frame_index]}")


def decode(args) -> None:
    from scripts.pointnetpp_stage2_radar_data import Stage2RadarScale
    from scripts.train_pointnetpp_stage2_radar import build_model

    with np.load(args.latent, allow_pickle=False) as latent:
        centers = torch.as_tensor(latent["centers"], dtype=torch.float32,
                                  device="cuda")
        features = torch.as_tensor(latent["features"], dtype=torch.float32,
                                   device="cuda")
        frame_id = str(latent["frame_id"])
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = build_model(saved["identity"]).eval()
    model.load_state_dict(saved["model"])
    scale = Stage2RadarScale.from_json(saved["identity"]["scale"])
    with torch.inference_mode():
        predicted = scale.decode(model.decoder(centers, features)[0].cpu()).numpy()
    args.prediction.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.prediction, points=predicted, frame_id=frame_id)
    print(f"Decoded {len(predicted)} radar returns without the input cloud")


def score(args) -> None:
    with np.load(args.target, allow_pickle=False) as target:
        truth, target_id = target["points"], str(target["frame_id"])
    with np.load(args.prediction, allow_pickle=False) as prediction:
        predicted, predicted_id = prediction["points"], str(prediction["frame_id"])
    if target_id != predicted_id:
        raise ValueError("Prediction/target frame ID mismatch")
    result = {"frame_id": target_id, **rates(counts(_indices(predicted),
                                                     _indices(truth)))}
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("export", "decode", "score"), required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--latent", type=Path)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--prediction", type=Path)
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()
    required = {"export": ("checkpoint", "cache_root", "latent", "target"),
                "decode": ("checkpoint", "latent", "prediction"),
                "score": ("target", "prediction")}[args.phase]
    missing = [field for field in required if getattr(args, field) is None]
    if missing:
        parser.error(f"Missing required arguments: {missing}")
    {"export": export, "decode": decode, "score": score}[args.phase](args)


if __name__ == "__main__":
    main()
