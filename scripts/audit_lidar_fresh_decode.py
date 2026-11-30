"""Three-process LiDAR AE test: export latent, decode without input, then score.

The decode phase accepts only the frozen decoder checkpoint and a file with
latent coordinates/features. It does not open the encoder, raw LiDAR, target,
cache, or a previous Minkowski coordinate manager.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from scripts.audit_autoencoder_reference import counts, rates


def export(args) -> None:
    from models.lidar_encoder_ablation import LidarLatentEncoder
    from models.lidar_minkowski_ae_data import CleanVoxelFrames

    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = LidarLatentEncoder(saved["variant"], saved["width"]).cuda().eval()
    model.load_state_dict(saved["model_state"])
    data = CleanVoxelFrames(args.vod_root, "val", cache_root=args.cache_root)
    row = data[args.frame_index]
    xyz = torch.as_tensor(row["cells"], dtype=torch.int32, device="cuda")
    fine = torch.cat((torch.zeros((len(xyz), 1), dtype=torch.int32,
                                  device="cuda"), xyz), 1)
    with torch.inference_mode():
        parents, features = model(fine)
    args.latent.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.latent, parents=parents.cpu().numpy(),
                        features=features.cpu().numpy(), frame_id=row["frame_id"])
    # A separate target file is used only by the independent scoring process.
    args.target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.target, cells=row["cells"], frame_id=row["frame_id"])
    print(f"Exported {len(parents)} latent sites for {row['frame_id']}")


def decode(args) -> None:
    from models.radar_lidar_stage2.minkowski_completion import decode_codes
    from scripts.train_lidar_encoder_ablation import _load_teacher

    with np.load(args.latent, allow_pickle=False) as latent:
        parents = torch.as_tensor(latent["parents"], dtype=torch.int32,
                                  device="cuda")
        features = torch.as_tensor(latent["features"], dtype=torch.float32,
                                   device="cuda")
        frame_id = str(latent["frame_id"])
    teacher = _load_teacher(args.decoder_checkpoint, torch.device("cuda"))
    with torch.inference_mode():
        output = decode_codes(teacher, parents, features)
    args.prediction.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.prediction,
                        coordinates=output.coordinates.cpu().numpy(),
                        logits=output.logits.cpu().numpy(), frame_id=frame_id)
    print(f"Decoded {len(output.coordinates)} candidates without LiDAR input")


def score(args) -> None:
    with np.load(args.target, allow_pickle=False) as target:
        cells = target["cells"]
        target_id = str(target["frame_id"])
    with np.load(args.prediction, allow_pickle=False) as prediction:
        coordinates = prediction["coordinates"]
        logits = prediction["logits"]
        prediction_id = str(prediction["frame_id"])
    if target_id != prediction_id:
        raise ValueError("Latent output and target frame IDs differ")
    selected = coordinates[logits >= math.log(args.threshold / (1 - args.threshold)), 1:]
    result = {"frame_id": target_id, "threshold": args.threshold,
              **rates(counts(selected, cells))}
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("export", "decode", "score"), required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--decoder-checkpoint", type=Path)
    parser.add_argument("--vod-root", type=Path)
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--latent", type=Path)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--prediction", type=Path)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    required = {"export": ("checkpoint", "vod_root", "cache_root", "latent", "target"),
                "decode": ("decoder_checkpoint", "latent", "prediction"),
                "score": ("target", "prediction")}[args.phase]
    missing = [field for field in required if getattr(args, field) is None]
    if missing or not 0 < args.threshold < 1:
        parser.error(f"Missing {missing} or invalid threshold")
    {"export": export, "decode": decode, "score": score}[args.phase](args)


if __name__ == "__main__":
    main()
