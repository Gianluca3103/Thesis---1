"""Write the one shared configuration used by all 20 Stage-II trials."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-out", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=3103)
    parser.add_argument("--early-stop-patience", type=int, default=0)
    args = parser.parse_args()
    cache, output = args.cache_out.resolve(), args.output_root.resolve()
    shared = {
        "clean_lidar_checkpoint": str(output / "target_ae" / "last.ckpt"),
        "radar_voxel_checkpoint": str(output / "radar_voxel" / "best.ckpt"),
        "radar_pointnet2_checkpoint": str(output / "radar_pointnet2" / "best_iou.ckpt"),
        "faulty_lidar_voxel_checkpoint": str(output / "faulty_lidar_voxel" / "best.ckpt"),
        "faulty_lidar_pointnet2_checkpoint": str(output / "faulty_lidar_pointnet2" / "best.ckpt"),
        "fixed_cache": str(cache / "fixed_frames"),
        "support_cache": str(cache / "radar_support12vox_1p6m"),
        "fault_cache": str(cache / "partial_loss_faults"),
        "fault_regions": str(cache / "fault_regions"),
        "radar_cache": str(cache / "radar_filtered_cache"),
        "diffusion": {"timesteps": 1000, "schedule": "cosine_alpha_bars",
                      "prediction": "epsilon", "sampling": "gaussian_ddim",
                      "validation_steps": 64, "bce_weight": 0},
        "latent_scale": 4.0, "seed": args.seed, "epochs": 100,
        "batch_size": 4, "learning_rate": 0.0002,
        "early_stop_patience": args.early_stop_patience,
    }
    output.mkdir(parents=True, exist_ok=True)
    path = output / "shared.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != shared:
            raise ValueError(f"Existing benchmark configuration differs: {path}")
        return
    path.write_text(json.dumps(shared, indent=2) + "\n", encoding="utf-8")
    print(f"Shared configuration: {path}")


if __name__ == "__main__":
    main()
