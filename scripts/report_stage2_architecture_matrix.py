"""Summarize measured outputs from the 20 controlled Stage-II configurations."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


IDS = tuple(f"{letter}{index}" for letter in "ABCDE" for index in range(1, 5))


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _history(path: Path, epoch: int) -> dict:
    for line in path.read_text(encoding="utf-8").splitlines():
        value = json.loads(line)
        if value["epoch"] == epoch:
            return value
    raise ValueError(f"Missing selected epoch {epoch} in {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.output_root
    lock, capacity = _read(root / "shared_assets.json"), _read(root / "capacity.json")
    rows, timesteps, consistency = [], [], []
    missing = []
    diffusion_hash = hashlib.sha256(json.dumps(
        lock["diffusion"], sort_keys=True).encode()).hexdigest()
    split_hash = hashlib.sha256(json.dumps({
        key: {name: split[name]["sha256"] for name in
              ("fixed_cache", "support_cache", "fault_cache", "fault_regions",
               "radar_cache")}
        for key, split in lock["splits"].items()}, sort_keys=True).encode()).hexdigest()
    for identifier in IDS:
        report_path = root / identifier / "selected_val_test.json"
        if not report_path.is_file():
            missing.append(identifier)
            continue
        config, report = _read(root / f"{identifier}.json"), _read(report_path)
        epoch = report["checkpoint_epoch"]
        history = _history(root / identifier / "history.jsonl", epoch)
        validation = history["val"]
        test = report["test"]
        fault = test["missing_cell_additions"]
        completed = test["full_scene"]["completed"]
        timing = test["timing"]
        architecture = config["denoiser"]
        rows.append({
            "id": identifier, "denoiser": architecture,
            "radar_encoder": config["radar_encoder"],
            "faulty_lidar_encoder": config["faulty_lidar_encoder"],
            "selected_epoch": epoch,
            "denoiser_parameters": capacity[architecture]["parameters"],
            "validation_noise_mse": validation["noise_mse"],
            "test_latent_mse": test["latent"]["mse"],
            "test_missing_exact_iou": fault["iou"],
            "test_missing_iou_0p2m": fault["iou_0p2m"],
            "test_missing_precision": fault["precision"],
            "test_missing_recall": fault["recall"],
            "test_missing_f1": fault["f1"],
            "test_missing_chamfer_squared_m2":
                fault["chamfer_squared_l2_m2_paired_frame_mean"],
            "test_full_exact_iou": completed["iou"],
            "test_full_iou_0p2m": completed["iou_0p2m"],
            "peak_cuda_gib_selected_epoch": history["peak_cuda_gib"],
            "training_seconds_selected_epoch": history["epoch_seconds"],
            "inference_seconds_per_frame": timing["conditioning_seconds_per_frame"] +
                                           timing["sampling_seconds_per_frame"],
            "primary_threshold": report["primary_threshold"],
            "secondary_calibrated_threshold":
                report["threshold_sweep"]["threshold"],
        })
        timesteps.append({"id": identifier, **{
            f"timestep_{start}_{start+199}": value
            for start, value in zip((1, 201, 401, 601, 801),
                                    validation["noise_by_timestep"])}})
        radar_key = ("radar_voxel_checkpoint" if config["radar_encoder"] == "voxel"
                     else "radar_pointnet2_checkpoint")
        lidar_key = ("faulty_lidar_voxel_checkpoint"
                     if config["faulty_lidar_encoder"] == "voxel"
                     else "faulty_lidar_pointnet2_checkpoint")
        consistency.append({
            "id": identifier,
            "fault_train_manifest_sha256": lock["splits"]["train"]["fault_cache"]["sha256"],
            "target_encoder_decoder_sha256":
                lock["checkpoints"]["clean_lidar_checkpoint"]["sha256"],
            "radar_encoder_sha256": lock["checkpoints"][radar_key]["sha256"],
            "faulty_lidar_encoder_sha256": lock["checkpoints"][lidar_key]["sha256"],
            "diffusion_sha256": diffusion_hash,
            "dataset_splits_sha256": split_hash,
        })
    _write_csv(root / "table_a_results.csv", rows)
    _write_csv(root / "table_c_timestep_mse.csv", timesteps)
    _write_csv(root / "table_d_consistency.csv", consistency)
    names = {"A": "Minkowski", "B": "SpConv", "C": "TRELLIS",
             "D": "Voxel Mamba", "E": "TFDM-derived"}
    by_id = {row["id"]: row for row in rows}
    lines = ["# Test missing-cell IoU@0.2 m", "",
             "| Denoiser | Voxel/Voxel | PointNet++/Voxel | Voxel/PointNet++ | PointNet++/PointNet++ |",
             "|---|---:|---:|---:|---:|"]
    for letter, name in names.items():
        cells = [(f"{by_id[letter + str(index)]['test_missing_iou_0p2m']:.2%}"
                  if letter + str(index) in by_id else "pending")
                 for index in range(1, 5)]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.extend(("", f"Completed: {len(rows)}/20. Pending: {', '.join(missing) or 'none'}.", ""))
    (root / "table_b_interactions.md").write_text("\n".join(lines), encoding="utf-8")
    (root / "benchmark_status.json").write_text(json.dumps({
        "completed": len(rows), "missing": missing}, indent=2) + "\n", encoding="utf-8")
    print(f"Measured {len(rows)}/20 configurations; reports: {root}")


if __name__ == "__main__":
    main()
