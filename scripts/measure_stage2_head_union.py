"""Score Radar and LiDAR ground additions in the same Stage II fault sector."""

from __future__ import annotations

from collections import Counter
import faulthandler
import json
import os

import numpy as np
from tqdm import tqdm

from models.radar_lidar_stage1.sparse import encode_keys
from models.radar_lidar_stage2.eligible_occupancy_metrics import occupancy_counts
from models.radar_lidar_stage2.sparse_geometry import GRID
from models.radar_lidar_stage2.stage2_io import sha256
from scripts.evaluate_parallel_stage2_completion import _cells, _fault_targets, merge_additions


def frame_counts(row, region, ground_xyz, radar_xyz):
    results, overlap, _ = _frame_counts(row, region, ground_xyz, radar_xyz)
    return results, overlap


def _frame_counts(row, region, ground_xyz, radar_xyz):
    faulty = np.asarray(row["faulty_xyz"])
    clean_cells, faulty_cells = _cells(np.asarray(row["full_clean_xyz"])), _cells(faulty)
    truth = _fault_targets(clean_cells, faulty_cells, region)
    ground, radar, union, _ = merge_additions(faulty, ground_xyz, radar_xyz, region, None, None)
    variants = {"ground": ground, "radar": radar, "combined": union}
    clean_keys = encode_keys(clean_cells, GRID.shape_zyx).numpy()
    faulty_keys = encode_keys(faulty_cells, GRID.shape_zyx).numpy()
    faulty_hits = np.intersect1d(clean_keys, faulty_keys, assume_unique=True).size
    scene = {"faulty": Counter(predicted=len(faulty_keys), target=len(clean_keys), exact_tp=int(faulty_hits))}
    results = {}
    for branch, additions in variants.items():
        prediction = _cells(additions)
        near = occupancy_counts(prediction, truth, tolerance_m=0.2)
        far = occupancy_counts(prediction, truth, tolerance_m=1.0)
        results[branch] = Counter(
            predicted=len(prediction), target=len(truth), exact_tp=near["exact_tp"],
            tp_0p2m=near["tolerant_tp_0p2m"], tp_1m=far["tolerant_tp_0p2m"],
        )
        prediction_keys = encode_keys(prediction, GRID.shape_zyx).numpy()
        completed_keys = np.union1d(faulty_keys, prediction_keys)
        hits = np.intersect1d(clean_keys, completed_keys, assume_unique=True).size
        scene[branch] = Counter(predicted=len(completed_keys), target=len(clean_keys), exact_tp=int(hits))
    return results, len(ground) + len(radar) - len(union), scene


def summarize(counts):
    result = dict(counts)
    for name, tp in (("iou_exact", counts["exact_tp"]), ("iou_0p2m", counts["tp_0p2m"]),
                     ("iou_1m", counts["tp_1m"])):
        union = counts["predicted"] + counts["target"] - tp
        result[name] = tp / union if union else 0.0
    return result


def summarize_full_scene(totals):
    result = {}
    for branch, counts in totals.items():
        union = counts["predicted"] + counts["target"] - counts["exact_tp"]
        result[branch] = {**counts, "iou_exact": counts["exact_tp"] / union if union else 0.0}
    baseline = result["faulty"]["iou_exact"]
    for metrics in result.values():
        metrics["gain_over_faulty_pp"] = 100 * (metrics["iou_exact"] - baseline)
    return result


def write_json(path, value):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def score(dataset, indices, frames, ground_root, predict_radar, output, batch_size,
          radar_selection, radar_checkpoint, fault_manifest_sha256):
    manifest = ground_root / "manifest.json"
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    if (metadata["split"] != "val" or set(metadata["frame_ids"]) != set(indices)
            or metadata["fault_manifest_sha256"] != fault_manifest_sha256):
        raise ValueError("Ground predictions do not match the radar validation split and faults")
    progress = output / "frame_scores"
    progress.mkdir(exist_ok=True)
    identity = {
        "version": 2,
        "radar_checkpoint_sha256": sha256(radar_checkpoint),
        "ground_manifest_sha256": sha256(manifest),
        "fault_manifest_sha256": fault_manifest_sha256,
        "frames": frames,
        "batch_size": batch_size,
    }
    identity_path = progress / "run.json"
    if identity_path.is_file():
        if json.loads(identity_path.read_text(encoding="utf-8")) != identity:
            raise ValueError(f"{progress} belongs to another evaluation. Choose another output directory.")
    else:
        write_json(identity_path, identity)

    totals = {key: Counter() for key in ("ground", "radar", "combined")}
    scene_totals = {key: Counter() for key in ("faulty", *totals)}
    overlap = 0

    def accumulate(result):
        nonlocal overlap
        for name, values in result["counts"].items():
            totals[name].update(values)
        for name, values in result["scene_counts"].items():
            scene_totals[name].update(values)
        overlap += result["shared"]

    completed = set()
    for frame in frames:
        path = progress / f"{frame}.json"
        if path.is_file():
            accumulate(json.loads(path.read_text(encoding="utf-8")))
            completed.add(frame)
    if completed:
        print(f"Resuming score for {len(completed):,}/{len(frames):,} completed frames", flush=True)

    # Print a stack if a batch stalls so GPU inference and CPU matching can
    # be distinguished without discarding results. Reset the timer per frame.
    try:
        with tqdm(total=len(frames), initial=len(completed), desc="Score region IoU", unit="frame") as bar:
            for start in range(0, len(frames), batch_size):
                batch = frames[start:start + batch_size]
                if all(frame in completed for frame in batch):
                    continue
                bar.set_postfix_str(f"radar inference {batch[0]}")
                faulthandler.dump_traceback_later(120, repeat=True)
                rows = [dataset[indices[frame]] for frame in batch]
                radar_predictions = predict_radar(rows)
                for frame, row, radar_xyz in zip(batch, rows, radar_predictions, strict=True):
                    if frame in completed:
                        continue
                    bar.set_postfix_str(f"occupancy matching {frame}")
                    faulthandler.dump_traceback_later(120, repeat=True)
                    with np.load(ground_root / (frame + ".npz"), allow_pickle=False) as archive:
                        ground_xyz = archive["xyz"]
                    counts, shared, scene_counts = _frame_counts(
                        row, dataset.fault_regions.get(frame), ground_xyz, radar_xyz
                    )
                    result = {"counts": counts, "shared": shared, "scene_counts": scene_counts}
                    write_json(progress / f"{frame}.json", result)
                    accumulate(result)
                    bar.update()
    finally:
        faulthandler.cancel_dump_traceback_later()
    report = {
        "scope": "missing clean occupancy inside the injected sector and Stage II ROI; "
                 "only voxels wholly inside the sector",
        "aggregation": "pool per-frame intersections and unions",
        "tolerant_matching": "one-to-one voxel centre matching",
        "voxel_xyz_m": GRID.voxel_xyz,
        "frames": len(frames),
        "ground_checkpoint": metadata["checkpoint"],
        "ground_epoch": metadata["epoch"],
        "ground_threshold": metadata["threshold"],
        "radar_checkpoint": str(radar_checkpoint),
        "radar_selection": radar_selection,
        "shared_prediction_voxels": overlap,
        "metrics": {key: summarize(values) for key, values in totals.items()},
        "full_scene_exact": summarize_full_scene(scene_totals),
    }
    file = output / "fault_area_iou.json"
    write_json(file, report)
    print("| Additions | Exact IoU | IoU @ 0.2 m | IoU @ 1 m |")
    print("|---|---:|---:|---:|")
    for name, row in report["metrics"].items():
        print(f"| {name} | {row['iou_exact']:.2%} | {row['iou_0p2m']:.2%} | {row['iou_1m']:.2%} |")
    print("\n| Full scene | Exact IoU | Gain over faulty LiDAR |")
    print("|---|---:|---:|")
    for name, row in report["full_scene_exact"].items():
        print(f"| {name} | {row['iou_exact']:.2%} | {row['gain_over_faulty_pp']:+.2f} pp |")
    print(f"Frames {len(frames):,} · shared predicted voxels {overlap:,}")
    print(f"Report {file}")
