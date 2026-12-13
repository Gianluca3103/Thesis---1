"""Score Radar and LiDAR ground additions in the same Stage II fault sector."""

from __future__ import annotations

from collections import Counter
import json

import numpy as np
from tqdm import tqdm

from models.radar_lidar_stage2.eligible_occupancy_metrics import occupancy_counts
from models.radar_lidar_stage2.sparse_geometry import GRID
from scripts.evaluate_parallel_stage2_completion import _cells, _fault_targets, merge_additions


def frame_counts(row, region, ground_xyz, radar_xyz):
    faulty = np.asarray(row["faulty_xyz"])
    truth = _fault_targets(_cells(np.asarray(row["full_clean_xyz"])), _cells(faulty), region)
    ground, radar, union, _ = merge_additions(faulty, ground_xyz, radar_xyz, region, None, None)
    variants = {"ground": ground, "radar": radar, "combined": union}
    results = {}
    for branch, additions in variants.items():
        prediction = _cells(additions)
        near = occupancy_counts(prediction, truth, tolerance_m=0.2)
        far = occupancy_counts(prediction, truth, tolerance_m=1.0)
        results[branch] = Counter(
            predicted=len(prediction), target=len(truth), exact_tp=near["exact_tp"],
            tp_0p2m=near["tolerant_tp_0p2m"], tp_1m=far["tolerant_tp_0p2m"],
        )
    return results, len(ground) + len(radar) - len(union)


def summarize(counts):
    result = dict(counts)
    for name, tp in (("iou_exact", counts["exact_tp"]), ("iou_0p2m", counts["tp_0p2m"]),
                     ("iou_1m", counts["tp_1m"])):
        union = counts["predicted"] + counts["target"] - tp
        result[name] = tp / union if union else 0.0
    return result


def score(dataset, indices, frames, ground_root, predict_radar, output, batch_size,
          radar_selection, radar_checkpoint, fault_manifest_sha256):
    metadata = json.loads((ground_root / "manifest.json").read_text(encoding="utf-8"))
    if (metadata["split"] != "val" or set(metadata["frame_ids"]) != set(indices)
            or metadata["fault_manifest_sha256"] != fault_manifest_sha256):
        raise ValueError("Ground predictions do not match the radar validation split and faults")
    totals = {key: Counter() for key in ("ground", "radar", "combined")}
    overlap = 0
    with tqdm(total=len(frames), desc="Score region IoU", unit="frame") as bar:
        for start in range(0, len(frames), batch_size):
            batch = frames[start:start + batch_size]
            rows = [dataset[indices[frame]] for frame in batch]
            radar_predictions = predict_radar(rows)
            for frame, row, radar_xyz in zip(batch, rows, radar_predictions, strict=True):
                with np.load(ground_root / (frame + ".npz"), allow_pickle=False) as archive:
                    ground_xyz = archive["xyz"]
                counts, shared = frame_counts(row, dataset.fault_regions.get(frame), ground_xyz, radar_xyz)
                for name, values in counts.items():
                    totals[name].update(values)
                overlap += shared
                bar.update()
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
    }
    file = output / "fault_area_iou.json"
    file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("| Additions | Exact IoU | IoU @ 0.2 m | IoU @ 1 m |")
    print("|---|---:|---:|---:|")
    for name, row in report["metrics"].items():
        print(f"| {name} | {row['iou_exact']:.2%} | {row['iou_0p2m']:.2%} | {row['iou_1m']:.2%} |")
    print(f"Frames {len(frames):,} · shared predicted voxels {overlap:,}")
    print(f"Report {file}")
