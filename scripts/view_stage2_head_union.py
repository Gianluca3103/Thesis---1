"""Sample the voxel union from a completed LiDAR ground and radar evaluation."""

from __future__ import annotations

import json

import numpy as np

from models.radar_lidar_stage2.ground_range_geometry import in_roi
from models.radar_lidar_stage2.stage2_io import sha256
from scripts.evaluate_parallel_stage2_completion import _voxel_ids, merge_additions
from scripts.measure_stage2_head_union import frame_counts, summarize
from scripts.visualize_parallel_stage2_completion import _encoded


def format_ious(metrics):
    return (f"exact IoU {metrics['iou_exact']:.2%} · at 0.2 m {metrics['iou_0p2m']:.2%}"
            f" · at 1 m {metrics['iou_1m']:.2%}")


def make_preview_samples(dataset, indices, frames, root, output, predict_radar,
                         radar_checkpoint, fault_manifest_sha256, *, ground_layers=None):
    progress = root / "frame_scores"
    ground_root = root / "ground"
    report = json.loads((root / "fault_area_iou.json").read_text(encoding="utf-8"))
    scored = json.loads((progress / "run.json").read_text(encoding="utf-8"))
    expected = {
        "radar_checkpoint_sha256": sha256(radar_checkpoint),
        "ground_manifest_sha256": sha256(ground_root / "manifest.json"),
        "fault_manifest_sha256": fault_manifest_sha256,
    }
    if any(scored[key] != value for key, value in expected.items()):
        raise ValueError(f"{root} was scored with different radar weights, ground predictions or faults")
    frame_order = scored["frames"]
    if report["frames"] != len(frame_order) or not set(frames).issubset(frame_order):
        raise ValueError("The completed evaluation must include every requested preview frame")

    # Use the same batches used by scoring, including any neighbor frame
    # that does not appear in the preview.
    batch_size = scored["batch_size"]
    frame_position = {frame: index for index, frame in enumerate(frame_order)}
    selected = set(frames)
    samples = {}
    starts = sorted({frame_position[frame] // batch_size * batch_size for frame in frames})
    for start in starts:
        batch = frame_order[start:start + batch_size]
        rows = [dataset[indices[frame]] for frame in batch]
        predictions = predict_radar(rows)
        for frame, row, radar_xyz in zip(batch, rows, predictions, strict=True):
            if frame not in selected:
                continue
            with np.load(ground_root / f"{frame}.npz", allow_pickle=False) as archive:
                ground_xyz = archive["xyz"]
            region = dataset.fault_regions.get(frame)
            clean, faulty = np.asarray(row["full_clean_xyz"]), np.asarray(row["faulty_xyz"])
            ground, radar, union, _ = merge_additions(
                faulty, ground_xyz, radar_xyz, region, None, None
            )
            radar_unique = ~np.isin(_voxel_ids(radar), _voxel_ids(ground))
            radar_for_view = np.concatenate((radar[radar_unique], radar[~radar_unique]))
            counts, overlap = frame_counts(row, region, ground_xyz, radar_xyz)
            original = json.loads((progress / f"{frame}.json").read_text(encoding="utf-8"))
            summary = f"Combined frame {format_ious(summarize(counts['combined']))} · {overlap:,} shared voxels"
            if original["counts"] != counts or original["shared"] != overlap:
                summary += " · regenerated counts differ from the saved frame score"
            filename = f"{frame}.npz"
            clean, faulty = clean[in_roi(clean)], faulty[in_roi(faulty)]
            extra = ground_layers(row, radar, union) if ground_layers else {}
            np.savez_compressed(
                output / filename, clean_xyz=clean, faulty_xyz=faulty, ground_added_xyz=ground,
                radar_added_xyz=radar, combined_added_xyz=union, **extra,
            )
            samples[frame] = {
                "frame": frame,
                "fault": row["fault_kind"].rsplit("_", 1)[-1] + "% partial loss",
                "npz": filename,
                "summary": summary,
                "points": {
                    "clean": _encoded(clean), "faulty": _encoded(faulty),
                    "ground": _encoded(ground), "radar": _encoded(radar_for_view),
                    "radar_unique": int(radar_unique.sum()),
                    **{key: _encoded(xyz) for key, xyz in extra.items()},
                },
            }
            print(f"{frame} · {summary}", flush=True)
    summary = (f"Saved validation result across {report['frames']:,} frames · "
               f"combined {format_ious(report['metrics']['combined'])}")
    return [samples[frame] for frame in frames], summary
