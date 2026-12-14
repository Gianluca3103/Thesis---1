"""Render comparable BEV panels with LiDAR, radar, and detection outcomes."""

import argparse
import math
from pathlib import Path
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import CLASSES, MODES, read_cloud, read_json
from detector import make_dataset
from metrics import THRESHOLDS
from pcdet.datasets.vod_evaluation.kitti_official_evaluate import d3_box_overlap
from pcdet.utils.box_utils import boxes3d_kitti_camera_to_lidar


def boxes_camera(rows):
    return np.column_stack((rows["location"], rows["dimensions"], rows["rotation_y"]))


def matches(gt, pred):
    truth = boxes_camera(gt)
    boxes = boxes_camera(pred)
    matched, hits = set(), set()
    if len(truth) and len(boxes):
        iou = d3_box_overlap(boxes, truth)
        for j in np.argsort(-pred["score"], kind="stable"):
            label = str(pred["name"][j])
            if label not in CLASSES:
                continue
            valid = [i for i in range(len(truth)) if gt["name"][i] == label and i not in matched]
            if not valid:
                continue
            best = max(valid, key=lambda i: iou[j, i])
            if iou[j, best] > THRESHOLDS[CLASSES.index(label)]:
                matched.add(best)
                hits.add(j)
    return matched, hits


def plot_box(ax, box, color, dashed=False):
    x, y, _, length, width, _, yaw = box
    u = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]]) * [length / 2, width / 2]
    rotation = np.array([[math.cos(yaw), math.sin(yaw)], [-math.sin(yaw), math.cos(yaw)]])
    corners = u @ rotation + [x, y]
    ax.plot(corners[:, 0], corners[:, 1], color=color, linewidth=1.5, linestyle="--" if dashed else "-")


def render(args):
    root = args.output / "matrix" / args.split
    detections = {}
    for condition in MODES:
        trained = condition if args.trained == "matched" else args.trained
        path = root / trained / condition / "predictions.pkl"
        with path.open("rb") as stream:
            detections[condition] = {str(item["frame_id"]): item for item in pickle.load(stream)}
    manifest = read_json(args.data / "dataset.json")
    faults = read_json(args.data / "faults" / f"{args.split}.json")
    candidates = manifest["splits"][args.split]
    if args.frames:
        ids = args.frames
    else:
        ids = [next(frame for frame in candidates if faults[frame]["kind"] == kind)
               for kind in sorted({faults[frame]["kind"] for frame in candidates})]
    _, dataset = make_dataset(args.data / "configs" / f"clean_{args.split}.yaml")
    infos = {item["point_cloud"]["lidar_idx"]: item for item in dataset.vod_infos}
    output = args.output / "figures" / args.split / args.trained
    output.mkdir(parents=True, exist_ok=True)
    for frame in ids:
        info = infos[frame]
        l_calib, r_calib = dataset.get_calib(frame, True)
        radar = read_cloud(args.data / "radar_5f" / f"{frame}.bin", 7)
        radar_xyz = l_calib.rect_to_lidar(r_calib.lidar_to_rect(radar[:, :3]))
        region = faults[frame]["region"]
        fig, panels = plt.subplots(1, 3, figsize=(18, 6), sharex=True, sharey=True,
                                   constrained_layout=True)
        for ax, condition in zip(panels, MODES):
            lidar = read_cloud(args.data / "lidar" / condition / f"{frame}.bin", 4)
            pred = detections[condition][frame]
            keep = pred["score"] >= args.confidence
            pred = {key: value[keep] if isinstance(value, np.ndarray) and len(value) == len(keep)
                    else value for key, value in pred.items()}
            ax.scatter(lidar[:, 0], lidar[:, 1], s=0.25, c="#64748b", label="LiDAR", rasterized=True)
            ax.scatter(radar_xyz[:, 0], radar_xyz[:, 1], s=4, c="#0891b2", label="Radar", rasterized=True)
            hits = set()
            if "annos" in info:
                gt = info["annos"]
                truth = boxes3d_kitti_camera_to_lidar(boxes_camera(gt), l_calib)
                matched, hits = matches(gt, pred)
                for i, box in enumerate(truth):
                    if gt["name"][i] in CLASSES:
                        plot_box(ax, box, "#155e75" if i in matched else "#ca8a04", dashed=True)
            for i, box in enumerate(pred["boxes_lidar"]):
                color = "#16a34a" if i in hits else ("#dc2626" if "annos" in info else "#7c3aed")
                plot_box(ax, box, color)
            if region["kind"] == "azimuth_sector":
                for angle in (region["start_rad"], region["end_rad"]):
                    ax.plot([0, 80 * math.cos(angle)], [0, 80 * math.sin(angle)], "--",
                            color="#a855f7", linewidth=1)
            ax.set(title=condition.capitalize(), xlim=(0, 51.2), ylim=(-25.6, 25.6),
                   aspect="equal", xlabel="Forward (m)")
        panels[0].set_ylabel("Left (m)")
        legend = ("Green TP · red FP · dashed yellow missed · dashed teal matched reference"
                  if "annos" in info else "Purple predicted boxes · public test labels unavailable")
        fig.suptitle(f"{args.split} {frame} · {faults[frame]['kind']} · score ≥ {args.confidence:g}\n"
                     f"Gray LiDAR · cyan radar · purple dashed fault boundaries\n{legend}")
        file = output / f"{frame}.png"
        fig.savefig(file, dpi=150)
        plt.close(fig)
        print(file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--trained", choices=(*MODES, "matched"), default="matched")
    parser.add_argument("--frames", nargs="+")
    parser.add_argument("--confidence", type=float, default=0.3)
    args = parser.parse_args()
    if not 0 <= args.confidence <= 1:
        parser.error("--confidence must be between zero and one")
    render(args)
