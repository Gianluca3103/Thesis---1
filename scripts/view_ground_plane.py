"""Render the actual cache and optionally score a trained direct ground checkpoint."""
import argparse
import base64
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from models.radar_lidar_stage2.ground_plane_direct import (
    VERSION, DirectGround, centres, height, predict, reconstruct)
from scripts.train_ground_plane import PlaneFrames
from scripts.view_ground_residuals import pack_xyz


def frame_layers(row, model=None, device=None):
    cells, plane, pos = row["cells"], row["plane"], row["positive"]
    grid = centres(cells)
    xy = np.unique(grid[:, :2], axis=0)
    surface = np.column_stack((xy, height(xy, plane)))
    targets = grid[pos].copy()
    # Use the actual clean points for display, including exact voxel-boundary coordinates.
    targets[:, :2] = grid[pos, :2] + row["targets"][pos, :2]
    base = height(targets[:, :2], plane)
    dz = row["targets"][pos, 2]
    targets[:, 2] = base + dz
    lines = np.column_stack((base, dz, targets[:, :2], base, targets))
    result = dict(id=row["frame_id"], clean=pack_xyz(row["clean"]), faulty=pack_xyz(row["faulty"]),
                  ransac=pack_xyz(surface), candidates=pack_xyz(grid),
                  points=lines.round(7).tolist(), reference=len(row["reference"]))
    if model is not None:
        with torch.no_grad():
            logits, offsets = predict(model, [row], device)
        predicted = reconstruct(cells, plane, offsets.cpu().numpy())
        result.update(predictions=pack_xyz(predicted), scores=pack_xyz(logits.sigmoid().cpu().numpy()),
                      positive=base64.b64encode(pos.astype(np.uint8).tobytes()).decode("ascii"))
    return result


def render(cache, output, count, objective, device):
    dataset = PlaneFrames(cache, "val")
    model = selection = None
    title = "Plane and clean targets · Before training"
    if objective != "preview":
        path = output / f"best_{objective}_iou.ckpt"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["identity"]["version"] != VERSION or saved["identity"]["val"] != dataset.identity:
            raise ValueError(f"{path} does not match the validation cache")
        selection = saved["selection"]
        model = DirectGround().to(device)
        model.load_state_dict(saved["model"])
        model.eval()
        title = (f"Epoch {saved['epoch']} · Best {objective.replace('_', ' ')} "
                 f"validation IoU {selection['iou']:.2%}")
    examples = []
    for i in tqdm(np.linspace(0, len(dataset) - 1, min(len(dataset), count), dtype=int),
                  desc="Ground plane viewer", unit="frame"):
        row = dataset.sample(i, scans=True)
        if row["positive"].any():
            examples.append(frame_layers(row, model, device))
    if not examples:
        raise ValueError("No sampled validation frames have matched ground. Increase --examples.")
    payload = dict(planeMode=True, examples=examples, checkpoint=selection, title=title)
    template = Path(__file__).with_name("ground_residual_viewer.html").read_text(encoding="utf-8")
    script = Path(__file__).with_name("ground_point_cloud.js").read_text(encoding="utf-8")
    page = template.replace("__POINT_CLOUD_SCRIPT__", script)
    page = page.replace("__REPORT__", json.dumps(payload, allow_nan=False, separators=(",", ":")))
    output.mkdir(parents=True, exist_ok=True)
    file = output / f"plane_{objective}.html"
    file.write_text(page, encoding="utf-8")
    print(f"{len(examples)} frames. Open {file.resolve().as_uri()}")
    return file


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--examples", type=int, default=20)
    parser.add_argument("--objective", choices=["preview", "ground", "full_scene"], default="preview")
    args = parser.parse_args()
    render(args.cache, args.output, args.examples, args.objective, torch.device("cuda"))
