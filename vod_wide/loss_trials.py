"""VoD-only R2 ablations. The clean scan supplies labels, never conditioning."""
import shutil

import numpy as np
import torch

from aura_fog.localization import centers, keys
from aura_fog.r2_metrics import require
from models.radar_lidar_stage2.point_offsets import RadarPointOffsetHead
from vod_a import inputs
from vod_a.release import Scans
from .review import STEP
from .stage import rewrite

VARIANTS = {"wbce": (3.5, 0.), "bce": (1., 0.), "wbce_offset": (3.5, .2)}


def configure(name, opt, identity):
    weight, offset = VARIANTS[name]
    require(opt.occupied_weight == 3.5 and opt.point_offset_weight == 0.
            and opt.mse_weight == opt.bce_weight == 1., "Unexpected baseline loss")
    opt.occupied_weight, opt.point_offset_weight = weight, offset
    label = "BCE" if weight == 1. else "WBCE"
    identity["training"].update(loss_trial=name, occupied_weight=weight,
        point_offset_weight=offset, loss_on="mean_x0_all_steps_final_"+name)
    print(f"{name} | 1 MSE + 1 {label} (positive weight {weight:g})"
          + (f" + {offset:g} centroid Smooth L1 (beta 0.2)" if offset else ""))


def attach(net, device):
    net.point_offset_head = RadarPointOffsetHead(net.diffusion_channels).to(device)


def offset_labels(points, target, observed, gate):
    # Use the same keys as the prepared occupancy. Match in actual gate order.
    k, inverse = np.unique(keys(points), return_inverse=True)
    require(np.array_equal(k, target), "Clean scan differs from saved occupancy")
    take = np.isin(gate, k) & ~np.isin(gate, observed)
    hits = gate[take]
    idx = np.searchsorted(k, hits)
    count = np.bincount(inverse)
    means = np.column_stack([np.bincount(inverse, weights=x)[idx] for x in points.T])
    means /= count[idx, None]
    offsets = (means - centers(hits)) / (STEP / 2)
    require(np.isfinite(offsets).all() and (np.abs(offsets) <= 1.001).all(),
            "Invalid clean centroid")
    return hits, offsets.astype("f4")


class OffsetLabels:
    """Cache only missing positive centroids from the fit and inner validation scans."""
    def __init__(self, vod, folder):
        self.scans = Scans(vod, {})
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)

    def __call__(self, row, fid, target, observed):
        path = self.folder / (fid + ".npz")
        if not path.exists():
            inv = np.linalg.inv(inputs.geometry(self.scans, fid))
            points = inputs.region(self.scans.scan(fid, "clear"), inv)[:, :3]
            gate = inputs.gate_keys(row["fine_zyx"].numpy())
            hits, offsets = offset_labels(points, target, observed, gate)
            inputs.save_npz(path, hits=hits, offsets=offsets)
        with np.load(path, allow_pickle=False) as data:
            row["offset_hits"] = torch.from_numpy(data["hits"])
            row["offset_target"] = torch.from_numpy(data["offsets"])


def targets(rows, cells, device):
    from .stage import DIMS
    ids = torch.cat([r["offset_hits"] for r in rows]).to(device)
    counts = [len(r["offset_hits"]) for r in rows]
    batch = torch.from_numpy(np.repeat(np.arange(len(rows)), counts)).to(device)
    b, x, y, z = cells.T
    if not torch.equal(batch, b) or not torch.equal(ids, (x*DIMS[1]+y)*DIMS[2]+z):
        raise ValueError("Centroid labels and missing positive cells disagree")
    return torch.cat([r["offset_target"] for r in rows]).to(device)


def place(ids, delta):
    xyz = (centers(ids) + delta * (STEP / 2)).astype("f4")
    require(np.isfinite(xyz).all() and np.array_equal(keys(xyz), ids),
            "Offset crossed an occupancy boundary")
    return xyz


def stage(model, overlay):
    # Extend the pinned trainer only in a private scripts copy. Keep the existing
    # positive mask, Smooth L1 reduction, per-batch normalization and OOM fallback.
    shutil.copytree(model/"scripts", overlay/"scripts",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (overlay/"scripts/__init__.py").touch()
    rewrite(overlay, "scripts/train_stage2_minkowski_completion.py", [
        ("if (occupancy_only or not generated_bce or diagnostics or point_offset_weight\n",
         "if (occupancy_only or not generated_bce or diagnostics\n"
         "                or (point_offset_weight and not hasattr(model, 'point_offset_head'))\n"),
        ("            expected_offsets, _ = _clean_centroid_offsets(rows, cells, device)",
         "            if connected:\n"
         "                from vod_wide.loss_trials import targets\n"
         "                expected_offsets = targets(rows, cells, device)\n"
         "            else:\n"
         "                expected_offsets, _ = _clean_centroid_offsets(rows, cells, device)")])
