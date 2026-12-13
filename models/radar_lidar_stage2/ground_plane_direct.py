"""Direct sparse occupancy and geometry prediction in a three-voxel ground band."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .benchmark_backbones import SpConvGridUNet
from .ground_range_geometry import (GRID, ORIGIN, SIZE, fault_sector, in_roi,
                                    plane_support, voxel_keys)

SHAPE = GRID.shape_zyx[::-1]
XY = np.indices(SHAPE[:2]).reshape(2, -1).T
XY_CENTRES = ORIGIN[:2] + (XY + .5) * SIZE[:2]
VERSION = "ground_plane_direct_3level_v1"


def keys(cells):
    return np.ravel_multi_index(cells.T, SHAPE)


def centres(cells):
    return ORIGIN + (cells + .5) * SIZE


def height(xy, plane):
    return xy @ plane[:2] + plane[2]


def plane_band(plane, region, observed):
    """Use only the faulty plane, the injection footprint and surviving cells."""
    if plane is None:
        return np.empty((0, 3), dtype=np.int64)
    xy = XY_CENTRES[fault_sector(XY_CENTRES, region)]
    level = np.floor((height(xy, plane) - ORIGIN[2]) / SIZE[2]).astype(np.int64)
    layers = level[:, None] + np.array([-1, 0, 1])
    xyz = np.column_stack((np.repeat(xy, 3, axis=0),
                           ORIGIN[2] + (layers.ravel() + .5) * SIZE[2]))
    xyz = xyz[in_roi(xyz)]
    cells = voxel_keys(xyz[fault_sector(xyz, region, voxel_margin=True)])
    return cells[~np.isin(keys(cells), observed)]


def plane_inputs(faulty, region, seed):
    plane, _ = plane_support(faulty, seed=seed)
    points = faulty[in_roi(faulty)]
    observed, inverse, counts = np.unique(keys(voxel_keys(points)), return_inverse=True,
                                           return_counts=True)
    band = plane_band(plane, region, observed)
    context = np.column_stack(np.unravel_index(observed, SHAPE))
    sites = np.concatenate((band, context))
    xyz = centres(sites)
    mean = np.column_stack([np.bincount(inverse.reshape(-1), weights=axis) for axis in points.T])
    local = np.zeros_like(xyz)
    local[len(band):] = (mean / counts[:, None] - xyz[len(band):]) / SIZE
    coeff = plane if plane is not None else np.zeros(3)
    distance = np.linalg.norm(xyz[:, :2], axis=1)
    features = np.column_stack((
        (xyz - ORIGIN) / (SIZE * SHAPE) * 2 - 1,
        (xyz[:, 2] - height(xyz[:, :2], coeff)) / SIZE[2],
        np.broadcast_to(coeff[:2], (len(sites), 2)),
        np.arctan2(xyz[:, 2], distance), distance / 32,
        np.arange(len(sites)) < len(band), local,
        np.r_[np.zeros(len(band)), np.log1p(counts)]))
    return dict(plane=plane, cells=band, sites=sites, features=features.astype(np.float32),
                observed=observed)


def supervise(inputs, clean, region, seed):
    """Match all missing clean ground voxels, including misses outside the band."""
    obs, cells = inputs["observed"], inputs["cells"]
    ids = keys(cells)
    clean_plane, _ = plane_support(clean, seed=seed)
    clean = clean[in_roi(clean)]
    clean_keys = keys(voxel_keys(clean))
    unique = np.unique(clean_keys)
    overlap = int(np.isin(obs, unique).sum())
    reference = clean[:0]
    if clean_plane is not None:
        ground = np.abs(clean[:, 2] - height(clean[:, :2], clean_plane)) <= .15
        valid = ground & fault_sector(clean, region, voxel_margin=True)
        reference = clean[valid & ~np.isin(clean_keys, obs)]
    ref_ids, first = np.unique(keys(voxel_keys(reference)), return_index=True)
    reference = reference[first]
    use, match = np.intersect1d(ids, ref_ids, assume_unique=True, return_indices=True)[1:]
    positive = np.zeros(len(ids), dtype=bool)
    positive[use] = True
    targets = np.zeros((len(ids), 3), dtype=np.float32)
    if len(use):
        xyz = reference[match]
        targets[use, :2] = xyz[:, :2] - centres(cells[use])[:, :2]
        targets[use, 2] = xyz[:, 2] - height(xyz[:, :2], inputs["plane"])
    return dict(positive=positive, targets=targets, reference=reference,
                labelled=clean_plane is not None, full_hits=np.isin(ids, unique),
                baseline=(overlap, len(unique) + len(obs) - overlap))


class DirectGround(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = SpConvGridUNet(nn.Sequential(nn.Linear(13, 64), nn.SiLU()),
                                  output_channels=4, latent_stride=1, levels=3)

    def forward(self, sites, features, batch_size, queries):
        raw = self.net.forward_sites(sites, self.net.fusion(features), batch_size)[queries]
        # XY offsets are measured from the voxel centre. Height is relative to the plane.
        geometry = torch.cat((.1 * raw[:, 1:3].tanh(), raw[:, 3:4]), dim=1)
        return raw[:, 0], geometry


def predict(model, rows, device):
    # The model only receives sites and features from plane_inputs.
    sites, query = [], []
    for i, row in enumerate(rows):
        sites.append(np.column_stack((np.full(len(row["sites"]), i), row["sites"])))
        query.append(np.arange(len(row["sites"])) < len(row["cells"]))
    return model(torch.as_tensor(np.concatenate(sites), device=device),
                 torch.as_tensor(np.concatenate([r["features"] for r in rows]), device=device),
                 len(rows), torch.as_tensor(np.concatenate(query), device=device))


def objective(logits, geometry, positive, target):
    bce = F.binary_cross_entropy_with_logits(logits, positive.float())
    per_point = F.smooth_l1_loss(geometry, target, beta=.05, reduction="none").mean(1)
    offset = (per_point * positive).sum() / positive.sum().clamp_min(1)
    return 1.5 * bce + .5 * offset, bce, offset


def reconstruct(cells, plane, geometry):
    """Keep predictions in their scored cell, even when the height head overshoots."""
    xyz = centres(cells)
    if not len(xyz):
        return xyz
    xyz[:, :2] += geometry[:, :2]
    xyz[:, 2] = height(xyz[:, :2], plane) + geometry[:, 2]
    lower = ORIGIN + cells * SIZE
    return np.clip(xyz, lower + 1e-5, lower + SIZE - 1e-5)
