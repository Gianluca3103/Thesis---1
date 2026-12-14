"""Verify prepared detector files and their shared calibration and split contract."""

import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm

from common import MODES, SPLITS, read_cloud, read_json, voxel_indices


def verify(root, deep=False):
    data = read_json(root / "dataset.json")
    splits = data["splits"]
    if read_json(root / "source.json")["splits"] != splits:
        raise ValueError("Detector source identities differ")
    if len(set().union(*splits.values())) != sum(map(len, splits.values())):
        raise ValueError("Detector splits overlap")
    for split in SPLITS:
        ids = splits[split]
        if (root / "ImageSets" / f"{split}.txt").read_text().split() != ids:
            raise ValueError(f"{split} ImageSets file differs from source VoD")
        for frame in tqdm(ids, desc=f"Check {split}", leave=False):
            radar = root / "radar_5f" / f"{frame}.bin"
            for path in (radar, root / "lidar_calib" / f"{frame}.txt",
                         root / "radar_calib" / f"{frame}.txt"):
                if not path.is_file() or path.stat().st_size == 0:
                    raise ValueError(f"Missing shared sensor file: {path}")
            if radar.stat().st_size % 28:
                raise ValueError(f"Invalid radar feature width: {radar}")
            clouds = {}
            for mode in MODES:
                path = root / "lidar" / mode / f"{frame}.bin"
                if not path.is_file() or path.stat().st_size % 16:
                    raise ValueError(f"Missing or invalid LiDAR: {path}")
                if deep:
                    points = read_cloud(path, 4)
                    voxels = {tuple(key) for key in voxel_indices(points[:, :3])}
                    if len(voxels) != len(points) or np.any(points[:, 3] != 0):
                        raise ValueError(f"Voxel duplicates or nonzero intensity: {path}")
                    clouds[mode] = voxels
            if deep and not clouds["faulty"].issubset(clouds["reconstructed"]):
                raise ValueError(f"Reconstruction discarded surviving point voxels: {frame}")
        print(f"{split}: {len(ids)} matched detector frames verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--deep", action="store_true")
    args = parser.parse_args()
    verify(args.data, args.deep)
