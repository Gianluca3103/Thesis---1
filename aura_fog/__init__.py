"""FZI-AURA AEVA fog dataset. Only load_input is intended for inference."""
from pathlib import Path

import numpy as np

from vod_fog.cache import _level


def load_input(cache, split, frame, level):
    """Decode only this condition. The private coordinate pool spans all levels."""
    prefix = _level(level) + "_"
    with np.load(Path(cache) / "inputs" / split / f"{frame}.npz", allow_pickle=False) as f:
        rows = np.cumsum(f[prefix + "delta"], dtype=np.int32)
        lidar = np.column_stack((f["xyz"][rows], f[prefix + "signal"]))
        return {"lidar": lidar, "sensor": f["sensor"][rows], "radar": f["radar"]}


def load_truth(cache, split, frame, level):
    """For supervision or evaluation only. Echo indexes this view and lost indexes L0."""
    prefix = _level(level) + "_"
    with np.load(Path(cache) / "ground_truth" / split / f"{frame}.npz", allow_pickle=False) as f:
        labels = {key[len(prefix):]: f[key] for key in f.files if key.startswith(prefix)}
        labels.update(clean=f["clean"], non_ground=f["non_ground"])
        return labels
