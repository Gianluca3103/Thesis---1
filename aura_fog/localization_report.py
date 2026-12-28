"""Write a standalone local comparison of held-out predictions and exact fog labels."""
import json
from pathlib import Path

import numpy as np

from .localization_data import read_chunks
from vod_fog.cache import _atomic


def write_report(folder, healthy, model, paths, rows, mode, cutoffs, scale):
    examples = []
    # Keep the report small. Metrics always use every view.
    for views, x, labels in read_chunks(paths):
        for (_, frame, scene), observations, counts in zip(views, x, labels):
            side = int(frame) % 2
            features = np.vstack([healthy.features(side, ob) for ob in observations])
            scores = model.scores(features)
            samples = {k: np.floor(v.astype(float) * scale).astype(int).reshape(5, -1).tolist()
                       for k, v in scores.items()}
            examples.append(dict(frame=frame, side=("front", "rear")[side], scene=scene,
                                 scores=samples, missing=counts[:, :, 1].tolist()))
            if len(examples) >= 16:
                break
        if len(examples) >= 16:
            break
    data = json.dumps(dict(rows=[r for r in rows if r["split"] == "test"],
                           mode=mode, metres=healthy.grid.metres, cuts=cutoffs,
                           examples=examples), separators=(",", ":"), allow_nan=False)
    template = Path(__file__).with_name("localization_template.html").read_text(encoding="utf-8")
    _atomic(folder / "comparison.html", template.replace("/*DATA*/", data.replace("<", "\\u003c")).encode())
