"""Report both selected EMA checkpoints on the original test cohort."""
from collections import Counter, defaultdict
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from tqdm import tqdm
from HDD_Model.shards import ShardRows, write_json
from . import r2_compare as r2
from .five_cache import RUN, read, require
from .r2_fov import check_scenes, known_indices
from .five_cache import sector
from .radius_eval import describe, ratios, count
from .r2_metrics import write_csv


def score(row, reference, seed, predicted):
    fixed, valid, flags = describe(dict(row, reference_gate=reference), "test", seed)
    require(predicted.shape == valid.shape, "Wrong prediction shape")
    result = count(fixed, flags, predicted[valid])
    # Either reference is the 20-sweep gate, or this row has no active cells.
    result["ng_hit"] = result["common_hit"]
    return result


@torch.no_grad()
def run(work, data):
    torch.set_num_threads(1)
    out = work/RUN
    parent = read(work/"cache/manifest.json")
    scene = check_scenes(work/"cache", parent)["test"]
    cfg = parent["config"]
    gate = r2.OriginalGate(r2.raw.FZIAURADataset(data, split="test", cache_scenes=False), cfg)
    baseline = r2.Reconstructor(work, torch.device("cuda"))
    with patch.object(r2, "R2_RUN", "."):
        five = r2.Reconstructor(out, torch.device("cuda"))
    skipped = {}
    for shard in parent["splits"]["test"]:
        skipped.update(read(out/"cache/test"/(Path(shard["file"]).stem+".json"))["skipped"])
    rows = ShardRows(work/"cache", "test")
    short = iter(ShardRows(out/"cache", "test"))
    totals = defaultdict(Counter)
    for row in tqdm(rows, total=len(rows), desc="Paired R2 test", unit="view"):
        fid = row["frame_id"]
        old = row["fine_zyx"]
        sites = gate(scene[int(fid)//10000], fid, row["filtered_radar"].numpy())
        _, region = sector(row, "test", cfg["seed"])
        idx = known_indices(sites, old.numpy(), region)
        noise = baseline.noise(fid, len(sites))
        if fid in skipped:
            other = dict(row, fine_zyx=old[:0], filtered_radar=row["filtered_radar"][:0])
        else:
            other = next(short)
            require(other["frame_id"] == fid and torch.equal(other["faulty_xyz"], row["faulty_xyz"])
                    and torch.equal(other["full_clean_xyz"], row["full_clean_xyz"]), "Different cohort")
        for label, model, item in (("20", baseline, row), ("5", five, other)):
            selected = item["fine_zyx"].numpy()
            pred = torch.zeros(len(selected), dtype=torch.bool)
            if len(selected):
                if label == "5":
                    mapping = np.full(r2.raw.SHAPE, -1, np.int32)
                    mapping[tuple(sites.T)] = np.arange(len(sites))
                    idx = mapping[tuple(selected.T)]
                    require((idx >= 0).all(), "Unmatched site")
                allowed, positive = model.predict(fid, item["faulty_xyz"].numpy(),
                    item["filtered_radar"].numpy(), selected, noise[torch.as_tensor(idx, device=noise.device).long()])
                pred = torch.from_numpy(allowed & positive)
            counts = score(item, old, cfg["seed"], pred)
            for side in ("all", ("front","rear")[int(fid)%2]):
                totals[label, side].update(counts)
    require(next(short, None) is None, "Extra five-sweep test rows")
    results = []
    for (label, side), c in totals.items():
        stats = ratios(c)
        stats["reference20_iou"] = stats.pop("known_gate_iou")
        den = c["covered_ng"] + c["common_fp"]
        stats["in_gate_ng_iou"] = c["common_hit"]/den if den else None
        stats.update(stack=label, side=side, views=c["views"], empty_gate=c["empty_gate"])
        results.append(stats)
        print(label, side, {k:round(v*100,3) for k,v in stats.items() if isinstance(v,float)})
    write_json(out/"paired_test.json", dict(models=[baseline.info, five.info], results=results))
    write_csv(out/"paired_test.csv", [{k:v for k,v in r.items() if k != "counts"} for r in results])


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
