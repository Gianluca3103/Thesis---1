"""Cache continuous R2 posteriors once. Reproduce the unified radar5 export at any cutoff."""
import os
from pathlib import Path
import sys

import numpy as np

from vod_a.release import SEED, EVAL, Scans, sha, fixed, read, splits
from .loss_detection import TRIALS, validate

MIN_CUT = 50  # thousandths


def inner_frames(ids, assignment, ready):
    rows = assignment["val"]
    tune = [fid for fid, level in rows if fid not in set(ready["unsupported"])]
    fit = {fid for fid, _ in assignment["train"]}
    if (not tune or any(level != 4 for _, level in rows) or len(tune) != len(set(tune))
            or set(tune) & (fit | set(ids["val"])) or not set(tune) <= set(ids["train"])):
        raise ValueError("Invalid L4 inner tuning split")
    return tune


def pack(xyz, probs, allowed):
    p = probs[allowed & (probs >= np.float32(MIN_CUT / 1000))]
    if (xyz.shape != (len(p), 3) or not np.isfinite(xyz).all() or
            not np.isfinite(probs).all() or np.any((probs < 0) | (probs > 1))):
        raise ValueError("Invalid R2 points or probabilities")
    return np.column_stack((xyz, p)).astype("f4")


def threshold(points, cut):
    if not MIN_CUT <= cut <= 1000:
        raise ValueError("Invalid occupancy cutoff")
    return points[points[:, 3] >= np.float32(cut / 1000), :3].copy()


def generate(scans, fid, localizer, cutoff, model):
    import torch
    from vod_a import inputs
    from vod_a.repair import additions
    from aura_fog.radius_eval import safe_inference
    t = inputs.geometry(scans, fid)
    radar, sites = inputs.support(scans, fid, t, 5)
    obs, x = inputs.measurement(scans.scan(fid, EVAL[4]), np.linalg.inv(t), radar, 5)
    prob = inputs.predict(*localizer, [x])[0]
    if not np.isfinite(prob).all():
        raise ValueError("Invalid localizer output")
    row = inputs.select_sites(obs, sites, prob, cutoff)
    row.update(frame_id=str(2*int(fid)), filtered_radar=torch.from_numpy(radar))
    predictions, _ = safe_inference([row], *model)
    p, mask = predictions[0]
    return pack(additions(row, obs, p, mask, MIN_CUT / 1000), p, mask)


def export(suite, arm, part):
    import torch
    from tqdm import tqdm
    from aura_fog.localization import Fusion
    from vod_a import inputs
    from .run import grid_check
    from .narrow import settings
    from .narrow_eval import load_net

    if arm not in TRIALS or part not in ("inner", "official"):
        raise ValueError("Unexpected trial or split")
    grid_check()
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    vod = Path(os.environ["VOD"])
    ids = splits(vod)
    out = suite/arm
    src = Path(os.environ["ROOT"])/"experiment_A_l4dr_L4_only_v1/radar5"
    cache = src/"prepared"
    ready = read(cache/"ready.json")
    plan = read(out/"experiment.json")
    meta = validate(out, ids)
    if (plan["gate"] != sha(cache/"ready.json") or plan["source"] != str(src)
            or ready["plan"]["assignments"] != sha(src/"assignment.json")
            or read(src/"ids.json") != ids or read(src/"release.json") != read(out/"release.json")):
        raise ValueError("Mismatched radar5 training source")
    frames = inner_frames(ids, read(src/"assignment.json"), ready) if part == "inner" else ids["val"]
    folder = suite/"detection_ap"/arm/part
    fixed(folder/"manifest.json", dict(arm=arm, split=part, frames=frames, minimum=MIN_CUT,
          source=meta, code=sha(__file__), gate=plan["gate"]))
    scans = Scans(vod, read(out/"release.json"))
    localizer = Fusion.load(cache)
    localizer[1].booster.set_param({"nthread":1})
    model = load_net(out/"r2/best_fault_area.ckpt", settings(src), read(out/"r2/results.json"),
                     sha(out/"experiment.json"), cache, torch.device("cuda"),
                     radius=1.6, digest_key="full_ground_supervision")
    with tqdm(total=len(frames), desc=f"R2 {arm} {part}", unit="frame") as bar:
        for i in range(0, len(frames), 48):
            dest = folder/f"{i:05d}.npz"
            chunk = frames[i:i+48]
            if dest.exists():
                bar.update(len(chunk))
                continue
            data = {}
            for fid in chunk:
                data[fid] = generate(scans, fid, localizer, ready["cutoff"], model)
                bar.update()
            inputs.save_npz(dest, **data)


if __name__ == "__main__":
    export(Path(os.environ["SUITE"]), *sys.argv[1:])
