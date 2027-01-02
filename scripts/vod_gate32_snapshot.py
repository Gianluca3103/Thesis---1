"""Evaluate one interrupted radar5 R2 run. The two training directories are read-only."""
import csv
import gc
import math
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

from vod_a.release import CLASSES, fixed, read, sha, splits, write


BEST = "r2/best_fault_area.ckpt"
DETECTORS = ("L4DR", "SVEFusion")
ARMS = ("saved_1.6", "calibrated_3.2")


def snapshot(original, out, digest):
    source, dest = original/BEST, out/BEST
    if out.resolve() == original.resolve():
        raise ValueError("Choose a separate snapshot directory")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        temp = dest.with_suffix(".part")
        shutil.copyfile(source, temp)
        if sha(temp) != digest:
            raise ValueError("Best checkpoint changed during copy. Relaunch the evaluator.")
        temp.replace(dest)
    if sha(dest) != digest:
        raise ValueError("Snapshot checkpoint hash mismatch")
    return dest


def verify_best(best, gate, ready, cache):
    spec = best["identity"]["training"]
    if not (best["weights"] == "ema" and best["epoch"] >= 1 and
            0 <= best["score"] <= 1 and spec["radius_m"] == 3.2 and
            spec["min_voxels"] == 6 and spec["restriction"] == gate and
            spec["gate_plan"] == sha(cache/"ready.json") and
            spec["assignments"] == ready["plan"]["assignments"] and
            ready["plan"]["radar_frames"] == 5):
        raise ValueError("Expected the five-sweep 3.2 m EMA and its original L4 inputs")


def calibration_gates(ex, vod, source, original, out, ready, rows, digest):
    import numpy as np
    from tqdm import tqdm
    old = original/"gates"
    skip = set(ready["unsupported"])
    frames = [(i, f) for i, (f, _) in enumerate(rows) if f not in skip]
    if all((old/(fid+".npz")).is_file() for _, fid in frames):
        return ex.Expanded(old, digest)
    # A missing gate cache only needs the inner validation subset. Keep it private.
    dest = out/"gates"
    dest.mkdir(exist_ok=True)
    probabilities = np.load(source/"prepared/val.npy", allow_pickle=False)
    for i, fid in tqdm(frames, desc="Recover inner validation gates"):
        ex.build_one((fid, probabilities[i]), vod=vod, source=source, folder=dest, n=5,
                     cutoff=ready["cutoff"], parent=ready["plan"]["reuse_from"])
    return ex.Expanded(dest, digest)


def calibrate(vod, source, original, out, digest):
    import torch
    from vod_a import train
    from vod_wide import expanded as ex
    from vod_wide.narrow_eval import load_net
    cache = source/"prepared"
    ckpt = snapshot(original, out, digest)
    ready, assignment = ex.verify(vod, source, out, 5)
    gate = sha(out/"experiment.json")
    best = torch.load(ckpt, map_location="cpu", weights_only=True)
    verify_best(best, gate, ready, cache)
    epoch = best["epoch"]
    print(f"3.2 m | best saved EMA epoch {epoch} | inner fault IoU @0.5 {best['score']:.3%}")
    path = out/"r2/results.json"
    if not path.exists():
        mask = calibration_gates(ex, vod, source, original, out, ready, assignment["val"], gate)
        args = SimpleNamespace(cache=cache, restriction=mask, workers=2, val_batch=1)
        val = train.loader(args, "val")
        net = load_net(ckpt, ex.settings(source), best, gate, cache, torch.device("cuda"), radius=3.2)
        with torch.no_grad():
            tuning = train.evaluate(val, *net[:-1], sweep=True, out=path.parent)
        cut = round(1000*tuning["best_grid"]["threshold"])/1000
        write(path, dict(epoch=epoch, checkpoint=str(ckpt), sha256=digest, gate=gate,
                         xgb_cutoff=ready["cutoff"]/train.SCALE, threshold=cut, inner_tuning=tuning))
    result = read(path)
    if (result["sha256"] != digest or result["gate"] != gate or result["epoch"] != epoch or
            not 0 < result["threshold"] <= 1 or
            result["threshold"] != result["inner_tuning"]["best_grid"]["threshold"]):
        raise ValueError("Incompatible inner validation calibration")
    print(f"Occupancy cutoff {result['threshold']:.3f} | selected by inner fault-area IoU")
    return gate


def export(vod, source, original, out, digest):
    import torch
    from vod_a.release import SEED
    from vod_wide import expanded, expanded_eval
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    ids = splits(vod)
    for path in [source/"repairs"/f"{i:05d}.npz" for i in range(0, len(ids["val"]), 48)]:
        if not path.is_file():
            raise FileNotFoundError(f"Missing original 1.6 m comparison archive {path}")
    gate = calibrate(vod, source, original, out, digest)
    gc.collect()
    torch.cuda.empty_cache()
    print("Exporting calibrated R2 additions on the official VoD L4 validation frames")
    expanded_eval.evaluate(vod, source, out, 5, expanded.settings(source), gate)


def detector_inputs(source, out, ids):
    policy = read(out/"repairs/policy.json")
    before = read(source/"repairs/policy.json")
    result = read(out/"r2/results.json")
    if not (ids == read(source/"ids.json") == read(out/"ids.json") and
            read(source/"release.json") == read(out/"release.json") and
            policy["r2"] == result["sha256"] == sha(out/BEST) and
            policy["level"] == 4 and policy["threshold"] == result["threshold"] and
            policy["experiment"] == sha(out/"experiment.json") and
            policy["frames"] == sha(out/"ids.json") and
            policy["original"] == sha(source/"repairs/policy.json") and
            before["threshold"] == read(source/"r2/results.json")["threshold"]):
        raise ValueError("The paired L4 exports, checkpoints or validation frames changed")
    def parts(path):
        return [sha(path/"repairs"/f"{i:05d}.npz") for i in range(0, len(ids["val"]), 48)]
    if policy["original_parts"] != parts(source):
        raise ValueError("The 1.6 m repairs changed after export")
    return dict(policy=sha(out/"repairs/policy.json"), chunks=parts(out), code=sha(__file__))


def detect(root, vod, source, out, name):
    from vod_wide.score import score
    if name not in DETECTORS:
        raise ValueError(name)
    ids = splits(vod)
    dest = out.parent/"detection"
    fixed(dest/"inputs.json", detector_inputs(source, out, ids))
    frozen = None
    if name == "SVEFusion":
        from vod_wide.clean_detectors import frozen_loader
        frozen = frozen_loader(name, root/"clean_detectors_v1", Path(os.environ["DETECTOR"]), ids, source)
    folders = {source: dest/ARMS[0], out: dest/ARMS[1]}
    print(f"{name} | clean, fog, 1.6 m, 3.2 m | {len(ids['val'])} frames each")
    score(name, source, dest/"shared", [source, out], levels=(0, 4), raw_only_levels=(0,),
          score_dirs=folders, frozen=frozen, reuse=source.parent)


def report(source, out, names):
    dest = out.parent/"detection"
    geometry = read(out/"reconstruction.json")
    meta = {arm: read(path/"r2/results.json") for arm, path in zip(ARMS, (source, out))}
    rows = []
    print("Official VoD L4 | 5 sweeps | KITTI 3D AP_R40 Moderate (%)")
    print("Detector    Input             Epoch   Cut    Car    Ped    Cyc    mAP   Fault IoU")
    for name in names:
        def metrics(arm, suffix):
            scores = read(dest/arm/f"{name}-{suffix}.json")["AP_3d"]["R40_moderate"]
            if not all(math.isfinite(scores[k]) for k in (*CLASSES, "mAP")):
                raise ValueError("Nonfinite AP")
            return scores
        entries = {"clean": metrics(ARMS[0], "0-raw"), "fog": metrics(ARMS[0], "4-raw")}
        for arm in ARMS:
            entries[arm] = metrics(arm, "4-repaired")
        for arm, scores in entries.items():
            epoch = meta.get(arm, {}).get("epoch", "")
            cut = meta.get(arm, {}).get("threshold", "")
            iou = geometry.get(arm, {}).get("fault_area_iou", "")
            vals = " ".join(f"{scores[k]:6.2f}" for k in (*CLASSES, "mAP"))
            print(f"{name:11} {arm:17} {epoch:>5} {cut:>5} {vals}  {format(iou, '.2%') if iou != '' else ''}")
            row = dict(detector=name, condition=arm, epoch=epoch, cutoff=cut, fault_area_iou=iou, **scores)
            for key in (*CLASSES, "mAP"):
                row[key+"_vs_fog_pp"] = scores[key]-entries["fog"][key]
                row[key+"_vs_1p6_pp"] = scores[key]-entries[ARMS[0]][key]
            rows.append(row)
        print(f"3.2 m minus 1.6 m | Car {row['Car_vs_1p6_pp']:+.2f} pp | mAP {row['mAP_vs_1p6_pp']:+.2f} pp")
    path = out.parent/"comparison.csv"
    with path.with_suffix(".part").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".part").replace(path)
    print("Results", path)


if __name__ == "__main__":
    root, vod, work = (Path(os.environ[k]) for k in ("ROOT", "VOD", "SNAPSHOT"))
    source = root/"experiment_A_l4dr_L4_only_v1/radar5"
    out = work/"radar5"
    if sys.argv[1] == "export":
        export(vod, source, root/"experiment_A_l4dr_L4_gate32_v1/radar5", out, os.environ["BEST_SHA"])
    elif sys.argv[1] == "report":
        report(source, out, sys.argv[2:])
    else:
        detect(root, vod, source, out, sys.argv[1])
