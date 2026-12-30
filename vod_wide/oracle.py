"""Gate diagnostic only. Clean data enters after gate selection and is never used for fitting."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import partial
import io
import json
import os
from pathlib import Path
import sys

import numpy as np
from tqdm import tqdm

from vod_a.release import (CLASSES, EVAL, FILES, SEED, Scans, fixed, read, read_repairs,
                           sha, splits, write)
from .review import TOTAL, check, repaired_keys
from .stage import EXTENT

NAMES = ("measured", "saved_R2", "oracle_active", "oracle_radar")
CHUNK = 48


def plan():
    stacks = tuple(map(int, os.getenv("SWEEPS", "5 20").split()))
    levels = tuple(map(int, os.getenv("LEVELS", "4").split()))
    check(stacks and len(set(stacks)) == len(stacks) and set(stacks) <= {5, 20},
          "Choose 5 and/or 20 sweeps")
    check(levels and len(set(levels)) == len(levels) and set(levels) <= set(range(5)),
          "Choose levels 0 through 4")
    return stacks, levels


def masks(obs, target, radar, active, r2):
    """Eligible sites always exclude observed occupancy, including surviving echoes."""
    def mask(k):
        a = np.zeros(TOTAL, bool)
        check(np.all((0 <= k) & (k < TOTAL)), "Invalid key")
        a[k] = True
        return a
    seen, truth, support, chosen = map(mask, (obs, target, radar, active))
    check(support[active].all(), "XGBoost expanded the radar gate")
    check(chosen[r2].all() and not seen[r2].any(), "Saved R2 additions disagree with the replayed gate")
    missing = truth & ~seen
    return (missing & chosen), (missing & support)


def select_indices(point_ids, point_keys, keep):
    """Take every original XYZI return in a selected cell, including multiple returns."""
    selected = keep[point_keys]
    out = point_ids[selected].astype(np.int32)
    check(len(np.unique(point_keys[selected])) == int(keep.sum()), "Incomplete oracle point selection")
    return out


def joined(measured, clean, indices):
    check(indices.ndim == 1 and np.issubdtype(indices.dtype, np.integer) and
          (not len(indices) or (indices[0] >= 0 and indices[-1] < len(clean) and
                                np.all(indices[1:] > indices[:-1]))), "Bad oracle indices")
    result = np.concatenate((measured, clean[indices]))
    check(np.array_equal(result[:len(measured)], measured), "Changed measured points")
    return result


def view(arm, levels, task):
    from vod_a import inputs
    from aura_fog.experiment_b_eval import describe, NAMES as FLAGS

    fid, repairs = task
    scans, n = arm.scans, arm.sweeps
    t = inputs.geometry(scans, fid)
    inv = np.linalg.inv(t)
    radar, sites = inputs.support(scans, fid, t, n)
    support = inputs.gate_keys(sites)
    observations = [inputs.measurement(scans.scan(fid, EVAL[level]), inv, radar, n)
                    for level in levels]
    probabilities = inputs.predict(*arm.localizer, [x for _, x in observations])
    check(np.isfinite(probabilities).all(), "Invalid localization probabilities")
    gates = [inputs.select_sites(obs, sites, p, arm.cutoff)["fine_zyx"].numpy()
             for (obs, _), p in zip(observations, probabilities)]

    # Only now read the clear reference. Use the same half-open box and radar FoV as R2.
    clean = scans.scan(fid, "clear")
    rows = np.flatnonzero(((clean[:, :3] >= inputs.MINIMUM) & (clean[:, :3] < inputs.MAXIMUM)).all(1))
    rows = rows[inputs.in_fov(clean[rows], inv)]
    keys = inputs.keys(clean[rows])
    target, ng = inputs.labels(clean, inv, fid)
    check(np.array_equal(np.unique(keys), target), "Different clean crop or key order")
    data, stats = {}, {}
    for level, (obs, _), gate in zip(levels, observations, gates):
        r2 = repaired_keys(repairs[level])
        active, full = masks(obs, target, support, inputs.gate_keys(gate), r2)
        fixed_counts, valid, flags = describe(obs, target, ng, sites)
        eligible = support[valid.numpy()]
        flags = flags.numpy()
        is_active = np.zeros(TOTAL, bool)
        is_active[inputs.gate_keys(gate)] = True
        allowed = is_active[eligible]
        # All metrics use the same reference region even when XGBoost abstains.
        chosen = (np.zeros(len(eligible), bool), np.isin(eligible, r2, assume_unique=True),
                  active[eligible], full[eligible])
        check(int(chosen[1].sum()) == len(r2), "R2 occupancy count mismatch")
        for name, take in zip(NAMES, chosen):
            counts = dict(fixed_counts)
            if name in ("saved_R2", "oracle_active"):
                counts.update(eligible=int(allowed.sum()), covered=int(active.sum()),
                              covered_ng=int(flags[3, allowed].sum()), empty_gate=int(not allowed.any()))
            counts.update({k: int(a[take].sum()) for k,a in zip(FLAGS,flags)})
            counts["points_added"] = int(take.sum())
            if name in NAMES[2:]:
                pick = select_indices(rows, keys, active if name == "oracle_active" else full)
                check(counts["inside_fp"] + counts["outside_fp"] == 0 and
                      counts["hit"] == counts["covered"], "Oracle is inconsistent with its gate")
                data[f"{fid}_{level}_{name}"] = pick
                counts["points_added"] = len(pick)
            stats[f"{level}_{name}"] = counts
    return data, stats


def source_key(arm_path, levels):
    return dict(code=sha(__file__), ids=sha(arm_path/"ids.json"), levels=list(levels),
                run=sha(arm_path/"run.json"), policy=sha(arm_path/"repairs/policy.json"),
                shards=[sha(p) for p in sorted((arm_path/"repairs").glob("*.npz"))])


def prepare(arm, out, levels, workers):
    from aura_fog.experiment_b_eval import ratios
    from vod_a.inputs import save_npz
    totals = {f"{level}_{name}": Counter() for level in levels for name in NAMES}
    out.mkdir(exist_ok=True, parents=True)
    identity = source_key(arm.path, levels)
    fixed(out/"source.json", identity)
    chunks = {}
    with ThreadPoolExecutor(max_workers=workers) as pool, tqdm(
            total=len(arm.ids), desc=f"VoD | radar{arm.sweeps} | gate and IoU", unit="frame") as bar:
        for start in range(0, len(arm.ids), CHUNK):
            path = out/f"{start:05d}.npz"
            ids = arm.ids[start:start+CHUNK]
            if not path.exists():
                with np.load(arm.path/"repairs"/path.name, allow_pickle=False) as archive:
                    tasks = [(f, {l: archive[f"{f}_{l}"] for l in levels}) for f in ids]
                data, details = {}, {}
                for fid, (points, counts) in zip(ids, pool.map(partial(view, arm, levels), tasks)):
                    data.update(points)
                    details[fid] = counts
                    bar.update()
                save_npz(path, **data, details=json.dumps(details))
            else:
                bar.update(len(ids))
            with np.load(path,allow_pickle=False) as archive:
                details = json.loads(archive["details"].item())
            check(list(details) == ids, "Different cached validation frame IDs")
            for frame in details.values():
                for k, counts in frame.items():
                    totals[k].update(counts)
            chunks[path.name] = sha(path)
    check(all(c["views"] == len(arm.ids) for c in totals.values()), "Partial validation data")
    results = {}
    for k,c in totals.items():
        result = ratios(c)
        result["in_gate_iou"] = c["hit"] / (c["covered"] + result["false_additions"]) if (
            c["covered"] + result["false_additions"]) else None
        results[k] = result
        print(f"radar{arm.sweeps} {k} | scene {pct(result['scene_iou'])} | "
              f"fault {pct(result['fault_area_iou'])} | additions {pct(result['additions_iou'])}")
    for level in levels:
        observed = results[f"{level}_measured"]
        r2 = results[f"{level}_saved_R2"]
        gated = results[f"{level}_oracle_active"]
        full = results[f"{level}_oracle_radar"]
        check(observed["scene_iou"] <= gated["scene_iou"] <= full["scene_iou"]
              and r2["scene_iou"] <= gated["scene_iou"], "Oracle scene IoU consistency failure")
        check(r2["counts"]["points_added"] == arm.info["summary"][EVAL[level]]["added"],
              "Saved R2 totals differ from the run summary")
    write(out/"reconstruction.json", dict(source=identity, chunks=chunks, results=results))


def pct(x):
    return "    —  " if x is None else f"{100*x:6.2f}%"


def load_indices(folder, hashes, frames, level, name):
    indices = {}
    for start in range(0, len(frames), CHUNK):
        p = folder/f"{start:05d}.npz"
        check(sha(p) == hashes[p.name], "Changed point selection "+str(p))
        with np.load(p, allow_pickle=False) as data:
            for fid in frames[start:start+CHUNK]:
                indices[fid] = data[f"{fid}_{level}_{name}"]
    return indices


def score(wide, vod, root, stacks, levels):
    # This process runs with the detector's Python 3.8, without the Stage II imports.
    from vod_a import detectors as det

    class OracleDataset(det.VoD):
        indices = None

        def get_pc(self, idx):
            measured, radar5 = super().get_pc(idx)
            if self.indices is not None:
                check(self.added is None and not self.training, "Cannot mix R2 and oracle")
                measured = joined(measured, self.scans.scan(idx, "clear"), self.indices[idx])
            return measured, radar5

    workers = int(os.getenv("DETECTOR_WORKERS","4"))
    ids = splits(vod)
    frames = ids["val"]
    files = read(wide/f"radar{stacks[0]}"/"release.json")
    scans = Scans(vod, files)
    fixed(root/"ids.json", ids)
    cfg = det.config(Path(os.environ["DETECTOR"])/"upstream", root, scans, "L4DR")
    check(tuple(cfg.DATA_CONFIG.POINT_CLOUD_RANGE) == EXTENT, "Detector range mismatch")
    empty = OracleDataset(cfg, scans, "L4DR", [])
    model = det.official(cfg, empty, scans).eval().requires_grad_(False)
    infos = det.annotations(empty, frames, "val", root, workers)
    gt = [v["annos"] for v in infos]
    dataset = OracleDataset(cfg, scans, "L4DR", infos)
    identity = dict(detector="L4DR", checkpoint=FILES["VoD_KITTI.pth"][1], frames=len(frames),
                    ids=sha(root/"ids.json"), config=sha(root/"L4DR.yaml"),
                    code=sha(det.__file__), scoring=sha(Path(det.__file__).with_name("scores.py")))
    rows = []
    print("Frozen L4DR | KITTI 3D AP_R40 Moderate | detector radar fixed at five sweeps")
    for n in stacks:
        src, folder = wide/f"radar{n}", root/f"radar{n}"
        rec = read(folder/"reconstruction.json")
        check(rec["source"] == source_key(src,levels) and read(src/"ids.json") == ids and
              read(src/"release.json") == files, "Different run, split or input files")
        for level in levels:
            dataset.beta = EVAL[level]
            for name in NAMES:
                original = {"measured":"raw", "saved_R2":"repaired"}.get(name)
                path = (root if name=="measured" else folder)/f"L{level}_{name}.json"
                key = dict(identity, beta=dataset.beta, arm=original or name,
                           repairs=None if name=="measured" else rec["source"]["policy"])
                if not original:
                    key.update(oracle=sha(folder/"reconstruction.json"))
                paths = [path]
                if original:
                    paths.append(src/"scores"/f"L4DR-{level}-{original}.json")
                result, reused = None, False
                for candidate in paths:
                    if candidate.is_file():
                        old = read(candidate)
                        if all(k in old and old[k]==v for k,v in key.items()):
                            result, reused = old, candidate == path
                            print("Reusing",candidate)
                            break
                if result is None:
                    print(f"L{level} radar{n} {name} | {len(frames)} validation frames")
                    dataset.added = read_repairs(src,frames,level) if name=="saved_R2" else None
                    dataset.indices = None if original else load_indices(folder,rec["chunks"],frames,level,name)
                    det.trainer.set_random_seed(SEED)
                    pred, stats = det.trainer.predict(model,dataset,workers,1)
                    result = dict(key,AP_3d=det.ap(gt,pred),resources=stats)
                    dataset.added = dataset.indices = None
                if not reused:
                    write(path,result)
                ap = result["AP_3d"]["R40_moderate"]
                metrics = rec["results"][f"{level}_{name}"]
                rows.append(dict(sweeps=n, level=level, input=name, frames=len(frames),
                                 **{k:ap[k] for k in (*CLASSES,"mAP")},
                                 **{k:metrics[k] for k in ("scene_iou","fault_area_iou","additions_iou",
                                           "in_gate_iou","precision","recall","non_ground_recall")},
                                 points_added=metrics["counts"]["points_added"],
                                 voxels_added=metrics["counts"]["hit"]+metrics["false_additions"]))
                print(f"{name} | mAP {ap['mAP']:.2f} | scene {pct(metrics['scene_iou'])}")
    report(root, rows)


def report(root, rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    dest = root/"comparison.csv"
    dest.write_text(stream.getvalue(), encoding="utf-8")
    print("\nOracle diagnostic | AP_R40 Moderate and pooled exact voxel IoUs (%)")
    print("Fog Scans  Input               Car    Ped. Cyclist    mAP    Scene    Fault    Added")
    for r in rows:
        print(f"L{r['level']}  {r['sweeps']:>4}   {r['input']:<15} {r['Car']:6.2f} {r['Pedestrian']:6.2f}"
              f" {r['Cyclist']:7.2f} {r['mAP']:6.2f}  {pct(r['scene_iou'])}  {pct(r['fault_area_iou'])}"
              f"  {pct(r['additions_iou'])}")
    print("Only oracle rows append ground-truth returns. These are diagnostic results.")
    print("CSV (AP in %, IoU in fractions):",dest)


def main():
    stacks,levels = plan()
    wide,vod,root = map(lambda k: Path(os.environ[k]), ("WIDE","VOD","ORACLE"))
    root = root/("L"+"-".join(map(str,levels)))
    root.mkdir(exist_ok=True,parents=True)
    if sys.argv[1:] == ["prepare"]:
        import torch
        from .run import grid_check
        from .review import Arm
        torch.set_num_threads(1)
        grid_check()
        ids = splits(vod)["val"]
        for n in stacks:
            arm = Arm(wide/f"radar{n}", n, vod)
            check(arm.ids == ids, "Expected official validation frames")
            print(f"L4-trained radar{n} | XGBoost {arm.info['cutoff']:.4f} | saved EMA epoch "
                  f"{arm.info['epoch']} | occupancy {arm.info['threshold']:.3f}")
            prepare(arm,root/f"radar{n}",levels,int(os.getenv("GATE_WORKERS","4")))
    elif sys.argv[1:] == ["detect"]:
        score(wide,vod,root,stacks,levels)
    else:
        raise SystemExit("Use scripts/run_vod_gate_oracle.sh")


if __name__ == "__main__":
    main()
