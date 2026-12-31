"""Oracle pruning of existing R2 additions only. Never feed clean returns to a detector."""
import csv
import os
from pathlib import Path

import numpy as np

from vod_a.release import CLASSES, EVAL, SEED, Scans, read, read_repairs, sha, write
from vod_fog.cache import STEP, camera_from_sensor
from .l4dr_all import single_meta
from .review import check, repaired_keys
from .stage import EXTENT, DIMS


def scan_keys(scan, inv):
    # Match the wide version of vod_a.inputs.region and aura_fog.localization.keys.
    # Detector Python does not need the training environment or narrow-grid constants.
    lo, hi = np.asarray(EXTENT, dtype=np.float32).reshape(2, 3)
    xyz = scan[:, :3]
    xyz = xyz[((xyz >= lo) & (xyz < hi)).all(axis=1)]
    r = xyz @ inv[:2, :3].T + inv[:2, 3]
    xyz = xyz[(r[:, 0] > 0) & (abs(r[:, 1]) <= np.tan(np.deg2rad(70))*r[:, 0])]
    cells = ((xyz-lo)/STEP).astype(np.int32)
    np.clip(cells, 0, np.array(DIMS)-1, out=cells)
    return np.unique(np.ravel_multi_index(tuple(cells.T), DIMS))


def exact_subset(added, observed, target):
    k = repaired_keys(added)
    check(not np.isin(k, observed).any(), "R2 additions overlap measured occupancy")
    return added[np.isin(k, target)]


def partition(scans, additions, out):
    from tqdm import tqdm
    exact = {}
    with (out/"counts.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame", "all", "exact", "extra"])
        for fid, points in tqdm(additions.items(), desc="Partition saved R2 centres"):
            l, r = [camera_from_sensor((folder/(fid+".txt")).read_bytes())
                    for folder in (scans.lidar/"calib", scans.rc)]
            inv = np.linalg.inv(np.linalg.solve(l, r))
            seen = scan_keys(scans.scan(fid, EVAL[4]), inv)
            truth = scan_keys(scans.scan(fid, "clear"), inv)
            exact[fid] = exact_subset(points, seen, truth)
            writer.writerow([fid, len(points), len(exact[fid]), len(points)-len(exact[fid])])
    total, hits = [sum(map(len, a.values())) for a in (additions, exact)]
    print(f"All {total:,} | exact {hits:,} | extra {total-hits:,}")
    check(0 < hits < total, "No contrast between arms or no restored hits")
    return exact


def evaluate(name, detector, src, out, scans, ids, arms):
    import torch
    from vod_a import detectors as det
    from .clean_detectors import check_state, legacy_dataset
    folder = out/name
    folder.mkdir()
    cfg = det.config(detector/"upstream", folder, scans, name)
    check(tuple(cfg.DATA_CONFIG.POINT_CLOUD_RANGE) == EXTENT, "Unexpected detector range")
    empty = det.VoD(cfg, scans, name, [])
    cls = det.VoD
    if name == "L4DR":
        path = Path(scans.files["VoD_KITTI.pth"])
        model = det.official(cfg, empty, scans)
    else:
        path = Path(os.environ["SVE_CKPT"])
        state = torch.load(path, map_location="cpu", weights_only=True)
        spec = check_state(path, state, name, ids, sha(src/"ids.json"), detector,
                           cfg.OPTIMIZATION.NUM_EPOCHS)
        check(spec["epoch"] == 80, "Expected clean SVEFusion epoch 80")
        if spec["format"] == "legacy_centroids":
            cls = legacy_dataset(det, spec)
        model = det.trainer.training_model(cfg, empty, "fp32")
        model.load_state_dict(state["model"], strict=True)
        del state
    print("Frozen", name, path)
    write(folder/"identity.json", dict(path=str(path), sha256=sha(path), config=sha(folder/(name+".yaml"))))
    model.eval().requires_grad_(False)
    workers = int(os.getenv("DETECTOR_WORKERS", "2"))
    infos = det.annotations(empty, ids["val"], "val", folder, workers)
    gt = [v["annos"] for v in infos]
    dataset = cls(cfg, scans, name, infos)
    dataset.beta = EVAL[4]
    results = {}
    for arm, added in arms.items():
        dataset.added = added
        det.trainer.set_random_seed(SEED)
        print(name, arm, dataset.beta, len(dataset))
        pred, _ = det.trainer.predict(model, dataset, workers, 1)
        check(len(pred) == 1296, "Incomplete detector predictions")
        scores = det.ap(gt, pred)
        write(folder/(arm+".json"), scores)
        results[arm] = scores["R40_moderate"]
        print("KITTI 3D AP_R40 Moderate", results[arm])
    return results


def report(name, results, writer):
    metrics = (*CLASSES, "mAP")
    diff = {k: results["all_added"][k]-results["exact_only"][k] for k in metrics}
    print(name, " | ".join(metrics))
    for arm, values in list(results.items()) + [("all_minus_exact_pp", diff)]:
        print(f"{arm:20}", " ".join(f"{values[k]:8.3f}" for k in metrics))
        writer.writerow([name, arm, *(values[k] for k in metrics)])


def main():
    root, detector, vod, out = (Path(os.environ[k]) for k in ("ROOT", "DETECTOR", "VOD", "OUT"))
    src = root/"experiment_A_l4dr_L4_only_v1/radar5"
    meta = single_meta(src, 5, vod)
    run = read(src/"run.json")
    check(meta["epoch"] == 26 and run["geometry"] == list(EXTENT) and run["voxels"] == list(DIMS)
          and run["eval_beta"] == list(EVAL), "Expected radar5 +0 epoch 26 wide L4")
    ids = read(src/"ids.json")
    check(len(ids["val"]) == 1296 and EVAL[4] == "0.200", "Unexpected VoD conditions")
    write(out/"source.json", dict(meta, source=str(src), oracle_diagnostic=True))
    print("VoD validation | L4 | radar5 +0 epoch 26 | calibrated", meta["threshold"])
    scans = Scans(vod, read(src/"release.json"))
    added = read_repairs(src, ids["val"], 4)
    arms = dict(fog=None, all_added=added, exact_only=partition(scans, added, out))
    with (out/"comparison.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["detector", "arm", *CLASSES, "mAP"])
        for name in ("SVEFusion", "L4DR"):
            results = evaluate(name, detector, src, out, scans, ids, arms)
            report(name, results, writer)
            stream.flush()
    print("Results", out/"comparison.csv")


if __name__ == "__main__":
    main()
