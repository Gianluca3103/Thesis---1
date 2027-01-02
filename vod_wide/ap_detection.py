"""Select shared and detector-specific occupancy cutoffs on inner VoD only."""
import csv
import os
from pathlib import Path
import sys

import numpy as np

from vod_a.release import SEED, CLASSES, EVAL, Scans, fixed, read, sha, splits, write
from . import ap_points, rel_detection as rel
from .loss_detection import TRIALS, DETECTORS
from .stage import EXTENT


def grid(geometry):
    return sorted(set(range(50, 1000, 50)) | {round(1000*geometry)})


def select(curves):
    """Equal detector weights, signed AP in percent. Break exact ties toward fewer additions."""
    if not curves:
        raise ValueError("No complete detector sweeps")
    cuts = sorted(next(iter(curves.values())))
    if not cuts or any(sorted(c) != cuts for c in curves.values()):
        raise ValueError("Unpaired detection thresholds")
    values = np.asarray([[c[k] for k in cuts] for c in curves.values()])
    if not np.isfinite(values).all():
        raise ValueError("Invalid detection AP")
    def winner(scores):
        return max(zip(scores, cuts))[1]
    return dict(shared=winner(values.mean(0)),
                individual={name:winner(row) for name, row in zip(curves, values)})


def table(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def ensure_pp(root, suite, detector, ids, scans, workers):
    from vod_a import detectors as det
    from .clean_detectors import pointpillars_state, train_pp
    work = root/"clean_detectors_v1"
    probe = suite/"detection_ap/pp_check"
    probe.mkdir(exist_ok=True, parents=True)
    cfg = det.config(detector/"upstream", probe, scans, "PP_lidar")
    args = work, detector, ids, suite/"wbce", cfg.OPTIMIZATION.NUM_EPOCHS, probe/"PP_lidar.yaml"
    try:
        path, _, spec = pointpillars_state(*args)
    except RuntimeError:
        if os.getenv("PP_CKPT") or not (work/"detectors/PP_lidar-clean.pth").is_file():
            raise
        print("Resuming the existing clean PointPillars job from its last complete epoch")
        train_pp(work/"detectors", detector, ids, scans, workers, 8)
        path, _, spec = pointpillars_state(*args)
    print("Selected PointPillars", path, "epoch", spec["epoch"])


def load(root, suite, name, detector, ids, scans, folder):
    from vod_a import detectors as det
    from .clean_detectors import frozen_loader
    folder.mkdir(exist_ok=True, parents=True)
    base = "L4DR" if name in rel.NAMES else name
    cfg = det.config(detector/"upstream", folder, scans, base)
    if tuple(cfg.DATA_CONFIG.POINT_CLOUD_RANGE) != EXTENT:
        raise ValueError("Detector range mismatch")
    empty = det.VoD(cfg, scans, base, [])
    src = suite/"wbce"
    dataset = det.VoD
    if name == "L4DR":
        model, path = det.official(cfg, empty, scans), Path(scans.files["VoD_KITTI.pth"])
    elif name in rel.NAMES:
        loader = rel.frozen_loader(name, rel.checkpoints(root)[name], src, folder)
        model, path, dataset = loader(det, cfg, empty)
    else:
        loader = frozen_loader(name, root/"clean_detectors_v1", detector, ids, src, folder/(base+".yaml"))
        model, path, dataset = loader(det, cfg, empty)
    model.eval().requires_grad_(False)
    identity = dict(detector=name, checkpoint=sha(path), config=sha(folder/(base+".yaml")),
                    code=sha(det.__file__), scoring=sha(Path(det.__file__).with_name("scores.py")),
                    ids=sha(src/"ids.json"), driver=sha(__file__))
    fixed(folder/"identity.json", identity)
    return model, cfg, empty, dataset, identity


def evaluate(root, suite, name, detector, ids, scans, workers, part):
    from vod_a import detectors as det
    dest = suite/"detection_ap"
    folder = dest/name
    inner = part == "inner"
    if not inner:
        selected = read(dest/"selection.json")
        if name not in selected["detectors"]:
            raise ValueError("Detector absent from inner calibration")
    model, cfg, empty, dataset, identity = load(root, suite, name, detector, ids, scans, folder)
    manifests = {arm:read(dest/arm/part/"manifest.json") for arm in TRIALS}
    frames = manifests["wbce"]["frames"]
    expected = ap_points.inner_frames(ids, read(root/"experiment_A_l4dr_L4_only_v1/radar5/assignment.json"),
            read(root/"experiment_A_l4dr_L4_only_v1/radar5/prepared/ready.json")) if inner else ids["val"]
    if frames != expected or any(m["frames"] != frames or m["split"] != part or m["arm"] != arm
                                  for arm, m in manifests.items()):
        raise ValueError("Unexpected frame list")
    fixed(folder/part/"inputs.json", manifests)
    infos = det.annotations(empty, frames, part, folder, workers)
    gt = [v["annos"] for v in infos]
    data = dataset(cfg, scans, name, infos)
    if data.training or any("annos" in v for v in data.vod_infos):
        raise ValueError("Labels present in inference data")

    def measure(key, beta, additions=None):
        target = folder/part/(key+".json")
        if not target.exists():
            data.beta, data.added = beta, additions
            det.trainer.set_random_seed(SEED)
            predictions, _ = det.trainer.predict(model, data, workers, 1)
            scores = det.ap(gt, predictions)
            write(target, scores)
        scores = read(target)["R40_moderate"]
        print(f"{part} {name} {key} | {len(frames)} frames | mAP {scores['mAP']:.3f}")
        return scores

    if not inner:
        for key, level in (("clean",0), ("fog",4)):
            previous = suite/"detection/shared/scores"/f"{name}-{level}-raw.json"
            target = folder/part/(key+".json")
            if previous.exists() and not target.exists():
                raw = read(previous)
                if (all(raw.get(k)==v for k,v in identity.items() if k != "driver")
                        and raw["beta"]==EVAL[level] and raw["frames"]==len(frames) and raw["arm"]=="raw"):
                    write(target, raw["AP_3d"])
            measure(key, EVAL[level])
    for arm, manifest in manifests.items():
        if inner:
            cuts = grid(manifest["source"]["threshold"])
        else:
            choice = selected["trials"][arm]
            if manifest["source"] != read(dest/arm/"inner/manifest.json")["source"]:
                raise ValueError("R2 changed after tuning")
            cuts = sorted({choice["shared"], choice["individual"][name]})
        cloud = {}
        for cut in cuts:
            key = f"{arm}_{cut:03d}"
            if not (folder/part/(key+".json")).exists() and not cloud:
                for i in range(0,len(frames),48):
                    with np.load(dest/arm/part/f"{i:05d}.npz",allow_pickle=False) as archive:
                        cloud.update({fid:archive[fid] for fid in frames[i:i+48]})
            added = {fid:ap_points.threshold(p,cut) for fid,p in cloud.items()} if cloud else None
            measure(key, EVAL[4], added)


def choose(dest, names):
    trials, rows = {}, []
    for arm in TRIALS:
        manifest = read(dest/arm/"inner/manifest.json")
        curves = {}
        for name in names:
            folder = dest/name/"inner"
            if read(folder/"inputs.json")[arm] != manifest:
                raise ValueError("Mismatched inner calibration inputs")
            curves[name] = {}
            for cut in grid(manifest["source"]["threshold"]):
                metrics = read(folder/f"{arm}_{cut:03d}.json")["R40_moderate"]
                rows.append(dict(arm=arm, detector=name, cut=cut/1000, **metrics))
                curves[name][cut] = metrics["mAP"]
        trials[arm] = select(curves)
        print(arm, "inner mAP cutoffs (thousandths)", trials[arm])
    table(dest/"inner_sweep.csv", rows)
    write(dest/"selection.json", dict(detectors=names, trials=trials))


def report(dest):
    selection = read(dest/"selection.json")
    rows = []
    print("Official VoD L4 | KITTI 3D AP_R40 Moderate (%)")
    print("Detector       Run   Clean    Fog   Shared cut    mAP    Gain   Own cut    mAP    Gain")
    for name in selection["detectors"]:
        folder = dest/name/"official"
        for arm,(letter,_) in TRIALS.items():
            choice = selection["trials"][arm]
            shared, own = choice["shared"], choice["individual"][name]
            files = dict(clean="clean", fog="fog", shared=f"{arm}_{shared:03d}", own=f"{arm}_{own:03d}")
            scores = {k:read(folder/(f+".json"))["R40_moderate"] for k,f in files.items()}
            row = dict(detector=name, run=letter, loss=arm, shared_cut=shared/1000, own_cut=own/1000)
            for k, values in scores.items():
                for metric in ("mAP", *CLASSES):
                    row[k+"_"+metric] = values[metric]
                    if k in ("shared","own"):
                        row[k+"_gain_"+metric+"_pp"] = values[metric]-scores["fog"][metric]
            rows.append(row)
            print("{detector:14} {run:>3} {clean_mAP:7.2f} {fog_mAP:6.2f} {shared_cut:11.3f} "
                  "{shared_mAP:7.2f} {shared_gain_mAP_pp:+7.2f} {own_cut:9.3f} "
                  "{own_mAP:7.2f} {own_gain_mAP_pp:+7.2f}".format(**row))
    table(dest/"comparison.csv", rows)
    print("Results",dest/"comparison.csv")


def main():
    job, *args = sys.argv[1:]
    root, suite, detector, vod = (Path(os.environ[k]) for k in ("ROOT","SUITE","DETECTOR","VOD"))
    dest = suite/"detection_ap"
    if job == "select":
        choose(dest, args)
    elif job == "report":
        report(dest)
    else:
        ids = splits(vod)
        if read(suite/"wbce/ids.json") != ids:
            raise ValueError("VoD split mismatch")
        scans = Scans(vod, read(suite/"wbce/release.json"))
        workers = int(os.getenv("DETECTOR_WORKERS","2"))
        if job == "pp":
            ensure_pp(root, suite, detector, ids, scans, workers)
        elif job in ("inner", "official") and args[0] in DETECTORS + rel.NAMES:
            evaluate(root, suite, args[0], detector, ids, scans, workers, job)
        else:
            raise ValueError("Unknown evaluation job")


if __name__ == "__main__":
    main()
