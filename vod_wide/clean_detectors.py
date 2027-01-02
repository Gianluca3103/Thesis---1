"""Find trained clean SVEFusion weights and train a separate clear-scan PointPillars."""
import os
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

from vod_a.release import CLASSES, Scans, append, fixed, read, sha, splits, write
from . import dense_detection as dd, dense_snapshot
from .score import score
from .stage import EXTENT


def candidates(root, detector, home, extra=()):
    # Search detector runs only. Never crawl the raw VoD scans or development environments.
    yield root/"experiment_A_l4dr_range_v1/detectors/SVEFusion-clean.pth"
    yield root/"experiment_A_r2_5f/SVEFusion-clean.pth"
    for folder in (root, detector, *extra):
        if not folder.is_dir():
            continue
        for current, dirs, names in os.walk(folder):
            p = Path(current)
            skip = {"venv", "env", "tools", "data", "upstream", "prepared", "repairs",
                    "runtime", "targets", "cache", "r2-source", "reconstruction", "tensorboard"}
            dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d.lower() not in skip
                             and len(p.relative_to(folder).parts) < 5)
            if "SVEFusion-clean.pth" in names:
                yield p/"SVEFusion-clean.pth"
            if p.name == "clean" and p.parent.name == "outputs":
                for filename in ("epoch_080.pth", "latest.pth", "best_map.pth"):
                    if filename in names:
                        yield p/filename
    for base in (home, root.parent, root.parent.parent):
        for pattern in ("*/outputs/clean", "SVEFusion*/*/outputs/clean", "*/SVEFusion*/outputs/clean"):
            for folder in sorted(base.glob(pattern)):
                for name in ("epoch_080.pth", "latest.pth", "best_map.pth"):
                    yield folder/name


def check_state(path, state, name, ids, split_hash, detector, epochs, allow_earlier=False):
    meta = state["identity"]
    epoch = int(state["epoch"])
    if not state["model"] or not 1 <= epoch <= epochs or meta["epochs"] != epochs:
        raise ValueError(f"Unexpected epoch {epoch} or training schedule")
    if epoch != epochs and not allow_earlier:
        raise ValueError(f"epoch {epoch}/{epochs}, keeping only completed runs by default")
    if meta.get("training") == "clean" and meta.get("detector") == name:
        if meta["split"] != split_hash:
            raise ValueError("VoD split hash differs")
        return {"format": "native", "epoch": epoch}
    if name != "SVEFusion" or meta.get("mode") != "clean":
        raise ValueError("Wrong detector or training condition")
    # Earlier outputs/clean checkpoints have a different schema and preprocessing.
    cfg = path.parent/"config.yaml"
    if not cfg.is_file():
        cfg = detector/"data/configs/clean_val.yaml"
    if sha(cfg) != meta["config_sha256"]:
        raise ValueError("SVEFusion configuration hash mismatch")
    spec = yaml.safe_load(cfg.read_text())
    data = spec["DATA_CONFIG"]
    if (spec["MODEL"]["NAME"] != name or tuple(spec["CLASS_NAMES"]) != CLASSES
            or tuple(data["POINT_CLOUD_RANGE"]) != EXTENT):
        raise ValueError("Different network, classes or point cloud range")
    manifest = detector/"data/dataset.json"
    if manifest.is_file() and sha(manifest) == meta["data_sha256"]:
        original = read(manifest)["splits"]
    else:
        original = read(path.parent/"splits.json")
    if any(sorted(original[k]) != sorted(ids[k]) for k in ("train", "val")):
        raise ValueError("Different VoD train or validation frames")
    mean, std = (np.asarray(data["RADAR_TRAIN_"+k], dtype=float) for k in ("MEAN", "STD"))
    if (mean.shape != (3,) or std.shape != (3,) or not np.isfinite([mean, std]).all()
            or np.any(std <= 0)):
        raise ValueError("Invalid training radar normalization")
    return dict(format="legacy_centroids", epoch=epoch, mean=mean.tolist(), std=std.tolist())


def find_sve(paths, ids, split_hash, detector, epochs, explicit=False):
    seen = set()
    matches = []
    for path in paths:
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        print("Checking", path, flush=True)
        try:
            state = torch.load(path, map_location="cpu", weights_only=True)
            spec = check_state(path, state, "SVEFusion", ids, split_hash, detector, epochs, explicit)
            del state
        except Exception as exc:
            print("  Skipped", str(exc)[:350])
            continue
        print("  Clean SVEFusion", spec["format"], "epoch", spec["epoch"])
        matches.append((path, spec))
    if not matches:
        return None
    path, spec = min(matches, key=lambda x: x[1]["format"] != "native")
    return dict(path=str(path), sha256=sha(path), **spec)


def legacy_dataset(det, spec):
    from common import centroid_lidar
    mean, std = np.array(spec["mean"]), np.array(spec["std"])

    class Legacy(det.VoD):
        def get_pc(self, idx):
            if self.training:
                raise RuntimeError("The legacy SVEFusion adapter is evaluation-only")
            lidar = self.scans.scan(idx, self.beta)
            if self.added is not None:
                lidar = append(lidar, self.added[idx])
            radar = self.scans.radar5(idx)
            radar[:, 3:6] = (radar[:, 3:6]-mean)/std
            return centroid_lidar(lidar[:, :3]), radar
    return Legacy


def train_pp(out, detector, ids, scans, workers, batch):
    from vod_a import detectors as det
    fixed(out/"ids.json", ids)
    cfg = det.config(detector/"upstream", out, scans, "PP_lidar")
    if (cfg.MODEL.NAME != "PointPillar" or cfg.DATA_CONFIG.SENSOR != "LiDAR" or
            tuple(cfg.DATA_CONFIG.POINT_CLOUD_RANGE) != EXTENT):
        raise ValueError("Expected LiDAR-only PointPillars in the VoD evaluation range")
    empty = det.VoD(cfg, scans, "PP_lidar", [])
    path = out/"PP_lidar-clean.pth"
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        meta = state["identity"]
        check_state(path, state, "PP_lidar", ids, sha(out/"ids.json"), detector,
                    cfg.OPTIMIZATION.NUM_EPOCHS, allow_earlier=True)
        if meta["config"] != sha(out/"PP_lidar.yaml"):
            raise ValueError("PointPillars training configuration changed")
        if state["epoch"] == cfg.OPTIMIZATION.NUM_EPOCHS:
            print("PointPillars already completed", path)
            return
        batch = meta["batch"]
        del state
    infos = det.annotations(empty, ids["train"], "train", out, workers)
    data = det.VoD(cfg, scans, "PP_lidar", infos, True)
    if data.beta != "clear" or data.added is not None or not data.training:
        raise RuntimeError("Unexpected PointPillars training inputs")
    print(f"Clean VoD only | {len(infos)} train frames | FP32 | batch {batch} | workers {workers}")
    det.train_clean(cfg, data, out, workers, batch)
    print("PointPillars saved", path)


def pointpillars_state(work, detector, ids, src, epochs, config=None):
    """Prefer the original completed checkpoint. Also support the clean baseline trainer."""
    root = work.parent
    clean = root/"clean_lidar_baselines_v1/PP_lidar"
    explicit = os.getenv("PP_CKPT")
    candidates = [Path(explicit)] if explicit else [
        work/"detectors/PP_lidar-clean.pth", clean/"latest.pth",
        root/"experiment_A_l4dr_range_v1/detectors/PP_lidar-clean.pth",
        root/"experiment_A_r2_5f/PP_lidar-clean.pth", clean/"best_map.pth"]
    for path in candidates:
        if not path.is_file():
            print("PointPillars missing", path)
            continue
        try:
            state = torch.load(path, map_location="cpu", weights_only=True)
            mode = check_state(path, state, "PP_lidar", ids, sha(src/"ids.json"), detector,
                               epochs, allow_earlier=path.name == "best_map.pth")
            if config is not None and state["identity"]["config"] != sha(config):
                raise ValueError("PointPillars configuration hash mismatch")
            if state["epoch"] < epochs:
                # Only use a selected earlier epoch from a finished clean training run.
                history = read(path.parent/"metrics.json")
                if history[-1]["epoch"] != epochs or not any(
                        row["epoch"] == state["epoch"] and
                        row["AP_3d"]["R40_moderate"]["mAP"] == state["best"] for row in history):
                    raise ValueError("Unverified clean validation selection")
            return path, state, mode
        except Exception as exc:
            print(f"PointPillars rejected {path} | {type(exc).__name__} {exc}")
    raise RuntimeError("No compatible completed clean PointPillars. See paths above or set PP_CKPT.")


def frozen_loader(name, work, detector, ids, src, config=None):
    """Use the selected clean weights and their original input preprocessing."""
    if name == "SVEFusion":
        spec = read(work/"selected_sve.json")
        if not spec:
            raise FileNotFoundError("No compatible clean SVEFusion selected")
        path = Path(spec["path"])
        if sha(path) != spec["sha256"]:
            raise ValueError("The selected SVEFusion checkpoint changed. Run discovery again.")
    def frozen(det, cfg, empty):
        if name == "PP_lidar":
            selected, state, mode = pointpillars_state(work, detector, ids, src,
                                                       cfg.OPTIMIZATION.NUM_EPOCHS, config)
        else:
            selected = path
            state = torch.load(path, map_location="cpu", weights_only=True)
            mode = check_state(path, state, name, ids, sha(src/"ids.json"), detector,
                               cfg.OPTIMIZATION.NUM_EPOCHS, allow_earlier=True)
            if any(spec[k] != v for k, v in mode.items()):
                raise ValueError("Selected SVEFusion metadata changed")
        print(f"Frozen {name} | {mode['format']} | clean epoch {mode['epoch']} | {selected}")
        model = det.trainer.training_model(cfg, empty, "fp32")
        model.load_state_dict(state["model"], strict=True)
        cls = legacy_dataset(det, mode) if mode["format"] == "legacy_centroids" else det.VoD
        return model, selected, cls
    return frozen


def evaluate(name, work, detector, ids, snapshot, n, h):
    src = dd.run_path(snapshot, n, h)
    dest = snapshot/"clean_detectors"
    folder = dd.run_path(dest/"detection", n, h)
    source = dd.validated(src, n, h, Path(os.environ["VOD"]))
    fixed(folder/"source.json", source)
    frozen = frozen_loader(name, work, detector, ids, src)
    # Keep outputs separate from both the original snapshot and the live R2 training.
    score(name, src, dest/"shared", [src], levels=(0, 4), raw_only_levels=(0,),
          score_dirs={src: folder}, include_dense_fixed=True, frozen=frozen)
    # Copy only matched L4DR score records, never the detector weights.
    original = dd.run_path(snapshot/"detection", n, h)
    if (original/"L4DR-4-repaired_fixed.json").exists() and read(original/"source.json") == source:
        for use_fixed in (False, True):
            dd.comparison(original, n, h, "L4DR", use_fixed=use_fixed)
        for key in ("0-raw", "4-raw", "4-repaired", "4-repaired_fixed"):
            file = "L4DR-"+key+".json"
            fixed(folder/file, read(original/file))
    dense_snapshot.table(dest, n, h)


def main():
    task = sys.argv[1]
    root, detector, vod, work = (Path(os.environ[k]) for k in ("ROOT", "DETECTOR", "VOD", "CLEAN_WORK"))
    ids = splits(vod)
    fixed(work/"ids.json", ids)
    if task == "find":
        explicit = os.environ.get("SVE_CKPT")
        paths = [Path(explicit)] if explicit else candidates(root, detector, Path.home(),
                   [Path(os.environ["SSD2"])/"Gianluca/SVEFusion"])
        epochs = yaml.safe_load((detector/"upstream/tools/cfgs/VoD_models/SVEFusion.yaml").read_text())[
            "OPTIMIZATION"]["NUM_EPOCHS"]
        match = find_sve(paths, ids, sha(work/"ids.json"), detector, epochs, bool(explicit))
        write(work/"selected_sve.json", match)
        if not match:
            print("No matching SVEFusion. Set SVE_CKPT to an explicit clean .pth if available.")
            return 3
        print("Selected", match["path"], "| epoch", match["epoch"], "|", match["format"])
    elif task == "train":
        scans = Scans(vod, {})  # A clean-only trainer never needs the fog archives.
        train_pp(work/"detectors", detector, ids, scans,
                 int(os.getenv("DETECTOR_WORKERS", "4")), int(os.getenv("DETECTOR_BATCH", "8")))
    elif task in ("PP_lidar", "SVEFusion"):
        n, h, epoch = map(int, sys.argv[2:5])
        if (n, h) not in dd.RUNS or epoch < 1:
            raise ValueError("Invalid reconstruction experiment")
        snapshot = root/"experiment_A_l4dr_L4_future16_v1/snapshots"/f"epoch{epoch}"
        evaluate(task, work, detector, ids, snapshot, n, h)
    else:
        raise ValueError(task)
    return 0


if __name__ == "__main__":
    sys.exit(main())
