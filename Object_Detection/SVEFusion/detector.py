"""Use the upstream SVEFusion model with a shared VoD dataset adapter."""

import argparse
import contextlib
from copy import deepcopy
from pathlib import Path
import pickle
import subprocess

from easydict import EasyDict
import numpy as np
import yaml

from common import CLASSES, INTEGRATION, MODES, SPLITS, UPSTREAM, atomic, read_cloud, read_json
from pcdet.config import cfg_from_yaml_file
from pcdet.datasets.vod.vod_dataset import VodDataset


class ThesisVoD(VodDataset):
    """Keep upstream calibration, FoV, joint augmentation, and internal voxelization."""

    def get_pc(self, idx):
        cfg = self.dataset_cfg
        lidar = read_cloud(Path(cfg.LIDAR_POINTS_ROOT) / (idx + ".bin"), 4)
        lidar[:, 3] = 0.0
        radar = read_cloud(Path(cfg.RADAR_POINTS_ROOT) / (idx + ".bin"), 7)
        # Preserve XYZ and time. Only fit the official three normalized channels.
        radar[:, 3:6] = (radar[:, 3:6] - cfg.RADAR_TRAIN_MEAN) / cfg.RADAR_TRAIN_STD
        return lidar, radar


def baseline(sve):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(sve), *args], text=True).strip()
    if git("rev-parse", "HEAD") != INTEGRATION or git("merge-base", "HEAD", UPSTREAM) != UPSTREAM:
        raise ValueError(f"SVEFusion sources must match the pinned integration {INTEGRATION}")
    changes = git("status", "--porcelain", "--untracked-files=no", "--",
                  "pcdet", "tools", ":(exclude)pcdet/version.py",
                  ":(exclude,glob)**/__pycache__/*.pyc",
                  ":(exclude)pcdet/ops/iou3d_nms/iou3d_nms_cuda.cpython-38-x86_64-linux-gnu.so")
    if changes:
        raise ValueError(f"SVEFusion tracked source files are modified:\n{changes}")
    version = (sve / "pcdet/version.py").read_text().strip()
    # Upstream setup.py writes this tracked file while building the CUDA extensions.
    if version not in (git("show", "HEAD:pcdet/version.py"), f'__version__ = "0.6.0+{INTEGRATION[:7]}"'):
        raise ValueError("SVEFusion pcdet/version.py does not match the pinned build")
    return yaml.safe_load((sve / "tools/cfgs/VoD_models/SVEFusion.yaml").read_text())


def model_config(sve, root, condition, split="val"):
    cfg = baseline(sve)
    if condition not in (*MODES, "clean_raw"):
        raise ValueError(f"Unknown input mode: {condition}")
    manifest = read_json(root / "dataset.json")
    data = cfg["DATA_CONFIG"]
    data["_BASE_CONFIG_"] = str(sve / "tools/cfgs/dataset_configs/Vod_fusion.yaml")
    data.update(
        DATA_PATH=str(root), LIDAR_POINTS_ROOT=str(root / (
            "clean_raw" if condition == "clean_raw" else f"lidar/{condition}")),
        RADAR_POINTS_ROOT=str(root / "radar_5f"), LIDAR_CALIB_ROOT=str(root / "lidar_calib"),
        RADAR_CALIB_ROOT=str(root / "radar_calib"),
        DATA_SPLIT={"train": "train", "test": split},
        INFO_PATH={"train": ["vod_infos_train.pkl"], "test": [f"vod_infos_{split}.pkl"]},
        RADAR_TRAIN_MEAN=manifest["radar_train_mean"], RADAR_TRAIN_STD=manifest["radar_train_std"],
    )
    data["DATA_AUGMENTOR"]["DISABLE_AUG_LIST"] = ["placeholder", "gt_sampling"]
    return cfg


def config_file(sve, root, condition, split):
    cfg = model_config(sve, root, condition, split)
    path = root / "configs" / f"{condition}_{split}.yaml"
    atomic(path, lambda stream: stream.write(yaml.safe_dump(cfg, sort_keys=False).encode()))
    return path


def make_dataset(path, training=False, limit=None):
    cfg = cfg_from_yaml_file(path, EasyDict())
    dataset = ThesisVoD(deepcopy(cfg.DATA_CONFIG), list(CLASSES), training=training)
    if limit is not None:
        if training:
            samples = [info for info in dataset.vod_infos
                       if set(info["annos"]["name"]) & set(CLASSES)]
            dataset.vod_infos = samples[:limit]
        else:
            dataset.vod_infos = dataset.vod_infos[:limit]
    return cfg, dataset


def prepare_infos(sve, root, workers):
    manifest = read_json(root / "dataset.json")
    _, dataset = make_dataset(config_file(sve, root, "clean", "val"))
    for split in SPLITS:
        dataset.set_split(split)
        ids = manifest["splits"][split]
        labels_exist = [(dataset.root_split_path / "label_2" / f"{fid}.txt").is_file() for fid in ids]
        if not all(labels_exist) and (split != "test" or any(labels_exist)):
            raise FileNotFoundError(f"Incomplete VoD labels for {split}")
        if all(labels_exist):
            nonempty = [fid for fid in ids if (
                dataset.root_split_path / "label_2" / f"{fid}.txt").read_text().strip()]
        else:
            nonempty = []
        labelled_ids = set(nonempty)
        empty_ids = [fid for fid in ids if fid not in labelled_ids]
        with (root / "infos.log").open("a", encoding="utf-8") as log, contextlib.redirect_stdout(log):
            infos = dataset.get_infos(workers, True, False, nonempty) if nonempty else []
            if empty_ids:
                empty = dataset.get_infos(workers, False, False, empty_ids)
                if all(labels_exist):
                    for row in empty:
                        row["annos"] = empty_annotations()
                infos.extend(empty)
        by_frame = {info["point_cloud"]["lidar_idx"]: info for info in infos}
        if len(infos) != len(ids) or set(by_frame) != set(ids):
            raise ValueError(f"{split} info frame IDs differ from the prepared dataset")
        atomic(root / f"vod_infos_{split}.pkl",
               lambda stream: pickle.dump([by_frame[fid] for fid in ids], stream))
        print(f"{split}: {len(ids)} matched frames, labels available={all(labels_exist)}", flush=True)
    for mode in (*MODES, "clean_raw"):
        for split in ("val", "test"):
            config_file(sve, root, mode, split)


def empty_annotations():
    return {"name": np.empty(0, dtype=str), "bbox": np.empty((0, 4)),
            "location": np.empty((0, 3)), "dimensions": np.empty((0, 3)),
            "gt_boxes_lidar": np.empty((0, 7)),
            **{key: np.empty(0) for key in
               ("truncated", "occluded", "alpha", "rotation_y", "score", "difficulty", "index")}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sve", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    prepare_infos(args.sve.resolve(), args.data.resolve(), args.workers)
