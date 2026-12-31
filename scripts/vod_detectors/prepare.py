"""Build clean VoD metadata and a train-only sampler database outside the dataset."""
from pathlib import Path
import contextlib
import hashlib
import json
import pickle
import sys

from configure import CLASSES


def normalize(text):
    # Same mapping and ordering as scripts.prepare_stage2_svefusion.
    rows, ignored = [], []
    for line in text.splitlines():
        fields = line.split()
        if not fields:
            continue
        if len(fields) < 15:
            raise ValueError(f"Bad label: {line}")
        if fields[0] == "bicycle":
            fields[0] = "Cyclist"
        if fields[0] not in CLASSES:
            fields[0] = "DontCare"
        (ignored if fields[0] == "DontCare" else rows).append(" ".join(fields[:15]))
    if not rows and not ignored:
        raise ValueError("Empty label file")
    return "\n".join(rows + ignored) + "\n"


def splits(lidar):
    result = {}
    seen = set()
    for name, count in (("train", 5139), ("val", 1296)):
        ids = (lidar / "ImageSets" / f"{name}.txt").read_text().split()
        if len(ids) != count or len(set(ids)) != count or seen.intersection(ids):
            raise ValueError(f"Expected {count} unique, disjoint {name} IDs")
        if not all(i.isdigit() for i in ids):
            raise ValueError("Non-numeric VoD ID")
        result[name] = ids
        seen.update(ids)
    return result


def write_once(path, text):
    if path.exists():
        if path.read_text() != text:
            raise ValueError(f"Existing file differs: {path}. Use a fresh WORK directory.")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def layout(lidar, root):
    ids = splits(lidar)
    training = root / "training"
    training.mkdir(parents=True, exist_ok=True)
    for name in ("velodyne", "image_2", "calib"):
        source, target = lidar / "training" / name, training / name
        if not source.is_dir():
            raise FileNotFoundError(source)
        if not target.is_symlink() and not target.exists():
            target.symlink_to(source, target_is_directory=True)
        if target.resolve() != source.resolve():
            raise ValueError(f"Unexpected data source: {target}")
    fingerprint = hashlib.sha256(str(lidar).encode())
    for name, frames in ids.items():
        write_once(root / "ImageSets" / f"{name}.txt", "\n".join(frames) + "\n")
        for frame in frames:
            scan = training / "velodyne" / f"{frame}.bin"
            size = scan.stat().st_size
            if not size or size % 16:
                raise ValueError(f"Invalid XYZI scan: {scan}")
            filename = frame + ".txt"
            labels = normalize((lidar / "training/label_2" / filename).read_text())
            write_once(training / "label_2" / filename, labels)
            fingerprint.update(f"{name}/{frame}/{size}/{labels}".encode())
            fingerprint.update((training / "calib" / filename).read_bytes())
        print(f"Checked {len(frames)} clean {name} frames")
    return ids, fingerprint.hexdigest()


def prepare(public, work):
    from easydict import EasyDict
    import yaml
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset

    root = work / "data/vod"
    ids, fingerprint = layout(public / "lidar", root)
    marker = root / "ready.json"
    if marker.is_file():
        if json.loads(marker.read_text())["fingerprint"] != fingerprint:
            raise ValueError("VoD data changed. Choose a new WORK.")
        for item in ("kitti_infos_train.pkl", "kitti_infos_val.pkl", "kitti_dbinfos_train.pkl", "gt_database"):
            if not (root / item).exists():
                raise FileNotFoundError(root / item)
        print("Reusing verified split metadata")
        return
    config = EasyDict(yaml.safe_load(Path("pointpillars.yaml").read_text())["DATA_CONFIG"])
    # Do not import partially written pickles after an interrupted preparation.
    config.INFO_PATH = {"train": [], "test": []}
    ds = KittiDataset(config, CLASSES, training=False, root_path=root)
    with (work / "prepare.log").open("w") as log:
        for name, frames in ids.items():
            ds.set_split(name)
            with contextlib.redirect_stdout(log):
                infos = ds.get_infos(num_workers=4, has_label=True, count_inside_pts=False)
            if [x["point_cloud"]["lidar_idx"] for x in infos] != frames:
                raise ValueError(f"Wrong order for {name}")
            with (root / f"kitti_infos_{name}.pkl").open("wb") as stream:
                pickle.dump(infos, stream)
            print(f"Prepared {len(infos)} {name} entries")
        ds.set_split("train")
        print("Building the clean training object database")
        with contextlib.redirect_stdout(log):
            ds.create_groundtruth_database(root / "kitti_infos_train.pkl", used_classes=CLASSES)
    with (root / "kitti_dbinfos_train.pkl").open("rb") as stream:
        database = pickle.load(stream)
    train = set(ids["train"])
    for c in CLASSES:
        if not database.get(c) or any(row["image_idx"] not in train for row in database[c]):
            raise ValueError(f"Invalid training database for {c}")
    summary = dict(source=str(public), fingerprint=fingerprint,
                   frames={s: len(v) for s, v in ids.items()},
                   training_objects={c: len(database[c]) for c in CLASSES})
    marker.write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
