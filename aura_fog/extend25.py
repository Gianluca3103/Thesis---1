import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path

import pyarrow as pa
from fzi_aura.download import (
    FZIAURADownloader, _atomic_json, _safe_extraction_destination, _safe_member_path,
)
from fzi_aura.availability import is_keyframe_sample
from huggingface_hub import hf_hub_download

revision = "fd107fea200e54a4c7c3d5c6abc03a9fa17f7b90"
layers = ["base_keyframes", "lidar_motion_compensated_keyframes", "radar_keyframes", "radar_nonkeyframes"]
lidars = ["aeva_front_center", "aeva_front_left", "aeva_front_right",
          "aeva_rear_center", "aeva_side_left", "aeva_side_right"]
radars = ["front_left", "front_right", "rear_center"]
quotas = {"train": 200, "val": 25, "test": 25}
codec = pa.Codec("zstd", compression_level=3)

def plan_scenes(chunks, scenes, excluded):
    blocks = {}
    for scene in scenes.itertuples(index=False):
        counts = json.loads(scene.dataset_scene_json)["counts"]
        if (scene.scene_id not in excluded
                and counts.get("boxes_3d_annotated_keyframes") == 40
                and counts.get("boxes_3d_nonempty_keyframes", 0) > 0
                and counts.get("radar_sensors") == 3
                and counts.get("poses", 0) > 0
                and counts["lidar_frames"]["motion_compensated"] > 11 * counts["poses"]):
            blocks.setdefault((scene.split, scene.scene_block), []).append(scene)

    costs = {
        key: group.size_bytes.sum() / len(blocks[key])
        for key, group in chunks[chunks.layer.isin(layers)].groupby(["split", "scene_block"])
        if key in blocks and set(group.layer) == set(layers) and group.status.eq("ready").all()
    }
    selected = []
    for split, quota in quotas.items():
        keys = sorted((key for key in costs if key[0] == split), key=lambda k: (costs[k], k[1]))
        rows = [row for key in keys for row in sorted(
            blocks[key], key=lambda r: hashlib.sha256(r.scene_id.encode()).hexdigest())]
        if len(rows) < quota:
            raise SystemExit(f"Only {len(rows)} eligible {split} scenes for {quota} requested.")
        selected.extend(rows[:quota])
    return selected

def extract(archive, root, folders):
    with tarfile.open(archive, "r|*", bufsize=1024**2) as bundle:
        for index, member in enumerate(bundle, 1):
            if index % 1000 == 0:
                print(f"  Scanned {index:,} archive entries")
            if member.isdir():
                continue
            path = _safe_member_path(member.name)
            p = path.parts
            compress = False
            if p[0] == "scenes":
                if len(p) < 3 or p[1] not in folders or p[2] in {"camera", "cameras"}:
                    continue
                if p[2] == "lidar":
                    if len(p) < 6 or p[3] != "motion_compensated" or p[4] not in lidars:
                        continue
                    compress = True
                    path = path.with_suffix(path.suffix + ".zst")
                elif p[2] == "radar" and (len(p) < 5 or p[3] not in radars):
                    continue
                if len(p) >= 5 and p[2:4] in {
                    ("labels", "semantic"), ("labels", "boxes_3d_sensor_frame")
                }:
                    if p[4] != "classes.json" and p[4] not in lidars:
                        continue

            if not member.isfile():
                raise OSError(f"Unexpected archive entry: {member.name}")
            dest = _safe_extraction_destination(root, path)
            if compress:
                # The earlier SSD2 download wrote ordinary PCD files.
                raw_dest = dest.with_suffix("")
                if raw_dest.is_file() and raw_dest.stat().st_size == member.size:
                    continue
                if dest.is_file() and dest.stat().st_size > 0:
                    continue
            elif dest.is_file() and dest.stat().st_size == member.size:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            part = dest.with_name(dest.name + ".part")
            if part.is_symlink():
                raise OSError(f"Unexpected symlink: {part}")
            with bundle.extractfile(member) as source, part.open("wb") as target:
                if compress:
                    target.write(codec.compress(source.read()))
                else:
                    shutil.copyfileobj(source, target, length=1024**2)
            part.replace(dest)

def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def inspect_scene(folder):
    requirements = {layer: set() for layer in layers}
    requirements["base_keyframes"].update(
        ("scene.json", "samples.jsonl", "calibration.json", "ego/poses.parquet",
         "labels/boxes_3d.jsonl", "labels/semantic/classes.json"))
    if not (folder / "samples.jsonl").is_file() or not (folder / "scene.json").is_file():
        return set(), (0, 0), (0, 0)
    if (folder / "samples.jsonl").stat().st_size == 0:
        return set(), (0, 0), (0, 0)
    requirements["base_keyframes"].update(
        path for path in load_json(folder / "scene.json")["paths"].values() if path)
    with (folder / "samples.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            sample = json.loads(line)
            keyframe = is_keyframe_sample(sample)
            radar_layer = "radar_keyframes" if keyframe else "radar_nonkeyframes"
            requirements[radar_layer].update(
                path for sensor, path in sample.get("radar", {}).items() if sensor in radars)
            if keyframe:
                requirements["lidar_motion_compensated_keyframes"].update(
                    path for sensor, path in sample.get("lidar", {}).get("motion_compensated", {}).items()
                    if sensor in lidars)
                for label in ("semantic_lidar", "boxes_3d_sensor_frame"):
                    requirements["base_keyframes"].update(
                        path for sensor, path in sample["labels"].get(label, {}).items() if sensor in lidars)

    # A path shared by a keyframe and a nonkeyframe is published in the keyframe layer.
    requirements["radar_nonkeyframes"] -= requirements["radar_keyframes"]
    complete = set()
    counts = {}
    for layer, paths in requirements.items():
        present = 0
        for relative in paths:
            path = folder / _safe_member_path(relative)
            if layer == "lidar_motion_compensated_keyframes" and (
                not path.is_file() or path.stat().st_size == 0
            ):
                path = path.with_suffix(path.suffix + ".zst")
            if path.is_file() and (layer == "base_keyframes" or path.stat().st_size > 0):
                present += 1
        counts[layer] = (present, len(paths))
        if present == len(paths):
            complete.add(layer)
    radar = tuple(a + b for a, b in zip(counts["radar_keyframes"], counts["radar_nonkeyframes"]))
    return complete, counts["lidar_motion_compensated_keyframes"], radar

def extend(root, chunks, scenes, excluded):
    state = root/".filtered-download"
    saved = state/"expanded25k.json"
    by_id = {row.scene_id: row for row in scenes.itertuples(index=False)}
    existing = [s["scene_id"] for s in load_json(root/"dataset.json")["scenes"]]
    if saved.exists():
        spec = load_json(saved)
        original, added = spec["original"], spec["added"]
        if spec["revision"] != revision or set(existing) not in (set(original),set(original+added)):
            raise ValueError("Dataset changed since expansion plan")
    else:
        original = existing
        if len(set(original)) != 375 or len(original) != 375:
            raise ValueError("Expected the existing 375-scene dataset")
        folders = {p.name for p in (root/"scenes").iterdir() if p.is_dir()}
        present = {s.scene_id for s in by_id.values() if Path(s.scene_path).name in folders}
        added = [r.scene_id for r in plan_scenes(chunks, scenes, excluded | set(original) | present)]
    ids = original + added
    if len(added)!=250 or len(original)!=375 or len(set(ids))!=625 or set(ids) & excluded:
        raise ValueError("Unexpected scene count, duplicate or excluded scene")
    rows = [by_id[i] for i in ids]
    if any(json.loads(r.dataset_scene_json)["counts"]["boxes_3d_annotated_keyframes"]!=40 for r in rows):
        raise ValueError("Expected 40 annotated keyframes per scene")
    if not saved.exists():
        _atomic_json(saved, dict(revision=revision, original=original, added=added))
    return rows


def run(root, dry):
    state = root / ".filtered-download"
    state.mkdir(exist_ok=True)
    cache = state / "archives25k"
    if load_json(root/"available_data.json").get("revision",revision)!=revision:
        raise ValueError("Unexpected AURA release")
    sdk = FZIAURADownloader(root, revision=revision)
    if not all((sdk.metadata_dir / name).is_file()
               for name in ("dataset.json", "chunks.parquet", "scene_blocks.parquet")):
        print("Downloading release manifests to SSD_2")
        sdk.fetch_metadata()
    chunks, scenes = sdk._release_tables()
    template = json.loads((sdk.metadata_dir / "dataset.json").read_text(encoding="utf-8"))
    excluded = {item["scene_id"] for item in template["consumer_excluded_scenes"]}
    picked = extend(root, chunks, scenes, excluded)
    ids = [row.scene_id for row in picked]
    selection = sdk.select(layers=layers, scene_ids=ids, available_chunk_paths=chunks.chunk_path)
    archives = chunks[chunks.chunk_path.isin(selection.chunk_paths)].sort_values(
        ["split", "scene_block", "layer", "part_index"])
    scene_paths = {row.scene_id: root / _safe_member_path(row.scene_path) for row in picked}
    retained = {"lidar": lidars, "radar": radars, "lidar_storage": "zstd-pcd-v1"}
    config = dict(retained, revision=revision, layers=layers, scenes=ids)
    pin = state / "selection.json"
    if dry:
        new = sdk.select(layers=layers, scene_ids=ids[375:], available_chunk_paths=chunks.chunk_path)
        print(f"375 existing + 250 new scenes. New archives {new.size_bytes/1e9:.2f} GB transfer before reuse.")
        print("No scans downloaded or deleted.")
        return
    print(f"{40 * len(picked):,} annotated keyframes | {len(archives)} archives | "
          f"{selection.size_bytes / 1e9:.2f} GB for a fresh download")
    print("Checking existing Aeva scans, radar sweeps and metadata on SSD_2")
    inventory = {scene_id: inspect_scene(folder) for scene_id, folder in scene_paths.items()}
    a_have, a_total = (sum(x) for x in zip(*(item[1] for item in inventory.values())))
    r_have, r_total = (sum(x) for x in zip(*(item[2] for item in inventory.values())))
    print(f"Already present: {a_have:,}/{a_total:,} indexed Aeva scans, "
          f"{r_have:,}/{r_total:,} indexed radar sweeps")
    print(f"Scene metadata complete: {sum('base_keyframes' in v[0] for v in inventory.values())}/{len(ids)}")

    by_block = {}
    for scene in picked:
        by_block.setdefault((scene.split, scene.scene_block), []).append(scene)

    for i, row in enumerate(archives.itertuples(index=False), 1):
        covered = [
            scene.scene_id for scene in by_block[(row.split, row.scene_block)]
            if row.first_scene_ordinal <= scene.scene_ordinal <= row.last_scene_ordinal
        ]
        missing = [scene_id for scene_id in covered if row.layer not in inventory[scene_id][0]]
        if not missing:
            continue
        archive = cache / _safe_member_path(row.chunk_path)
        done = state / f"extend25-{row.sha256}.done"
        if done.is_file():
            archive.unlink(missing_ok=True)
            continue
        if shutil.disk_usage(root).free < row.size_bytes+12*2**30:
            raise SystemExit("Low space on SSD2. Free space and rerun.")
        if not archive.is_file() or archive.stat().st_size != row.size_bytes:
            print(f"[{i}/{len(archives)}] Downloading {archive.name} to SSD_2")
            archive = Path(hf_hub_download(
                sdk.repo_id, filename=row.chunk_path, repo_type="dataset", revision=revision,
                local_dir=cache, force_download=archive.is_file(),
            ))
        with archive.open("rb") as stream:
            digest = hashlib.sha256()
            for piece in iter(lambda: stream.read(8<<20), b""):
                digest.update(piece)
        if digest.hexdigest()!=row.sha256:
            archive.unlink()
            raise ValueError("Archive verification failed. Resume to retry.")
        print(f"[{i}/{len(archives)}] Extracting selected Aeva, radar and metadata")
        extract(archive, root, {scene_paths[scene_id].name for scene_id in missing})
        done.touch()
        archive.unlink()
        for scene_id in missing:
            inventory[scene_id] = inspect_scene(scene_paths[scene_id])

    incomplete = {scene_id: sorted(set(layers) - record[0]) for scene_id, record in inventory.items()
                  if set(layers) != record[0]}
    if incomplete:
        # A marker tracks this attempt only; clear markers for affected archive ranges
        # so a later repair can scan those archives again.
        for row in archives.itertuples(index=False):
            if any(row.layer in incomplete.get(scene.scene_id, ())
                   and row.first_scene_ordinal <= scene.scene_ordinal <= row.last_scene_ordinal
                   for scene in by_block[(row.split, row.scene_block)]):
                (state / f"extend25-{row.sha256}.done").unlink(missing_ok=True)
        examples = ", ".join(f"{key} ({', '.join(value)})" for key, value in list(incomplete.items())[:5])
        raise SystemExit(f"{len(incomplete)} scenes still incomplete: {examples}")

    for name in ("dataset.json","available_data.json","retained_sensors.json",".filtered-download/selection.json"):
        src = root/name
        dst = state/("original-"+src.name)
        if src.is_file() and not dst.exists():
            shutil.copyfile(src,dst)
    sdk.materialize_metadata(selection)
    _atomic_json(root / "retained_sensors.json", retained)
    _atomic_json(pin, config)

    print(f"Finished: {root}")


if __name__ == "__main__":
    import fcntl
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--plan",action="store_true")
    args = parser.parse_args()
    with (args.root/".download.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.root.resolve(),args.plan)
