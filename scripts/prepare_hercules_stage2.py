"""Export session-disjoint HeRCULES pairs for the existing Stage II readers."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import shutil

import numpy as np
from tqdm import tqdm

from Fault_Localization_Model.hercules_dataset import (
    HerculesSynchronizationError,
    _sensor_extrinsics,
    _source_pose,
    load_continental,
    load_hercules_lidar,
    poses,
    radar_paths,
    unique_file,
)
from Fault_Localization_Model.hercules_tracking import compensate_doppler
from Fault_Localization_Model.vod_dataset.lossless_rows import MAGIC, decode_rows, encode_rows
from Fault_Localization_Model.vod_dataset.aeva_reference import AEVA_MAGIC, encode_aeva_reference
from Fault_Localization_Model.vod_dataset.vod_io import load_vod_lidar


HOLDOUT = {
    "Library02_Night": "val",
    "Mountain03_Day": "val",
    "ParkingLot03_Night": "test",
    "SportsComplex03_Day": "test",
}
SPLITS = ("train", "val", "test")
SESSION_PATTERN = re.compile(r"(?P<scenario>[A-Za-z]+)\d+_[A-Za-z]+")
SWEEPS = 20
MAX_NEWEST_AGE_NS = 75_000_000
MAX_SWEEP_GAP_NS = 125_000_000
MAX_HISTORY_NS = 1_200_000_000
MAX_POSE_GAP_S = 0.2
COMPATIBLE_ADAPTER_HASHES = {
    # LF (GitHub/Linux) and CRLF (Windows archives) for supported exporters.
    # Their frame IDs, sensor transforms and sweep policy are compatible.
    "59558780315e055c0bd72447952ad3c92a114ce001d162df37df7fa9c795f449",
    "64f80507a4a76a01d12950c9ac663b1e7ace62464eb422bafbab53140d1743bf",
    "8b3aa3d83e7a41afb75aad19319ad598b976679cce95a4a32085c20ef110ac81",
    "56c2d95a87ca1ddbce9bc09aad5d3ea6bfd9f1043ea484b1f1ee5aa06460f9a5",
    "8141fe2b992043607da15d15df2659c3bd0d7c10aba8df49597160e0cb95d8ec",
    "5d04ed995a7141a6d5f45c68d33df208c205bfa8990b19f6ffce1c99178ad08b",
    "884d1537212b2fa477df63c5aef92e1fba3bcaf5c40bc2d7ce090c38f740b48d",
    "689b72c37c941aeb30f797b77195b4f182f1b998f22c82144497a8ad8e4cefdd",
    "85d7e55fd02f2e0e5a13e7db62c9aae8e52b3b31174f1602403f0ab96e00dc31",
    "00d84a8be003d1cf5ad07586d27c071382e90b00db5b264682c779b170a6d322",
    "286b092482b0680aacb53caa05aca1b0732739c8b5e8083c225a674cf773f8fa",
    "88f35e177f2aca32e8346b63232171a9160a63eaae6d76feac998b979dd285ae",
    "693f54e4ba8ba1222898147af1c3c95a728954410d34075fa8322f9a9e9d94a5",
    "d5609bd1ec64d292f2e47b22a425946b495a361f018e4141b337f89b257a7626",
    "506753ce24806e1b160b7eb693fa5b4c167043943ba81ca4bad4cb4e08a42227",
}


class MissingAevaScans(FileNotFoundError):
    """A recording has no extracted timestamped Aeva input."""


def discover_sessions(raw):
    sessions = {
        path.name: SESSION_PATTERN.fullmatch(path.name)["scenario"]
        for path in sorted(raw.iterdir())
        if path.is_dir() and SESSION_PATTERN.fullmatch(path.name)
    }
    if HOLDOUT.keys() - sessions.keys():
        raise ValueError(f"Missing held-out recordings: {sorted(HOLDOUT.keys() - sessions.keys())}")
    training_scenarios = {scenario for name, scenario in sessions.items() if name not in HOLDOUT}
    for name in HOLDOUT:
        if sessions[name] not in training_scenarios:
            raise ValueError(f"No training recording for {name} ({sessions[name]})")
    return {name: HOLDOUT.get(name, "train") for name in sessions}


def check_exclusions(sessions, excluded):
    invalid = sorted(name for name in excluded if sessions.get(name) != "train")
    if invalid:
        raise ValueError(f"Only known training recordings can be excluded: {invalid}")
    training_scenarios = {SESSION_PATTERN.fullmatch(name)["scenario"]
                          for name, split in sessions.items()
                          if split == "train" and name not in excluded}
    for name in HOLDOUT:
        if SESSION_PATTERN.fullmatch(name)["scenario"] not in training_scenarios:
            raise ValueError(f"Exclusions removed all training recordings for {name}")


def timestamp_binaries(paths):
    return [path for path in paths
            if path.suffix.casefold() == ".bin" and path.stem.isascii()
            and path.stem.isdecimal() and path.is_file()]


def aeva_scans(session):
    def fail_walk(error):
        raise error

    canonical = session / "LiDAR" / "Aeva"
    scans = timestamp_binaries(canonical.iterdir()) if canonical.is_dir() else []
    if not scans:
        named_aeva, lidar_only, archives = [], [], []
        for directory, _, filenames in os.walk(session, onerror=fail_walk, followlinks=False):
            folder = Path(directory)
            parts = folder.relative_to(session).parts
            tokens = [set(re.findall(r"[a-z0-9]+", part.casefold())) for part in parts]
            is_aeva = any("aeva" in words for words in tokens)
            is_lidar = any("lidar" in words for words in tokens)
            if is_aeva or is_lidar:
                found = timestamp_binaries(folder / name for name in filenames)
                (named_aeva if is_aeva else lidar_only).extend(found)
            archives.extend(folder / name for name in filenames
                            if re.search(r"aeva|lidar", name, re.I)
                            and name.casefold().endswith((".zip", ".7z", ".tar", ".tar.gz")))
        scans = named_aeva or lidar_only
        if not scans:
            archives = ", ".join(str(path.relative_to(session)) for path in archives[:4])
            hint = f" Extract the LiDAR archive in this recording: {archives}." if archives else ""
            raise MissingAevaScans(
                f"No timestamp-named Aeva .bin files in a LiDAR/Aeva folder under {session}.{hint}")
        if len({path.parent for path in scans}) > 1:
            folders = sorted({str(path.parent.relative_to(session)) for path in scans})
            raise ValueError(f"Multiple Aeva point-cloud folders in {session}: {folders}")
    scans.sort(key=lambda path: int(path.stem))
    if len({int(path.stem) for path in scans}) != len(scans):
        raise ValueError(f"Duplicate Aeva timestamps in {session}")
    return scans


def session_inputs(session, sweeps=SWEEPS):
    lidar = aeva_scans(session)
    radar_times, radar = radar_paths(str(session))
    if len(radar) < sweeps:
        raise ValueError(f"Fewer than {sweeps} Continental sweeps in {session}")
    lidar_gt = unique_file(session, "Aeva_gt.txt")
    radar_gt = unique_file(session, "Continental_gt.txt")
    for path in (lidar_gt, radar_gt):
        poses(str(path))
    imu_extrinsic = unique_file(session, "IMU_LiDAR.txt")
    radar_extrinsic = unique_file(session, "Continental_LiDAR.txt")
    imu_from_lidar, lidar_from_radar = _sensor_extrinsics(str(imu_extrinsic), str(radar_extrinsic))
    return (lidar, radar, np.asarray(radar_times), lidar_gt, radar_gt, imu_from_lidar, lidar_from_radar)


def exclude_missing_aeva(raw, output, sessions, excluded):
    for name, split in sessions.items():
        if name in excluded or (output / "recordings" / f"{name}.json").is_file():
            continue
        try:
            aeva_scans(raw / name)
        except MissingAevaScans as error:
            if split != "train":
                raise MissingAevaScans(f"Held-out {split} recording {name} has no usable Aeva data: {error}") from error
            print(f"Skipping {name}: {error}", flush=True)
            excluded.add(name)
    check_exclusions(sessions, excluded)


def write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    write_atomic(path, (json.dumps(value, indent=2) + "\n").encode())


def compact_existing_file(path):
    with path.open("rb") as stream:
        prefix = stream.read(len(MAGIC))
        if prefix == MAGIC:
            return 0
        raw = prefix + stream.read()
    encoded = encode_rows(raw)
    if encoded is raw:
        return 0
    if decode_rows(encoded) != raw:
        raise ValueError(f"Lossless compression round trip failed for {path}")
    write_atomic(path, encoded)
    return len(raw) - len(encoded)


def radar_variant(sweeps):
    return f"radar_{sweeps}frames_verified_doppler_radial"


def compact_existing_pairs(target, pool, sweeps):
    paths = sorted((target / radar_variant(sweeps) / "training" / "velodyne").glob("*.bin"))
    if not paths:
        return
    saved = sum(tqdm(pool.map(compact_existing_file, paths, chunksize=16), total=len(paths),
                     desc="Compress existing radar pairs", unit="file"))
    print(f"Existing radar compression reclaimed {saved / 2**30:.2f} GiB", flush=True)


def reference_existing_lidar(task):
    session, _split, ordinal, target, *_ = task
    directory = target / "lidar" / "training" / "velodyne"
    saved = 0
    if not directory.is_dir():
        return saved
    for index, source in enumerate(aeva_scans(session)):
        cached = directory / f"{ordinal * 1_000_000 + index:09d}.bin"
        if not cached.is_file():
            continue
        with cached.open("rb") as stream:
            if stream.read(len(AEVA_MAGIC)) == AEVA_MAGIC:
                continue
        reference = encode_aeva_reference(source)
        if cached.stat().st_size <= len(reference):
            continue
        if load_vod_lidar(cached).tobytes() != load_hercules_lidar(source).tobytes():
            raise ValueError(f"Cached LiDAR differs from the original Aeva scan: {cached} ({source})")
        previous_size = cached.stat().st_size
        write_atomic(cached, reference)
        saved += previous_size - len(reference)
    return saved


def calibration(transform):
    terms = " ".join(f"{value:.16g}" for value in transform[:3].flat)
    return f"Tr_velo_to_cam: {terms}\n".encode()


def window(times, timestamp, *, sweeps=SWEEPS):
    if sweeps < 1:
        raise ValueError("Radar sweep count must be positive")
    end = int(np.searchsorted(times, timestamp, side="right"))
    if end < sweeps:
        raise HerculesSynchronizationError(f"Fewer than {sweeps} causal sweeps")
    selected = times[end - sweeps:end]
    if timestamp - selected[-1] > MAX_NEWEST_AGE_NS:
        raise HerculesSynchronizationError("Newest radar sweep is older than 75 ms")
    history_limit = MAX_HISTORY_NS * max(sweeps, SWEEPS) // SWEEPS
    if timestamp - selected[0] > history_limit or np.any(np.diff(selected) > MAX_SWEEP_GAP_NS):
        raise HerculesSynchronizationError(f"Radar history spans a gap or exceeds {history_limit / 1e9:g} s")
    return range(end - sweeps, end)


@lru_cache(maxsize=256)
def source_scan(path, gt, sensor_rotation, sign):
    pose, velocity = _source_pose(str(gt), int(path.stem), MAX_POSE_GAP_S)
    world_from_radar = pose.copy()
    world_from_radar[:3, :3] = pose[:3, :3] @ np.asarray(sensor_rotation).reshape(3, 3)
    native = load_continental(path)
    native = native[np.isfinite(native).all(axis=1) & (native[:, 4] > 0)]
    compensated, resolved_sign, _ = compensate_doppler(
        native, world_from_radar[:3, :3].T @ velocity, sign)
    return native, compensated, resolved_sign, world_from_radar


def stacked_radar(timestamp, radar, times, lidar_gt, radar_gt, imu_from_lidar, lidar_from_radar, sign,
                  *, sweeps=SWEEPS):
    selected = window(times, timestamp, sweeps=sweeps)
    lidar_pose, _ = _source_pose(str(lidar_gt), timestamp, MAX_POSE_GAP_S)
    world_from_lidar = lidar_pose.copy()
    world_from_lidar[:3, :3] = lidar_pose[:3, :3] @ imu_from_lidar[:3, :3]
    current_radar_from_world = np.linalg.inv(world_from_lidar @ lidar_from_radar)
    sensor_rotation = tuple((imu_from_lidar @ lidar_from_radar)[:3, :3].flat)
    scans = []
    for relative_index, index in enumerate(selected, start=1 - sweeps):
        native, compensated, resolved_sign, world_from_radar = source_scan(
            radar[index], radar_gt, sensor_rotation, sign)
        xyz = native[:, :3].astype(np.float64)
        if relative_index < 0:
            xy = xyz[:, :2]
            planar_range = np.linalg.norm(xy, axis=1)
            unit = np.divide(xy, planar_range[:, None], out=np.zeros_like(xy),
                             where=planar_range[:, None] > 1e-6)
            elapsed = (timestamp - int(times[index])) / 1e9
            xy += unit * (compensated * elapsed)[:, None]
        transform = current_radar_from_world @ world_from_radar
        xyz = xyz @ transform[:3, :3].T + transform[:3, 3]
        scans.append(np.column_stack((xyz, native[:, 5], native[:, 3] * resolved_sign,
                                      compensated, np.full(len(native), relative_index))))
    stack = np.concatenate(scans).astype("<f4")
    if not len(stack):
        raise HerculesSynchronizationError("Radar history contains no finite returns")
    return stack


def convert_session(task):
    session, split, ordinal, target, limit, sign, reserve, sweeps = task
    receipt = target / "recordings" / f"{session.name}.json"
    lidar_root = target / "lidar" / "training"
    radar_root = target / radar_variant(sweeps) / "training"
    if receipt.is_file():
        report = json.loads(receipt.read_text())
        if all((root / modality / f"{frame}{extension}").is_file()
               for frame, _stamp in report["frames"] for root in (lidar_root, radar_root)
               for modality, extension in (("velodyne", ".bin"), ("calib", ".txt"))):
            return report
    lidar, *radar_input = session_inputs(session, sweeps)
    if len(lidar) >= 1_000_000:
        raise ValueError(f"Recording too long for numeric frame IDs: {session}")
    frames, skipped = [], []
    for index, path in enumerate(lidar):
        if limit is not None and len(frames) >= limit:
            break
        timestamp = int(path.stem)
        frame_id = f"{ordinal * 1_000_000 + index:09d}"
        lidar_bin = lidar_root / "velodyne" / f"{frame_id}.bin"
        radar_bin = radar_root / "velodyne" / f"{frame_id}.bin"
        lidar_calib = lidar_root / "calib" / f"{frame_id}.txt"
        radar_calib = radar_root / "calib" / f"{frame_id}.txt"
        if all(output.is_file() for output in (lidar_bin, radar_bin, lidar_calib, radar_calib)):
            frames.append([frame_id, timestamp])
            continue
        try:
            radar = stacked_radar(timestamp, *radar_input, sign, sweeps=sweeps)
        except HerculesSynchronizationError as error:
            skipped.append([timestamp, str(error)])
            continue
        clean = load_hercules_lidar(path).astype("<f4", copy=False)
        if not len(clean):
            raise ValueError(f"No finite LiDAR returns in {path}")
        if len(frames) % 32 == 0 and shutil.disk_usage(target).free < reserve:
            raise OSError(f"Free-space reserve reached in {target}")
        write_atomic(lidar_bin, encode_aeva_reference(path))
        write_atomic(radar_bin, encode_rows(radar.tobytes()))
        # A common compatibility frame at the Aeva origin. The VoD reader
        # recovers this measured transform and uses it for the radar FOV crop.
        write_atomic(lidar_calib, calibration(np.eye(4)))
        write_atomic(radar_calib, calibration(radar_input[-1]))
        frames.append([frame_id, timestamp])
        if len(frames) == 1 or len(frames) % 250 == 0:
            print(f"{session.name}: {len(frames)} converted, {len(skipped)} skipped", flush=True)
    if not frames:
        raise ValueError(f"No usable pairs in {session}. First rejections: {skipped[:5]}")
    report = {"recording": session.name, "split": split, "frames": frames, "skipped": skipped}
    write_json(receipt, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--radar-sweeps", type=int, choices=(20, 40), default=SWEEPS)
    parser.add_argument("--limit-per-recording", type=int)
    parser.add_argument("--doppler-sign", choices=("auto", "1", "-1"), default="auto")
    parser.add_argument("--minimum-free-gib", type=float, default=15)
    parser.add_argument("--exclude-training-recording", action="append", default=[],
                        help="Omit a named training recording with unavailable inputs; holdouts are protected")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or (args.limit_per_recording is not None and args.limit_per_recording < 1):
        parser.error("Workers and the optional per-recording sample limit must be positive")
    raw, output = args.raw.resolve(), args.output.resolve()
    if output == raw or raw in output.parents:
        parser.error("Output must be outside the raw dataset")
    sessions = discover_sessions(raw)
    plan_path = output / "dataset_plan.json"
    existing = json.loads(plan_path.read_text()) if plan_path.is_file() else None
    old_excluded = set(existing.get("excluded_training_recordings", [])) if existing else set()
    excluded = old_excluded | set(args.exclude_training_recording)
    check_exclusions(sessions, excluded)
    exclude_missing_aeva(raw, output, sessions, excluded)
    for name in sorted(excluded):
        print(f"Excluding training recording: {name}", flush=True)
    if args.plan_only:
        for name, split in sessions.items():
            if name in excluded:
                continue
            lidar, radar, *_ = session_inputs(raw / name, args.radar_sweeps)
            print(f"{split:5} {name:26} LiDAR {len(lidar):7,}  radar {len(radar):7,}")
        return
    output.mkdir(parents=True, exist_ok=True)
    plan = {"dataset": str(raw), "sessions": sessions, "sweeps": args.radar_sweeps,
            "limit_per_recording": args.limit_per_recording, "doppler_sign": args.doppler_sign,
            "adapter_sha256": hashlib.sha256(
                Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()}
    if excluded:
        plan["excluded_training_recordings"] = sorted(excluded)
    if existing is not None:
        if existing.get("sweeps") == SWEEPS and existing.get("adapter_sha256") in COMPATIBLE_ADAPTER_HASHES:
            existing["adapter_sha256"] = plan["adapter_sha256"]
        if (old_excluded < excluded
                and not (output / "lidar" / "ImageSets" / "train.txt").exists()):
            existing["excluded_training_recordings"] = plan["excluded_training_recordings"]
        if existing != plan:
            changed = sorted(key for key in existing.keys() | plan.keys()
                             if existing.get(key) != plan.get(key))
            raise ValueError(f"Dataset plan differs in {', '.join(changed)}. "
                             f"Check the saved settings in {plan_path}.")
    write_json(plan_path, plan)
    tasks = [(raw / name, split, index, output, args.limit_per_recording, args.doppler_sign,
              args.minimum_free_gib * 2**30, args.radar_sweeps)
             for index, (name, split) in enumerate(sessions.items(), start=1)
             if name not in excluded]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        recovered = sum(tqdm(pool.map(reference_existing_lidar, tasks), total=len(tasks),
                             desc="Reference original Aeva scans", unit="recording"))
        print(f"Aeva references reclaimed {recovered / 2**30:.2f} GiB", flush=True)
        compact_existing_pairs(output, pool, args.radar_sweeps)
        reports = list(tqdm(pool.map(convert_session, tasks), total=len(tasks), unit="recording",
                            desc=f"HeRCULES {args.radar_sweeps}-sweep pairs"))
    ids = {split: [frame for report in reports if report["split"] == split
                   for frame, _stamp in report["frames"]] for split in SPLITS}
    ids["train_val"] = ids["train"] + ids["val"]
    ids["full"] = ids["train_val"] + ids["test"]
    for split, frames in ids.items():
        write_atomic(output / "lidar" / "ImageSets" / f"{split}.txt",
                     ("\n".join(frames) + "\n").encode())
    for split in SPLITS:
        recordings = [report for report in reports if report["split"] == split]
        skipped = sum(len(report["skipped"]) for report in recordings)
        print(f"{split}: {len(ids[split]):,} pairs, {skipped:,} skipped, "
              f"{len(recordings)} recordings")


if __name__ == "__main__":
    main()
