"""Adapt only encoder paths and provenance in an isolated pinned R2 source copy."""
from pathlib import Path
import sys


def adapt(text):
    edits = [
        ('radar = encoder_root / "radar_voxel/best.ckpt"', '''radar = encoder_root / "radar_voxel/best.ckpt"
    parent = args.cache.parent
    cfg = json.loads((args.cache / "manifest.json").read_text())["config"]
    if cfg["sweeps"] == 5:
        radar = parent / "models/autoencoders/radar_voxel/best.ckpt"
        parent = parent.parent
        encoder_root = parent / "aeva20_5_5_100_x0_t999/models/autoencoders"
        clean = encoder_root / "clean_lidar/best.ckpt"
        faulty = encoder_root / "faulty_lidar_voxel/best.ckpt"
    lidar_hash = sha256(parent / "cache/manifest.json")
    if cfg["sweeps"] == 5 and cfg["parent_sha256"] != lidar_hash:
        raise ValueError("Five-sweep cache does not match the source LiDAR cohort")'''),
        ('["manifest_sha256"] != manifest_hash:', '["manifest_sha256"] != (manifest_hash if path == radar else lidar_hash):'),
        ('codec_path = args.cache.parent / TAG', 'codec_path = parent / TAG'),
        ('load_context(codec_path, manifest_hash,', 'load_context(codec_path, lidar_hash,'),
    ]
    for old, new in edits:
        if text.count(old) != 1:
            raise ValueError("Unexpected pinned train.py at " + old)
        text = text.replace(old, new)
    compile(text, "train.py", "exec")
    return text


if __name__ == "__main__":
    path = Path(sys.argv[1])/"HDD_Model/train.py"
    source = path.with_suffix(".original")
    if not source.exists():
        path.rename(source)
    path.write_text(adapt(source.read_text()))
