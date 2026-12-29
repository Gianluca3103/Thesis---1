"""Stage the pinned external R2 implementation without modifying the original tree."""
from pathlib import Path
import shutil
import sys
import tempfile

REV = "e07530fd24d7d844a7da7d1377b7fbe2bdd7be22"
EXTENT = (0., -25.6, -3., 51.2, 25.6, 2.)
DIMS = (256, 256, 20)


def rewrite(root, name, changes):
    path = root / name
    text = path.read_text(encoding="utf-8")
    for before, after in changes:
        if text.count(before) != 1:
            raise ValueError(f"Unexpected pinned source at {path}, expected one {before!r}")
        text = text.replace(before, after)
    path.write_text(text, encoding="utf-8")


def stage(original, dest):
    # Import the private copy first in the reconstruction process only.
    # No previously trained states, caches or detector configurations are copied.
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp)/"source"
        for folder in ("models","scripts","HDD_Model","configs","vod_fog"):
            parent = Path(__file__).resolve().parents[1] if folder == "vod_fog" else original
            shutil.copytree(parent/folder, root/folder, ignore=shutil.ignore_patterns(
                "__pycache__", "*.ckpt", "*.pth", "*.pyc"))
        rewrite(root, "models/radar_lidar_stage2/sparse_geometry.py", [
            ("(0.0, -16.0, -2.0)", str(EXTENT[:3])),
            ("(32.0, 16.0, 2.0)", str(EXTENT[3:])),
            ("return (16, 160, 160)", "return "+str(DIMS[::-1]))])
        # The preliminary support filter imports a distinct grid. Its legacy
        # lower Z of -2 m would discard the bottom metre before the R2 crop.
        rewrite(root, "models/radar_lidar_crossmodal_v1/radar_voxel_gate.py", [
            ("from .encoder import GRID",
             "from models.radar_lidar_stage2.fine_grid_latent import FINE_GRID as GRID")])
        rewrite(root, "vod_fog/cache.py", [
            ("np.array([0, -16, -2]", "np.array("+str(list(EXTENT[:3]))),
            ("np.array([32, 16, 2]", "np.array("+str(list(EXTENT[3:]))),
            ("SHAPE = (160, 160, 16)", "SHAPE = "+str(DIMS))])
        rewrite(root, "HDD_Model/encoders.py", [
            ("from .shards import make_loader", "from vod_wide.pretrain import make_loader"),
            ('"aura_ssd_index_v1"', '"vod_l4dr_range_v1"')])
        rewrite(root, "HDD_Model/train_scene_context.py", [
            ("from .shards import make_loader, write_json",
             "from .shards import write_json\nfrom vod_wide.pretrain import make_loader"),
            ("aeva20_5_5_100_x0_t999/models/autoencoders", "models/autoencoders")])
        rewrite(root, "HDD_Model/scene_context.py", [
            ("aeva20_5_5_100_x0_scene_encoder", "scene_encoder")])
        root.rename(dest)


if __name__ == "__main__":
    original, dest = map(Path, sys.argv[1:])
    if (original/".ready").read_text().strip() != REV:
        raise ValueError("Wrong pinned R2 revision")
    if not dest.exists():
        stage(original, dest)
