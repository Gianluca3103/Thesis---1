"""Stage the pinned SAFDNet modules beside the existing detector, never inside it."""
import hashlib
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile

import yaml

from .stage import EXTENT
from vod_a.release import CLASSES, sha

REV = "8694e7f07e860416bd99dbf46f952b3e6b6c0c6f"
YAML = "tools/cfgs/safdnet_models/safdnet_1f_1x_waymo.yaml"
# Only these upstream files are read from the archive. No setup.py or build step.
HASHES = {
    "pcdet/models/backbones_3d/hednet.py": "2e2ab78f7e842efa74228fed7970d3af5f8aa5fb9834261a599fd5f7071707a8",
    "pcdet/models/model_utils/hednet_utils.py": "7b8c0a53d85b2091311f0f39c37a319d685f846ac96234c62c8e713b5135ec53",
    "pcdet/models/dense_heads/sparse_center_head.py": "d50d9d39ed2a187c445bab2b9fcc84123998f063e254f411e1e822434c16e51f",
    "pcdet/utils/loss_utils.py": "bc0d6e6f322e5ff38b90f7d2f0fe6d6e0885075613db0a3056bfcb3dfa64591c",
    "pcdet/models/model_utils/centernet_utils.py": "4da3dbbc700b7933b5ea787ed54f5bfe3b5a98c4d6a49f97e79af8fb854c1fc8",
    "pcdet/models/model_utils/model_nms_utils.py": "9bf08abe4059cf708c11666d18254663e8c9f7edb799e14cfde62800b6994cb5",
    "pcdet/models/detectors/centerpoint.py": "a1b6df8ce143fe8df5cab70bb9270a5ccbc51e93e8b75308f5384432f6e52887",
    "pcdet/models/detectors/detector3d_template.py": "131c4a2203a1217fcc7d3ea2e0568ff6b3e4ee45a29a1a37f89dec15ef352370",
    YAML: "d0ddda678fa087bfb1fdca2d8e5bfbd0dfb9de17dd439fc0c4b49793d6f4b39e",
    "LICENSE": "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
}


def stage(upstream, archive, dst):
    """Reuse the working VoD dataset loader and its already compiled CUDA ops."""
    if dst.exists():
        for name, digest in HASHES.items():
            if sha(dst/name) != digest:
                raise ValueError(f"Staged file changed: {dst/name}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        copy = Path(tmp)/"adapter"
        for path in (upstream/"pcdet").rglob("*"):
            if path.suffix not in (".py", ".so") or not path.is_file():
                continue
            target = copy/path.relative_to(upstream)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        with tarfile.open(archive, "r:gz") as tar:
            for name, digest in HASHES.items():
                member = tar.getmember(f"HEDNet-{REV}/{name}")
                if not member.isfile() or member.size > 2**20:
                    raise ValueError(name)
                content = tar.extractfile(member).read()
                if hashlib.sha256(content).hexdigest() != digest:
                    raise ValueError(f"Incorrect pinned HEDNet file: {name}")
                target = copy/name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
        for folder, module, cls in (("backbones_3d", "hednet", "SparseHEDNet"),
                                    ("dense_heads", "sparse_center_head", "SparseCenterHead")):
            init = copy/"pcdet/models"/folder/"__init__.py"
            with init.open("a") as f:
                f.write(f"\nfrom .{module} import {cls}\n__all__['{cls}'] = {cls}\n")
        copy.rename(dst)


def settings(staged, data, epochs, batch):
    spec = yaml.safe_load((staged/YAML).read_text())
    spec["CLASS_NAMES"] = list(CLASSES)
    # Use the same clean lidar path, FoV, augmentations and XYZI as PP_lidar.
    spec["DATA_CONFIG"] = data
    data["DATA_PROCESSOR"][-1] = dict(NAME="transform_points_to_voxels_placeholder",
                                      VOXEL_SIZE=[0.08, 0.08, 0.125])
    model = spec["MODEL"]
    model["BACKBONE_3D"]["GROUP_CLASS_NAMES"] = [["Car"], ["Pedestrian", "Cyclist"]]
    model["DENSE_HEAD"]["CLASS_NAMES_EACH_HEAD"] = [list(CLASSES)]
    model["DENSE_HEAD"]["POST_PROCESSING"]["POST_CENTER_LIMIT_RANGE"] = list(EXTENT)
    model["POST_PROCESSING"]["EVAL_METRIC"] = "kitti"
    spec["OPTIMIZATION"].update(NUM_EPOCHS=epochs, BATCH_SIZE_PER_GPU=batch)
    spec.pop("HOOK", None)
    return spec


def scatter_backend():
    # The SVE environment may lack torch-scatter. PyTorch 2 has both reductions.
    from pcdet.models.backbones_3d.vfe import dynamic_pillar_vfe, dynamic_voxel_vfe
    if all(hasattr(m, "torch_scatter") for m in (dynamic_pillar_vfe, dynamic_voxel_vfe)):
        return "torch_scatter"
    from types import SimpleNamespace
    ops = SimpleNamespace(scatter_mean=scatter_mean, scatter_max=scatter_max)
    dynamic_pillar_vfe.torch_scatter = dynamic_voxel_vfe.torch_scatter = ops
    return "torch.scatter_reduce"


def reduce_rows(values, index, mode, dim):
    if dim != 0 or values.ndim != 2 or not index.numel():
        raise ValueError("Expected nonempty point rows grouped along dimension zero")
    output = values.new_zeros((int(index.max())+1, values.shape[1]))
    return output.scatter_reduce_(0, index.long()[:, None].expand_as(values), values,
                                  reduce=mode, include_self=False)


def scatter_mean(values, index, dim=0):
    return reduce_rows(values, index, "mean", dim)


def scatter_max(values, index, dim=0):
    # DynamicVoxelVFE only consumes the first element (values).
    return reduce_rows(values, index, "amax", dim), None


if __name__ == "__main__":
    stage(*(Path(x) for x in sys.argv[1:]))
    print("Verified SAFDNet sources", REV)
