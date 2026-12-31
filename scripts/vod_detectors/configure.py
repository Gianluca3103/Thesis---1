"""Create a two-detector OpenPCDet build from a pinned, dedicated HEDNet tree."""
from pathlib import Path
import copy
import re
import sys
import yaml

REV = "8694e7f07e860416bd99dbf46f952b3e6b6c0c6f"
CLASSES = ["Car", "Pedestrian", "Cyclist"]


def configure(src, work):
    # Only import the two detector families in this private build. This avoids
    # compiling unrelated pointnet2, camera and voxel pooling extensions.
    pkg = src / "pcdet"

    def edit(path, old, new):
        text = path.read_text()
        if old not in text:
            raise RuntimeError(f"Unexpected source in {path}")
        path.write_text(text.replace(old, new))

    def registry(path, modules, footer=""):
        lines, names = [], []
        for module, classes in modules.items():
            lines.append(f"from .{module} import {', '.join(classes)}")
            names.extend(classes)
        lines.append("__all__ = {" + ", ".join(f"'{c}': {c}" for c in names) + "}")
        (pkg / "models" / path / "__init__.py").write_text("\n".join(lines) + "\n" + footer)

    registry("backbones_3d", {"hednet": ["SparseHEDNet"]})
    registry("backbones_3d/vfe", {"pillar_vfe": ["PillarVFE"], "dynamic_voxel_vfe": ["DynamicVoxelVFE"]})
    registry("backbones_3d/pfe", {})
    registry("roi_heads", {})
    registry("dense_heads", {"anchor_head_single": ["AnchorHeadSingle"], "sparse_center_head": ["SparseCenterHead"]})
    registry("detectors", {"pointpillar": ["PointPillar"], "centerpoint": ["CenterPoint"]},
             "def build_detector(model_cfg, num_class, dataset):\n"
             + "    return __all__[model_cfg.NAME](model_cfg, num_class, dataset)\n")
    datasets = pkg / "datasets/__init__.py"
    text = datasets.read_text()
    datasets.write_text(text[:text.index("from .nuscenes")] +
                        "__all__ = {'KittiDataset': KittiDataset}\n\n" +
                        text[text.index("class DistributedSampler"):])
    # Stop at the final checkpoint. Default KITTI IoUs are unsuitable for VoD.
    train = (src / "tools/train.py").read_text().replace("from test import repeat_eval_ckpt", "")
    train = train[:train.index("    logger.info('**********************Start evaluation")]
    (src / "tools/train_clean.py").write_text(train + "\nif __name__ == '__main__':\n    main()\n")
    # Read dimensions from JPEG headers without decoding the images.
    kitti = pkg / "datasets/kitti/kitti_dataset.py"
    edit(kitti, "        assert img_file.exists()\n        return np.array(io.imread(img_file).shape[:2], dtype=np.int32)",
         """        from PIL import Image
        if not img_file.exists():
            img_file = img_file.with_suffix('.jpg')
        with Image.open(img_file) as image:
            return np.array(image.size[::-1], dtype=np.int32)""")
    edit(kitti, "with open(filepath, 'w') as f:", "with open(filepath, 'wb') as f:")
    edit(pkg / "datasets/kitti/kitti_object_eval_python/evaluate.py",
         "import .kitti_common as kitti", "from . import kitti_common as kitti")
    for path in pkg.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        updated = re.sub(r"\bnp\.(int|float|bool)\b", r"\1", text)
        if updated != text:
            path.write_text(updated, encoding="utf-8")
    setup = (src / "setup.py").read_text()
    end = setup.index("name='roipoint_pool3d_cuda'")
    setup = setup[:setup.rindex("make_cuda_ext(", 0, end)] + "])\n"
    if setup.count("module='pcdet.ops.") != 2:
        raise ValueError("Check upstream CUDA extensions")
    (src / "build_vod.py").write_text(setup)

    cfgs = src / "tools/cfgs"
    def read(rel):
        return yaml.safe_load((cfgs / rel).read_text())

    pp = read("kitti_models/pointpillar.yaml")
    data = read("dataset_configs/kitti_dataset.yaml")
    data.update(pp["DATA_CONFIG"])
    data.pop("_BASE_CONFIG_")
    data["DATA_PATH"] = str(work / "data/vod")
    data["POINT_CLOUD_RANGE"] = [0, -25.6, -3, 51.2, 25.6, 2]
    data["DATA_PROCESSOR"][-1]["VOXEL_SIZE"] = [0.16, 0.16, 5]
    sampling = data["DATA_AUGMENTOR"]["AUG_CONFIG_LIST"][0]
    sampling["USE_ROAD_PLANE"] = False
    sampling["PREPARE"].pop("filter_by_difficulty", None)
    pp["DATA_CONFIG"] = data
    pp["OPTIMIZATION"]["BATCH_SIZE_PER_GPU"] = 8
    pp["OPTIMIZATION"]["NUM_EPOCHS"] = 80
    saf = read("safdnet_models/safdnet_1f_1x_waymo.yaml")
    saf["CLASS_NAMES"] = CLASSES
    saf["DATA_CONFIG"] = copy.deepcopy(data)
    # 640 x 640 x 40 grid, preserving the original vertical grid depth.
    saf["DATA_CONFIG"]["DATA_PROCESSOR"][-1] = {
        "NAME": "transform_points_to_voxels_placeholder", "VOXEL_SIZE": [0.08, 0.08, 0.125]}
    saf["MODEL"]["BACKBONE_3D"]["GROUP_CLASS_NAMES"] = [["Car"], ["Pedestrian", "Cyclist"]]
    saf["MODEL"]["DENSE_HEAD"]["CLASS_NAMES_EACH_HEAD"] = [CLASSES]
    saf["MODEL"]["DENSE_HEAD"]["POST_PROCESSING"]["POST_CENTER_LIMIT_RANGE"] = data["POINT_CLOUD_RANGE"]
    saf["MODEL"]["POST_PROCESSING"]["EVAL_METRIC"] = "kitti"
    saf["OPTIMIZATION"].update(NUM_EPOCHS=50, BATCH_SIZE_PER_GPU=4)
    saf.pop("HOOK", None)
    for name, cfg in [("pointpillars", pp), ("safdnet", saf)]:
        assert cfg["CLASS_NAMES"] == CLASSES
        (src / "tools" / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))


if __name__ == "__main__":
    configure(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
