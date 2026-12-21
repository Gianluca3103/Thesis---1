"""Online mirror and yaw for paired, cached Stage-II reconstruction samples."""

import math

import torch

from Fault_Localization_Model.vod_dataset.vod_io import (
    align_radar_to_lidar, load_vod_radar, load_vod_radar_to_lidar,
)
from models.radar_lidar_crossmodal_v1.radar_pruner import radar_support_mask
from models.radar_lidar_stage1.online_augmentation import frame_generator
from models.radar_lidar_stage2.fault_only_gate import fault_only_coordinates
from models.radar_lidar_stage2.sparse_geometry import GRID
from models.shared_geometric_augmentation import (
    GeometricAugmentationConfig, GeometricTransform, HorizontalFlipConfig, ScaleAugmentationConfig,
    TranslationAugmentationConfig, YawAugmentationConfig, sample_transform, transform_points_xy,
)
from scripts.pointnetpp_stage2_radar_data import filter_and_crop


MIRROR_YAW_AUGMENTATION = GeometricAugmentationConfig(
    enabled=True, horizontal_flip=HorizontalFlipConfig(probability=0.5),
    yaw=YawAugmentationConfig(max_degrees=5.0),
    translation=TranslationAugmentationConfig(enabled=False), scale=ScaleAugmentationConfig(enabled=False),
)


def transform_sector(region: dict, transform: GeometricTransform) -> dict:
    if region["kind"] != "azimuth_sector":
        return region
    start, end = float(region["start_rad"]), float(region["end_rad"])
    if transform.flip_y:
        start, end = -end, -start
    return {**region, "start_rad": (start + transform.yaw_radians) % math.tau,
            "end_rad": (end + transform.yaw_radians) % math.tau}


class Stage2MirrorYaw:
    def __init__(self, *, seed: int, min_radar_voxels: int):
        self.seed = seed
        self.min_radar_voxels = min_radar_voxels
        self.epoch = torch.zeros((), dtype=torch.int64).share_memory_()

    def set_epoch(self, epoch: int) -> None:
        self.epoch.fill_(epoch)

    def __call__(self, frame, clean: torch.Tensor, faulty: torch.Tensor, region: dict) -> dict | None:
        generator = frame_generator(self.seed, int(self.epoch), frame.split, frame.frame_id)
        transform = sample_transform(MIRROR_YAW_AUGMENTATION, generator=generator)
        faulty = transform_points_xy(faulty, transform)
        low = faulty.new_tensor(GRID.minimum_xyz)
        high = faulty.new_tensor(GRID.maximum_xyz)
        # Keep the original frame if the transformed fault leaves no usable input or queries.
        if not bool(((faulty >= low) & (faulty < high)).all(1).any()):
            return None

        radar_to_lidar = load_vod_radar_to_lidar(frame.lidar_calibration_path, frame.radar_calibration_path)
        radar = align_radar_to_lidar(load_vod_radar(frame.radar_path), radar_to_lidar)
        radar = transform_points_xy(torch.from_numpy(radar), transform)
        support = radar_support_mask(radar, radius_m=1.6, min_radar_voxels=self.min_radar_voxels)
        fine = fault_only_coordinates(support, transform_sector(region, transform))
        if not len(fine):
            return None
        return {"frame_id": frame.frame_id, "fine_zyx": fine, "geometry_augmented": True,
                "full_clean_xyz": transform_points_xy(clean, transform), "faulty_xyz": faulty,
                "filtered_radar": filter_and_crop(radar, min_radar_voxels=self.min_radar_voxels)}
