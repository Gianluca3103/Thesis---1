import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from models.radar_lidar_stage2.radar_ground_targets import RadarGroundRows
from models.shared_geometric_augmentation import GeometricTransform, transform_points_xy
from scripts import stage2_geometric_augmentation as geometry


@pytest.mark.parametrize("degrees", [-5, 5])
def test_mirrored_fault_sector_keeps_width_and_transforms_the_edges(degrees):
    start, end = 0.1, 0.4
    yaw = math.radians(degrees)
    region = {"kind": "azimuth_sector", "start_rad": start, "end_rad": end}
    transformed = geometry.transform_sector(region, GeometricTransform(flip_y=True, yaw_radians=yaw))
    assert transformed["start_rad"] == pytest.approx((yaw - end) % math.tau)
    assert transformed["end_rad"] == pytest.approx((yaw - start) % math.tau)
    assert (transformed["end_rad"] - transformed["start_rad"]) % math.tau == pytest.approx(end - start)


def test_mirror_yaw_rebuilds_gate_and_preserves_ground_labels(tmp_path, monkeypatch):
    radar = torch.tensor([[10 + x * 0.25, 2 + y * 0.25, 0.1, 10, 2, 1, 0]
                          for x in range(3) for y in range(3)], dtype=torch.float32)
    radar_path = tmp_path / "radar.bin"
    radar.numpy().tofile(radar_path)
    calibration = tmp_path / "calib.txt"
    calibration.write_text("Tr_velo_to_cam: 1 0 0 0 0 1 0 0 0 0 1 0\n")
    frame = SimpleNamespace(frame_id="00001", split="train", radar_path=radar_path,
                            lidar_calibration_path=calibration, radar_calibration_path=calibration)
    clean = torch.tensor([[10.2, 2.2, 0.1], [10.3, 2.4, -1.0], [8, -2, 0.1]])
    faulty = clean[2:]
    transform = GeometricTransform(flip_y=True, yaw_radians=math.radians(5))
    monkeypatch.setattr(geometry, "sample_transform", lambda *args, **kwargs: transform)
    augmentation = geometry.Stage2MirrorYaw(seed=3103, min_radar_voxels=6)
    region = {"kind": "azimuth_sector", "start_rad": 0.08, "end_rad": 0.4}
    row = augmentation(frame, clean, faulty, region)

    torch.testing.assert_close(row["faulty_xyz"], transform_points_xy(faulty, transform))
    torch.testing.assert_close(row["full_clean_xyz"], transform_points_xy(clean, transform))
    transformed_radar = transform_points_xy(radar, transform)
    torch.testing.assert_close(row["filtered_radar"], transformed_radar)
    expected_support = geometry.radar_support_mask(transformed_radar, radius_m=1.6, min_radar_voxels=6)
    expected_gate = geometry.fault_only_coordinates(expected_support, geometry.transform_sector(region, transform))
    assert len(expected_gate) > 0
    torch.testing.assert_close(row["fine_zyx"], expected_gate)

    class Rows:
        dataset = SimpleNamespace(frames=[frame])
        fault_regions = None
        fault_kinds = {}

        def __getitem__(self, _):
            return row.copy()

    mask = torch.tensor([False, True, False])
    cache = SimpleNamespace(
        manifest=lambda: {"frame_ids": [frame.frame_id], "labelled_frames": [frame.frame_id]},
        load=lambda _: {"ground_mask": mask, "latent": (None, None), "regions": np.empty(0)},
        identity={"remove_ground_from_target": True},
    )
    labelled = RadarGroundRows(Rows(), cache, limit=None)[0]
    torch.testing.assert_close(labelled["radar_target_xyz"], row["full_clean_xyz"][~mask])
    assert "radar_target_latent" not in labelled
    assert "radar_ground_regions" not in labelled
    assert augmentation(frame, clean, faulty, {"kind": "empty"}) is None
