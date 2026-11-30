"""Known-answer checks independent of production IoU code."""

import numpy as np
import pytest

from scripts.audit_autoencoder_reference import aggregate, counts, rates, select_logits


@pytest.mark.parametrize("pred,target,expected", [
    ([[0, 0, 0]], [[0, 0, 0]], 1.0),
    ([[0, 0, 0]], [[1, 0, 0]], 0.0),
    ([[0, 0, 0]], [[0, 0, 0], [1, 0, 0]], 0.5),
    ([[0, 0, 0], [1, 0, 0]], [[0, 0, 0]], 0.5),
    ([[0, 0, 0], [2, 0, 0]], [[0, 0, 0], [1, 0, 0]], 1 / 3),
    ([], [[0, 0, 0]], 0.0),
    ([[1, 0, 0], [0, 0, 0]], [[0, 0, 0], [1, 0, 0]], 1.0),
    ([[0, 0, 0], [0, 0, 0]], [[0, 0, 0]], 1.0),
])
def test_reference_iou_cases(pred, target, expected):
    p = np.asarray(pred, dtype=np.int64).reshape(-1, 3)
    t = np.asarray(target, dtype=np.int64).reshape(-1, 3)
    assert rates(counts(p, t))["iou"] == pytest.approx(expected)


def test_batch_indices_and_invalid_coordinates():
    p = np.asarray([[0, 1, 1, 1], [1, 1, 1, 1]], dtype=np.int64)
    t = np.asarray([[0, 1, 1, 1]], dtype=np.int64)
    assert counts(p, t) == {"tp": 1, "fp": 1, "fn": 0,
                            "predicted": 2, "target": 1}
    with pytest.raises(ValueError, match="Out-of-grid"):
        counts(np.asarray([[0, 4, 0, 0]]), t, shape_xyz=(4, 4, 4))


def test_threshold_and_micro_macro_empty_handling():
    coords = np.asarray([[0, 0, 0], [1, 0, 0]], np.int64)
    chosen = select_logits(coords, np.asarray([0.0, -1.0]), 0.5)
    np.testing.assert_array_equal(chosen, coords[:1])
    first = counts(chosen, coords)
    second = counts(np.empty((0, 3), np.int64), np.empty((0, 3), np.int64))
    result = aggregate([first, second])
    assert result["iou"] == result["macro_iou"] == 0.5
    assert result["empty_union_frames"] == 1
    assert rates(second)["iou"] is None


def test_radar_anchor_decoder_has_direct_xyz_path():
    import torch
    from scripts.radar_encoder_ablation import AnchorDecoder

    decoder = AnchorDecoder(16, 4, torch.tensor([51.2, 51.2, 2.0]),
                            columns=7).eval()
    for parameter in decoder.parameters():
        torch.nn.init.zeros_(parameter)
    centers = torch.tensor([[[0.25, -0.5, 0.1], [-0.3, 0.2, -0.4]]])
    features = torch.randn((1, 2, 16))
    predicted = decoder(centers, features).reshape(1, 2, 4, 7)
    assert torch.allclose(predicted[..., :3], centers[:, :, None].expand(-1, -1, 4, -1))


def test_original_radar_metric_drops_out_of_grid_prediction():
    from scripts.official_dpcc_radar_data import GRID_MAX, GRID_MIN, GRID_SIZE, reconstruction_counts

    predicted = np.zeros((1, 7), dtype=np.float64)
    predicted[0, :3] = GRID_MAX
    target = np.empty((0, 7), dtype=np.float64)
    original = reconstruction_counts(predicted, target)
    reference_index = np.floor((predicted[:, :3] - GRID_MIN) / GRID_SIZE).astype(np.int32)
    independent = counts(reference_index, np.empty((0, 3), dtype=np.int32))
    assert original["predicted_voxels"] == 0
    assert independent["fp"] == 1


def test_fresh_lidar_score_uses_only_saved_prediction_and_target(tmp_path):
    from types import SimpleNamespace
    from scripts.audit_lidar_fresh_decode import score

    target_path = tmp_path / "target.npz"
    prediction_path = tmp_path / "prediction.npz"
    output_path = tmp_path / "score.json"
    np.savez_compressed(target_path, cells=np.asarray([[0, 0, 0], [1, 0, 0]],
                                                         dtype=np.int32), frame_id="frame")
    np.savez_compressed(prediction_path,
                        coordinates=np.asarray([[0, 0, 0, 0], [0, 2, 0, 0]],
                                               dtype=np.int32),
                        logits=np.asarray([2.0, 2.0]), frame_id="frame")
    score(SimpleNamespace(target=target_path, prediction=prediction_path,
                          threshold=0.5, output_json=output_path))
    import json
    result = json.loads(output_path.read_text(encoding="utf-8"))
    assert (result["tp"], result["fp"], result["fn"]) == (1, 1, 1)
    assert result["iou"] == pytest.approx(1 / 3)
