"""Checks for the matched LiDAR encoder comparison."""

import json

import torch

from models.lidar_encoder_ablation import (
    LidarLatentEncoder, mask_observed_cells, parent_sites,
)
from scripts.report_lidar_encoder_ablation import compare
from scripts.train_lidar_encoder_ablation import _set_counts


def test_mask_retains_one_observed_cell_per_coarse_site():
    cells = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                          [2, 0, 0], [3, 0, 0], [4, 0, 0]], dtype=torch.int32)
    observed = mask_observed_cells(cells, 0.9, seed=3103)
    assert len(observed) < len(cells)
    assert len(observed) >= 3
    assert torch.equal(observed, mask_observed_cells(cells, 0.9, seed=3103))
    assert {tuple(row.tolist()) for row in cells // 2} == {
        tuple(row.tolist()) for row in observed // 2}


def test_pointnet_latent_is_target_free_and_gradients_reach_encoder():
    observed = torch.tensor([[0, 5, 80, 8], [0, 6, 80, 8],
                             [0, 6, 81, 8], [0, 7, 81, 8]], dtype=torch.int32)
    # The hidden target site cannot create a query parent.
    hidden = torch.tensor([[0, 20, 80, 8]], dtype=torch.int32)
    assert not torch.isin(parent_sites(observed)[:, 1], hidden[:, 1]).any()
    model = LidarLatentEncoder("pointnetpp", width=16)
    parents, codes = model(observed)
    assert codes.shape == (len(parents), 64)
    assert torch.isfinite(codes).all()
    codes.square().mean().backward()
    assert any(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in model.parameters())


def test_occupied_voxel_iou_excludes_empty_background():
    target = torch.tensor([[0, 5, 80, 8], [0, 6, 80, 8]], dtype=torch.int32)
    predicted = torch.tensor([[0, 5, 80, 8], [0, 7, 80, 8]], dtype=torch.int32)
    assert _set_counts(predicted, target) == {
        "tp": 1, "predicted": 2, "target": 2}


def test_report_rejects_mismatched_frozen_decoders(tmp_path):
    for name in ("pointnetpp", "voxelnet"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "evaluation.json").write_text(
            json.dumps({"decoder_sha256": name}), encoding="utf-8")
    try:
        compare(tmp_path)
    except ValueError as exc:
        assert "different frozen" in str(exc)
    else:
        raise AssertionError("Different decoders were accepted as a fair comparison")


def test_report_displays_masked_and_clean_test_metrics(tmp_path):
    counts = {"tp": 7, "predicted": 9, "target": 10,
              "iou": 7 / 12, "f1": 14 / 19}
    section = {"frames": 2, "effective_mask_fraction": 0.2,
               "baseline": {"tp": 8, "predicted": 8, "target": 10,
                            "iou": 0.8, "f1": 16 / 18},
               "decoded": counts, "completed": counts, "additions": counts,
               "candidate_recall_ceiling": 1.0,
               "completed_mean_chamfer_squared_m2": 0.01,
               "decoded_mean_chamfer_squared_m2": 0.02,
               "tolerant_0p2m": {"completed": {
                   "iou_at_0_2m": 0.7, "f1_at_0_2m": 0.8},
                   "decoded": {"iou_at_0_2m": 0.65,
                               "f1_at_0_2m": 0.75}}}
    for name in ("pointnetpp", "voxelnet"):
        folder = tmp_path / name
        folder.mkdir()
        report = {"variant": name, "decoder_sha256": "same", "checkpoint_epoch": 5,
                  "selected_threshold": 0.6, "trainable_parameters": 100,
                  **{split: section for split in (
                      "masked_validation", "masked_test", "clean_validation",
                      "clean_test")}}
        (folder / "evaluation.json").write_text(json.dumps(report), encoding="utf-8")
    rows, markdown = compare(tmp_path)
    assert len(rows) == 8
    assert "58.33%" in markdown
    assert "70.00%" in markdown
    assert rows[2]["missing_cell_iou"] is None
    assert rows[2]["chamfer_squared_m2"] == 0.02
