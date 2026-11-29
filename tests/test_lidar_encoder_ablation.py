"""Checks for the matched LiDAR encoder comparison."""

import json

import torch

from models.lidar_encoder_ablation import LidarLatentEncoder, parent_sites
from scripts.report_lidar_encoder_ablation import compare
from scripts.train_lidar_encoder_ablation import _one_frame, _set_counts


def test_every_clean_cell_contributes_a_parent_site():
    cells = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                          [2, 0, 0], [3, 0, 0], [4, 0, 0]], dtype=torch.int32)
    fine = torch.cat((torch.zeros((len(cells), 1), dtype=torch.int32), cells), 1)
    parents = parent_sites(fine)
    assert {tuple(row.tolist()) for row in parents[:, 1:]} == {
        (0, 0, 0), (2, 0, 0), (4, 0, 0)}


def test_pointnet_encodes_complete_clean_input_and_gradients_reach_encoder():
    clean = torch.tensor([[0, 5, 80, 8], [0, 6, 80, 8],
                          [0, 6, 81, 8], [0, 7, 81, 8]], dtype=torch.int32)
    model = LidarLatentEncoder("pointnetpp", width=16)
    parents, codes = model(clean)
    assert torch.equal(parents, parent_sites(clean))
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


def test_clean_reconstruction_scores_decoder_output_alone(monkeypatch):
    from types import SimpleNamespace
    import scripts.train_lidar_encoder_ablation as trial

    class Encoder:
        def __call__(self, fine):
            sites = parent_sites(fine)
            return sites, torch.zeros((len(sites), 64))

    class Teacher:
        def encode(self, fine):
            sites = parent_sites(fine)
            return SimpleNamespace(C=sites, F=torch.zeros((len(sites), 64)))

    def decode(_teacher, _parents, _codes):
        fine = torch.tensor([[0, 5, 80, 8], [0, 6, 80, 8]], dtype=torch.int32)
        return SimpleNamespace(coordinates=fine, logits=torch.tensor([10.0, -10.0]))

    monkeypatch.setattr(trial, "decode_codes", decode)
    row = {"frame_id": ["00001"],
           "cells": torch.tensor([[[5, 80, 8], [6, 80, 8]]], dtype=torch.int32)}
    result = _one_frame(Encoder(), Teacher(), row, torch.device("cpu"),
                        distill_weight=0.05)
    assert result["input_cells"] == result["target_cells"] == 2
    assert result["decoded"] == {"tp": 1, "predicted": 1, "target": 2}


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


def test_report_displays_clean_validation_and_test_metrics(tmp_path):
    counts = {"tp": 7, "predicted": 9, "target": 10,
              "iou": 7 / 12, "f1": 14 / 19}
    section = {"frames": 2, "mean_input_cells": 10,
               "mean_target_cells": 10, "decoded": counts,
               "mean_chamfer_squared_m2": 0.02,
               "tolerant_0p2m": {"iou_at_0_2m": 0.65,
                                  "f1_at_0_2m": 0.75}}
    for name in ("pointnetpp", "voxelnet"):
        folder = tmp_path / name
        folder.mkdir()
        report = {"variant": name, "decoder_sha256": "same", "checkpoint_epoch": 5,
                  "selected_threshold": 0.6, "trainable_parameters": 100,
                  **{split: section for split in ("validation", "test")}}
        (folder / "evaluation.json").write_text(json.dumps(report), encoding="utf-8")
    rows, markdown = compare(tmp_path)
    assert len(rows) == 4
    assert "58.33%" in markdown
    assert "65.00%" in markdown
    assert rows[2]["chamfer_squared_m2"] == 0.02
