import pytest
import torch

from models.radar_lidar_stage2.clean_selected_metrics import voxel_centers
from models.radar_lidar_stage2.validation_thresholds import TunedOccupancyValidation
from scripts.train_stage2_minkowski_completion import (
    TUNED_CHECKPOINTS, _atomic_save, _consider_tuned_checkpoints, _initialize_weights,
    _restore_tuned_checkpoints, _seed_tuned_checkpoints,
)


def test_fine_tuning_loads_weights_across_datasets_and_checks_frozen_encoders(tmp_path):
    source = torch.nn.Linear(2, 1)
    target = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(target.parameters(), lr=5e-5)
    prior = {"architecture": "spconv_unet_fine_grid", "radar_checkpoint_sha256": "radar",
             "lidar_checkpoint_sha256": "lidar", "manifests": {"train": "hercules"},
             "ground_target_manifests": {"train": "hercules_ground"},
             "training": {"batch_size": 4, "lr": 2e-4, "rollout_steps": 1}}
    current = {**prior, "manifests": {"train": "vod"}, "ground_target_manifests": {"train": "vod_ground"},
               "training": {**prior["training"], "lr": 5e-5, "forward_timestep": 999,
                            "geometric_augmentation": {"enabled": True}}}
    selection = {"objective": "in_gate", "epoch": 25, "threshold": 0.5, "iou": 0.2231}
    path = tmp_path / "best.ckpt"
    _atomic_save(path, {"identity": prior, "model": source.state_dict(), "optimizer": {"old": True},
                        "epoch": 25, "iou_selection": selection})

    exported = _initialize_weights(path, target, current, expected_epoch=25)

    assert exported["selection"] == selection
    torch.testing.assert_close(target.weight, source.weight)
    torch.testing.assert_close(target.bias, source.bias)
    assert optimizer.state == {} and optimizer.param_groups[0]["lr"] == 5e-5
    with pytest.raises(ValueError, match="found epoch 25"):
        _initialize_weights(path, target, current, expected_epoch=24)
    with pytest.raises(ValueError, match="radar_checkpoint_sha256"):
        _initialize_weights(path, target, {**current, "radar_checkpoint_sha256": "vod-radar"}, expected_epoch=25)
    with pytest.raises(ValueError, match="training"):
        changed = {**current, "training": {**current["training"], "rollout_steps": 4}}
        _initialize_weights(path, target, changed, expected_epoch=25)


def test_one_prediction_set_selects_distinct_gate_and_scene_thresholds():
    cells = torch.tensor([[0, 0, 80, x] for x in range(60)])
    candidates = torch.cat((cells[31:38], cells[50:59]))
    scores = torch.tensor([0.9] * 3 + [0.51] * 13)
    occupied = torch.tensor([True] * 7 + [False] * 9)
    clean = torch.from_numpy(voxel_centers(cells[:50])).float()
    observed = clean[:31]

    validation = TunedOccupancyValidation()
    validation.add(candidates, scores, occupied, clean, observed)
    result = validation.metrics(reference_threshold=0.5)

    assert result["full_scene"]["faulty"]["iou"] == pytest.approx(0.62)
    full = result["tuned"]["full_scene"]
    gate = result["tuned"]["in_gate"]
    assert full["threshold"] == pytest.approx(0.9)
    assert full["full_scene"]["completed"]["iou"] == pytest.approx(0.68)
    assert full["full_scene"]["improvement"]["iou"] == pytest.approx(0.06)
    assert gate["threshold"] == pytest.approx(0.51)
    assert gate["missing_cell_additions"]["iou"] == pytest.approx(7 / 16)
    assert gate["full_scene"]["completed"]["iou"] == pytest.approx(38 / 59)
    assert result["missing_cell_additions"]["iou"] == gate["missing_cell_additions"]["iou"]
    assert "iou_0p2m" in full["full_scene"]["completed"]
    gate_only = validation.metrics(reference_threshold=0.5, in_gate_only=True)
    assert gate_only["tuned"] == {"in_gate": gate}


def _metrics(full_gain, gate_iou, full_threshold=0.52, gate_threshold=0.27):
    return {
        "full_scene": {"threshold": full_threshold, "full_scene": {
            "completed": {"iou": 0.6 + full_gain}, "improvement": {"iou": full_gain}}},
        "in_gate": {"threshold": gate_threshold, "missing_cell_additions": {"iou": gate_iou}},
    }


def test_gate_and_scene_checkpoints_can_win_at_different_epochs(tmp_path):
    identity = {"experiment": "radar"}
    best = {}
    epoch1 = {"epoch": 1, "identity": identity, "model": {"weight": torch.tensor(1.0)}}
    epoch2 = {"epoch": 2, "identity": identity, "model": {"weight": torch.tensor(2.0)}}
    _consider_tuned_checkpoints(tmp_path, best, epoch1, _metrics(0.05, 0.26))
    _consider_tuned_checkpoints(tmp_path, best, epoch2, _metrics(0.04, 0.29))

    restored = _restore_tuned_checkpoints(tmp_path, identity)
    assert restored == best
    assert restored["full_scene"]["epoch"] == 1
    assert restored["full_scene"]["threshold"] == 0.52
    assert restored["in_gate"]["epoch"] == 2
    assert restored["in_gate"]["threshold"] == 0.27
    assert torch.load(tmp_path / TUNED_CHECKPOINTS["full_scene"], weights_only=True)["model"]["weight"] == 1
    assert torch.load(tmp_path / TUNED_CHECKPOINTS["in_gate"], weights_only=True)["model"]["weight"] == 2


def test_resume_seeds_both_objectives_from_the_available_legacy_weights(tmp_path):
    identity = {"experiment": "radar"}
    fixed_best = {"epoch": 15, "identity": identity, "model": {}}
    last = {"epoch": 42, "identity": identity, "model": {}}
    _atomic_save(tmp_path / "best_iou.ckpt", fixed_best)
    scored = []

    def evaluate(saved):
        epoch = saved["epoch"]
        scored.append(epoch)
        return {"tuned": _metrics(0.05, 0.27) if epoch == 15 else _metrics(0.04, 0.28)}

    best = {}
    _seed_tuned_checkpoints(tmp_path, best, last, identity, evaluate)
    assert scored == [15, 42]
    assert best["full_scene"]["epoch"] == 15
    assert best["in_gate"]["epoch"] == 42


def test_in_gate_only_resume_uses_in_gate_history(tmp_path):
    identity = {"experiment": "radar"}
    epoch1 = {"epoch": 1, "identity": identity, "model": {}}
    epoch2 = {"epoch": 2, "identity": identity, "model": {}}
    _consider_tuned_checkpoints(tmp_path, {}, epoch1, _metrics(0.05, 0.26))
    best = _restore_tuned_checkpoints(tmp_path, identity, ("in_gate",))
    tuned = {"in_gate": _metrics(0.10, 0.30)["in_gate"]}
    _consider_tuned_checkpoints(tmp_path, best, epoch2, tuned)
    assert set(best) == {"in_gate"}
    assert best["in_gate"]["epoch"] == 2
    old_full = torch.load(tmp_path / TUNED_CHECKPOINTS["full_scene"], weights_only=True)
    assert old_full["epoch"] == 1
