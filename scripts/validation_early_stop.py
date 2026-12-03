"""Resume-safe patience over a validation loss measured every epoch."""

from __future__ import annotations

import math


def restore(saved: dict | None, patience: int) -> dict:
    if patience < 0:
        raise ValueError("Early-stop patience must be nonnegative")
    previous = None if saved is None else saved.get("early_stop")
    if previous is None:
        if saved is not None and patience:
            raise ValueError("Cannot add validation early stopping to an older checkpoint")
        return {"patience": patience, "best_loss": None, "best_epoch": None,
                "bad_epochs": 0, "stopped": False}
    if previous["patience"] != patience:
        raise ValueError("Resume checkpoint has different early-stop patience")
    return dict(previous)


def advance(state: dict, validation_loss: float, epoch: int) -> dict:
    loss = float(validation_loss)
    if not math.isfinite(loss):
        raise ValueError("Validation loss must be finite for early stopping")
    updated = dict(state)
    if updated["best_loss"] is None or loss < updated["best_loss"]:
        updated.update(best_loss=loss, best_epoch=epoch, bad_epochs=0)
    else:
        updated["bad_epochs"] += 1
    updated["stopped"] = bool(updated["patience"] and
                              updated["bad_epochs"] >= updated["patience"])
    return updated


def halve_lr_on_plateau(optimizer, state: dict, patience: int) -> bool:
    """Halve the next epoch's LR after each exact patience-sized bad run.

    The optimizer's parameter groups and this early-stop state are both saved
    in the training checkpoint, so a resumed run applies each reduction once.
    """
    if patience < 0:
        raise ValueError("LR halving patience must be nonnegative")
    bad = state["bad_epochs"]
    if not patience or not bad or bad % patience or state["stopped"]:
        return False
    for group in optimizer.param_groups:
        group["lr"] *= 0.5
    return True


def message(state: dict) -> str:
    return (f"Stopped after {state['bad_epochs']} epochs without lower validation "
            f"loss; best loss {state['best_loss']:.6f} at epoch "
            f"{state['best_epoch']}")
