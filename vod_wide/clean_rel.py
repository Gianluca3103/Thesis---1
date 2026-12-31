"""Clean-only variant of the thesis independent REL implementation."""
import torch

from vod_a import detectors as det
from vod_rel.train import FogDataset


class CleanREL(FogDataset):
    def get_pc(self, idx):
        if self.beta != "clear" or self.added is not None or self.arm != "rel":
            raise ValueError("Expected unmodified clean LiDAR and five-sweep radar")
        # Use the shared clean reader. Experiment B's own reader is L4-only.
        return det.VoD.get_pc(self, idx)


def optimizer(model, epochs, steps):
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01, betas=(.9, .99))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=.003, epochs=epochs, steps_per_epoch=steps, pct_start=.4,
        div_factor=10., base_momentum=.85, max_momentum=.95)
    return opt, sched


def step(model, opt, sched, sample):
    opt.zero_grad(set_to_none=True)
    loss, _, _ = det.trainer.model_fn_decorator()(model, sample)
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Nonfinite loss {sample['frame_id']}")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
    opt.step()
    sched.step()
    return float(loss.detach())
