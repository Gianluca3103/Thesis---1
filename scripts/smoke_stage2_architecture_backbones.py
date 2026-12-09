"""CUDA forward/backward, site, isolation, and reverse-sampler preflight."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from models.radar_lidar_stage2.benchmark_backbones import (
    ARCHITECTURES, SHARED_GRID_SPCONV, build_backbone, hilbert_indices,
)
from models.radar_lidar_stage2.minkowski_completion import SparseLatentDenoiser
from models.radar_lidar_stage2.sparse_residual import cosine_alpha_bars
from scripts.train_stage2_minkowski_completion import _sample


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capacity", type=Path)
    parser.add_argument("--architectures", nargs="+", choices=(*ARCHITECTURES, SHARED_GRID_SPCONV),
                        default=ARCHITECTURES)
    args = parser.parse_args()
    choices = (json.loads(args.capacity.read_text(encoding="utf-8"))
               if args.capacity else {})
    if not torch.cuda.is_available():
        raise RuntimeError("The benchmark smoke test needs CUDA")
    device = torch.device("cuda")
    cube = torch.cartesian_prod(*[torch.arange(8, device=device)] * 3)
    if len(torch.unique(hilbert_indices(cube, bits=3))) != len(cube):
        raise RuntimeError("Hilbert serialization collides on an 8-cube")
    parents = torch.tensor([
        [0, 0, 0, 0], [0, 2, 0, 0], [0, 4, 2, 0], [0, 6, 2, 2],
        [1, 0, 0, 0], [1, 2, 0, 0], [1, 4, 2, 0]],
        device=device, dtype=torch.int32)
    alpha = cosine_alpha_bars(device=device)
    for architecture in args.architectures:
        print(f"Testing {architecture} on CUDA", flush=True)
        torch.manual_seed(3103)
        model = build_backbone(
            architecture,
            width=choices.get(architecture, {}).get("width")).to(device)
        noisy = torch.randn((len(parents), 64), device=device)
        faulty = torch.randn_like(noisy)
        radar_width = 64 if architecture == SHARED_GRID_SPCONV else 768
        radar = torch.randn((len(parents), radar_width), device=device)
        present = torch.tensor([1, 0, 1, 1, 0, 1, 0], device=device,
                               dtype=torch.bool)
        timestep = torch.tensor([100, 800], device=device)
        model.train()
        output = model(parents, noisy, faulty, radar, present, timestep)
        if output.shape != noisy.shape or not torch.isfinite(output).all():
            raise RuntimeError(f"{architecture}: invalid noise prediction")
        F.mse_loss(output, noisy).backward()
        gradients = [parameter.grad for parameter in model.parameters()
                     if parameter.grad is not None]
        if (not gradients or any(not torch.isfinite(value).all() for value in gradients)
                or not any(bool(value.abs().sum() > 0) for value in gradients)):
            raise RuntimeError(f"{architecture}: invalid or zero gradients")
        model.eval()
        with torch.no_grad():
            if architecture == "minkowski_unet":
                original = SparseLatentDenoiser().to(device).eval()
                original.load_state_dict(model.state_dict())
                old_output = original(parents, noisy, faulty, radar,
                                      present, timestep)
                if not torch.allclose(old_output, output.detach(),
                                      rtol=1e-5, atol=1e-5):
                    raise RuntimeError("Refactored Minkowski forward differs")
                old_sample = _sample(original, parents, faulty, present,
                                     radar, alpha, ["00001", "00002"],
                                     steps=4, seed=3103, gradient_steps=0)
                new_sample = _sample(model, parents, faulty, present,
                                     radar, alpha, ["00001", "00002"],
                                     steps=4, seed=3103, gradient_steps=0)
                if not torch.allclose(old_sample, new_sample,
                                      rtol=1e-5, atol=1e-5):
                    raise RuntimeError("Refactored Minkowski sampler differs")
                del original
            zero = model(parents, noisy, torch.zeros_like(faulty),
                         torch.zeros_like(radar),
                         torch.zeros_like(present), timestep)
            if not torch.isfinite(zero).all():
                raise RuntimeError(f"{architecture}: empty conditioning failed")
            alone = model(parents[:4].clone(), noisy[:4], faulty[:4],
                          radar[:4], present[:4], timestep[:1])
            together = model(parents, noisy, faulty, radar, present, timestep)
            if not torch.allclose(alone, together[:4], rtol=2e-3, atol=2e-3):
                raise RuntimeError(f"{architecture}: scenes mixed during inference")
            altered = model(parents, noisy, faulty, radar, present,
                            torch.tensor([300, 800], device=device))
            if torch.allclose(together[:4], altered[:4]):
                raise RuntimeError(f"{architecture}: timestep was ignored")
            sampled = _sample(model, parents, faulty, present, radar, alpha,
                              ["00001", "00002"], steps=4, seed=3103,
                              gradient_steps=0)
            if sampled.shape != noisy.shape or not torch.isfinite(sampled).all():
                raise RuntimeError(f"{architecture}: reverse sampling failed")
        saved = io.BytesIO()
        torch.save(model.state_dict(), saved)
        saved.seek(0)
        model.load_state_dict(torch.load(saved, weights_only=True))
        print(f"{architecture}: shape, gradients, batch isolation, timestep, "
              f"checkpoint, reverse sampling OK; "
              f"parameters={sum(p.numel() for p in model.parameters()):,}",
              flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
