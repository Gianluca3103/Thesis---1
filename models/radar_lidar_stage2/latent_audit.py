"""Measure Stage II latent values, with separate forward and DDIM contributions."""

from __future__ import annotations

import csv
import json

import numpy as np
import torch


class LatentAudit:
    def __init__(self, output, schedule, training):
        self.output = output
        self.schedule = schedule
        self.scale = float(training["latent_scale"])
        self.x0_clip = float(training.get("x0_clip", 2.0))
        self.seed = training["seed"]
        self.prediction_type = training.get("prediction_type", "epsilon")
        self.steps = torch.linspace(
            999, 0, training["validation_steps"], device=schedule.device
        ).round().long().tolist()
        self.moments = {}
        self.frames = []

    def measure(self, name, values, timestep=-1):
        if not len(values):
            return
        values = values.detach().float()
        minimum, maximum = torch.aminmax(values, dim=0)
        batch = torch.stack([
            values.sum(0, dtype=torch.float64),
            values.abs().sum(0, dtype=torch.float64),
            values.square().sum(0, dtype=torch.float64),
            minimum, maximum,
        ]).cpu().numpy()
        if not np.isfinite(batch).all():
            raise FloatingPointError(f"Nonfinite {name} tensor at t={timestep}")
        key = (name, timestep)
        count, moments = self.moments.get(key, (0, None))
        if moments is not None:
            batch[:3] += moments[:3]
            batch[3] = np.minimum(batch[3], moments[3])
            batch[4] = np.maximum(batch[4], moments[4])
        self.moments[key] = count + len(values), batch

    @torch.no_grad()
    def add(self, frame, prepared, model, sample):
        _, sites, clean, clean_present, faulty, faulty_present, radar, _, _ = prepared
        positions = torch.linspace(0, len(sites) - 1, min(len(sites), 16),
                                   device=sites.device).long()
        samples = {
            "sites_bxyz": sites[positions].cpu().numpy(),
            "clean_present": clean_present[positions].cpu().numpy(),
            "faulty_present": faulty_present[positions].cpu().numpy(),
            "timesteps": np.asarray(self.steps),
        }

        def record(name, values, timestep=-1):
            self.measure(name, values, timestep)
            key = name if timestep < 0 else f"{name}_t{timestep:03d}"
            samples[key] = values[positions].detach().cpu().numpy()

        clean_scaled, faulty_scaled = clean / self.scale, faulty / self.scale
        for name, raw, normalized, present in (
            ("clean_lidar", clean, clean_scaled, clean_present),
            ("faulty_lidar", faulty, faulty_scaled, faulty_present),
        ):
            record(f"{name}_before_divisor", raw)
            record(f"{name}_after_divisor", normalized)
            if present.any():
                self.measure(f"{name}_before_divisor_present", raw[present])
                self.measure(f"{name}_after_divisor_present", normalized[present])
        record("radar_before_layernorm", radar)
        record("radar_after_layernorm", model.fusion.radar_adapter[0](radar))
        compressor = getattr(model, "latent_compressor", None)
        if compressor is not None:
            clean_scaled = compressor(clean_scaled)
            record("clean_lidar_diffusion_latent", clean_scaled)

        # Fix the Gaussian sample across forward timesteps so only the schedule changes.
        generator = torch.Generator(device=clean.device).manual_seed(self.seed + int(frame))
        epsilon = torch.randn(clean_scaled.shape, device=clean.device, dtype=clean.dtype,
                              generator=generator)
        record("forward_epsilon", epsilon)
        for t in self.steps:
            alpha = self.schedule[t]
            signal = alpha.sqrt() * clean_scaled
            noise = (1 - alpha).sqrt() * epsilon
            record("forward_signal", signal, t)
            record("forward_noise", noise, t)
            record("forward_xt", signal + noise, t)

        step = 0
        next_signal = next_noise = None

        def trace(*inputs):
            nonlocal step, next_signal, next_noise
            xt, t = inputs[1], self.steps[step]
            if int(inputs[-1][0]) != t:
                raise RuntimeError("Sampler timestep differs from the audit")
            if step == 0:
                next_signal, next_noise = torch.zeros_like(xt), xt
            torch.testing.assert_close(next_signal + next_noise, xt)
            record("rollout_input_xt", xt, t)
            record("rollout_input_signal", next_signal, t)
            record("rollout_input_noise", next_noise, t)

            prediction = model(*inputs)
            alpha = self.schedule[t]
            if self.prediction_type == "x0":
                x0 = prediction
            else:
                x0 = (xt - (1 - alpha).sqrt() * prediction) / alpha.sqrt()
            clipped = x0.clamp(-self.x0_clip, self.x0_clip)
            record("rollout_x0_before_clamp", x0, t)
            record("rollout_x0_after_clamp", clipped, t)
            step += 1
            if step < len(self.steps):
                next_alpha = self.schedule[self.steps[step]]
                residual = ((xt - alpha.sqrt() * clipped) / (1 - alpha).sqrt()
                            if self.prediction_type == "x0" else prediction)
                next_signal = next_alpha.sqrt() * clipped
                next_noise = (1 - next_alpha).sqrt() * residual
            return prediction

        trace.diffusion_channels = clean_scaled.shape[1]
        denoised = sample(trace, sites, faulty_scaled, faulty_present, radar, self.schedule,
                          [frame], steps=len(self.steps), seed=self.seed, gradient_steps=0,
                          prediction_type=self.prediction_type, x0_clip=self.x0_clip)
        if step != len(self.steps):
            raise RuntimeError("Sampler did not run all audited steps")
        expander = getattr(model, "latent_expander", None)
        if expander is not None:
            denoised = expander(denoised)
        record("decoder_input_after_rescale", denoised * self.scale)
        np.savez_compressed(self.output / f"{frame}_latent_values.npz", **samples)
        self.frames.append(frame)

    def finish(self, checkpoint, epoch):
        if not self.frames:
            raise ValueError("Selected frames have no active radar-gated latent sites")
        columns = ["tensor", "timestep", "channel", "sites", "mean", "mean_abs", "rms",
                   "std", "min", "max"]
        summary = []
        with (self.output / "latent_stats.csv").open("w", newline="", encoding="utf-8") as file:
            csv_output = csv.writer(file)
            csv_output.writerow(columns)
            for (name, timestep), (sites, values) in self.moments.items():
                total, absolute, squared, minimum, maximum = values
                channels = ["all", *range(len(total))]
                mean = np.r_[total.mean(), total] / sites
                mean_abs = np.r_[absolute.mean(), absolute] / sites
                power = np.r_[squared.mean(), squared] / sites
                rms = np.sqrt(power)
                std = np.sqrt(np.maximum(power - mean**2, 0))
                stats = zip(channels, mean, mean_abs, rms, std,
                            np.r_[minimum.min(), minimum], np.r_[maximum.max(), maximum],
                            strict=True)
                for channel, *numbers in stats:
                    row = [name, "" if timestep < 0 else timestep, channel, sites, *map(float, numbers)]
                    csv_output.writerow(row)
                    if channel == "all":
                        summary.append(dict(zip(columns, row, strict=True)))
        metadata = dict(checkpoint=str(checkpoint), epoch=epoch, frames=self.frames,
                        latent_scale=self.scale, x0_clip=self.x0_clip, timesteps=self.steps,
                        alpha_bars={t: float(self.schedule[t]) for t in self.steps},
                        prediction_type=self.prediction_type, pooled=summary)
        (self.output / "latent_summary.json").write_text(json.dumps(metadata, indent=2),
                                                         encoding="utf-8")
        print(f"Epoch {epoch} · latent divisor {self.scale:g} · {len(self.frames)} frames")
        for row in summary:
            suffix = "" if row["timestep"] == "" else f" t={row['timestep']:3d}"
            print(f"{row['tensor']}{suffix} | mean |value|={row['mean_abs']:.6g} "
                  f"RMS={row['rms']:.6g}")
        print(f"Audit saved to {self.output}")
