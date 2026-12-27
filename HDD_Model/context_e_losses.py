"""Training objectives for four controlled Context E experiments."""

import torch

VARIANTS = ("progressive", "gradnorm", "progressive_gradnorm", "mse5")
PROGRESSIVE = (0., .1, .2, .7)
ALPHA = 1.5
WEIGHT_LR = .001


def configure(name, model, options, identity):
    if name not in VARIANTS or not getattr(model, "supervise_each_x0", False):
        raise ValueError("These experiments require the four-step Context E denoiser")
    progressive = name in ("progressive", "progressive_gradnorm")
    adaptive = name in ("gradnorm", "progressive_gradnorm")
    model.progressive_wbce = progressive
    options.mse_weight = 5. if name == "mse5" else 1.
    options.gradnorm = adaptive
    training = identity["training"]
    training.update(loss_trial=name, mse_weight=options.mse_weight,
                    x0_mse_step_weights=[.25 * options.mse_weight] * 4,
                    wbce_step_weights=list(PROGRESSIVE) if progressive else [0., 0., 0., 1.],
                    loss_on="mean_x0_all_steps_" + ("progressive" if progressive else "final") + "_wbce")
    if adaptive:
        training["gradnorm"] = dict(alpha=ALPHA, lr=WEIGHT_LR, shared="latent_expander.weight",
                                    initial_weights=[1., 1.], normalization=2.)


class GradNorm:
    """Balance mean x0 MSE and the complete occupancy objective per optimizer step.

    Use the last shared projection. Detach task gradient norms so the auxiliary
    weight optimizer never differentiates through the network's backward graph.
    """

    def __init__(self):
        self.weights = torch.nn.Parameter(torch.ones(2, device="cpu"))
        self.optimizer = torch.optim.Adam([self.weights], lr=WEIGHT_LR)
        self.initial = None
        self.pending = None

    def state_dict(self):
        return dict(weights=self.weights.detach().clone(), initial=self.initial,
                    optimizer=self.optimizer.state_dict())

    def load_state_dict(self, saved):
        with torch.no_grad():
            self.weights.copy_(saved["weights"])
        self.initial = saved["initial"]
        self.optimizer.load_state_dict(saved["optimizer"])
        self.pending = None

    def begin(self):
        # Also clears partial gradients before an OOM retry.
        self.pending = None
        return self.weights.detach().tolist()

    def collect(self, shared, mse, wbce):
        # Correct for microbatches: sum the signed gradients of the already
        # normalized parts before taking norms, as for a single full batch.
        if self.pending is None:
            self.pending = torch.zeros((2, *shared.shape), device=shared.device, dtype=torch.float32)
        for i, loss in enumerate((mse, wbce)):
            if loss.requires_grad:
                gradient, = torch.autograd.grad(loss, shared, retain_graph=True)
                self.pending[i].add_(gradient.detach())

    def advance(self, mse, wbce):
        norms = torch.linalg.vector_norm(self.pending.flatten(1), dim=1).cpu()
        self.pending = None
        losses = torch.tensor([mse, wbce], dtype=torch.float32, device="cpu")
        if not torch.isfinite(norms).all() or not torch.isfinite(losses).all():
            raise FloatingPointError("Nonfinite GradNorm losses or gradients")
        if (losses <= 0).any() or (norms == 0).any():
            return
        if self.initial is None:
            self.initial = losses.clone()
        rates = losses / self.initial
        weighted_norms = self.weights * norms
        targets = weighted_norms.detach().mean() * (rates / rates.mean()).pow(ALPHA)
        self.optimizer.zero_grad(set_to_none=True)
        (weighted_norms - targets).abs().sum().backward()
        self.optimizer.step()
        with torch.no_grad():
            self.weights.clamp_(min=1e-4)
            self.weights.mul_(2. / self.weights.sum())
