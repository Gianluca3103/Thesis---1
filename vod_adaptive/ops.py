"""Metric XYZ throughout. Batch-major, then X-major flat keys, Z fastest."""
import torch
from torch import nn
from torch.nn import functional as F

from vod_wide.stage import DIMS, EXTENT

SIZE = DIMS[0]*DIMS[1]*DIMS[2]
STEP = (.2, .2, .25)
CORNERS = tuple((i//4, i//2 % 2, i % 2) for i in range(8))


class AdaptiveHead(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.radius = cfg.radius_m
        self.layers = nn.Sequential(nn.Linear(128, cfg.hidden_dim), nn.SiLU(),
                                    nn.Linear(cfg.hidden_dim, 3))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x0):
        raw = self.layers(x0).float()
        length = torch.linalg.vector_norm(raw, dim=-1, keepdim=True)
        scale = torch.where(length > 1e-6, length.tanh()/length.clamp_min(1e-6),
                            torch.ones_like(length))
        return raw * (self.radius * scale)


def index(batch, ijk):
    x, y, z = ijk.long().unbind(-1)
    return ((batch.long()*DIMS[0]+x)*DIMS[1]+y)*DIMS[2]+z


def splats(points, batch):
    xyz = points.float()
    lo = xyz.new_tensor(EXTENT[:3])
    keep = ((xyz >= lo) & (xyz < xyz.new_tensor(EXTENT[3:]))).all(-1)
    grid = (xyz[keep] - lo)/xyz.new_tensor(STEP)
    batch = batch[keep]
    dims = batch.new_tensor(DIMS)
    # A float32 immediately below an upper edge can round up in the division.
    hard = index(batch, torch.minimum(grid.detach().floor().long(), dims-1))
    base = (grid-.5).floor()
    frac = (grid-.5-base)[:, None, :]
    corners = batch.new_tensor(CORNERS)
    ijk = base.long()[:, None, :] + corners
    inside = ((ijk >= 0) & (ijk < dims)).all(-1)
    weights = torch.where(corners.bool(), frac, 1-frac).prod(-1)
    return keep, hard, index(batch[:, None], ijk), weights, inside


def union(inverse, p, n):
    # At exactly 1, use an explicit certain-hit flag. Avoid log(0) even in backward.
    p = p.float()
    certain = p >= 1
    log_empty = torch.log1p(-torch.where(certain, 0., p))
    total = p.new_zeros(n).scatter_add_(0, inverse, log_empty)
    count = p.new_zeros(n).scatter_add_(0, inverse, certain.float())
    # One saturated input still has derivative product(1-p_other). Two have zero.
    edge = p.new_zeros(n).scatter_add_(0, inverse, torch.where(certain, p-1., 0.))
    return torch.where(count > 0, 1.+(count == 1)*edge*total.exp(), -torch.expm1(total))


def voxelize(points, batch, probs, anchors, missing, measured, variant):
    keep, hard, soft, weights, inside = splats(points, batch)
    p = probs.float()[keep]
    sk = soft[inside]
    domain, inv = torch.unique(torch.cat((hard, sk, anchors, missing, measured)),
                               sorted=True, return_inverse=True)
    hi, si, _, mi, oi = inv.split([len(hard), len(sk), len(anchors), len(missing), len(measured)])
    h = union(hi, p, len(domain))
    if variant == "gradient_separated":
        q = union(si, (weights*p.detach()[:, None])[inside], len(domain))
        occupancy = h + (q-q.detach())
    elif variant == "classic":
        q = union(si, (weights*p[:, None])[inside], len(domain))
        occupancy = h.detach() + (q-q.detach())
    else:
        raise ValueError(variant)
    target = torch.zeros_like(h)
    target[mi] = 1
    valid = torch.ones_like(h, dtype=torch.bool)
    valid[oi] = False
    return domain[valid], occupancy[valid], target[valid]


def wbce(p, y, positive, eps):
    p = p.float()
    # Smooth BOTH endpoints, including hard zero with soft support.
    return -(positive*y*torch.log(eps+(1-2*eps)*p)
             + (1-y)*torch.log(eps+(1-2*eps)*(1-p))).sum()/max(len(p), 1)


def regression(delta, target, band, cfg):
    scale = cfg.normalization_m
    err = F.smooth_l1_loss(delta/scale, target/scale, reduction="none", beta=cfg.beta).mean(-1)
    # Invalid targets use bin 0, discarded from both sums and denominators.
    idx = band.long()+1
    blank = err.new_zeros(len(cfg.weights)+1)
    count = blank.scatter_add(0, idx, torch.ones_like(err))[1:]
    mean = blank.scatter_add(0, idx, err)[1:]/count.clamp_min(1)
    weighted = mean*mean.new_tensor(cfg.weights)
    return weighted.sum(), torch.stack([count, mean, weighted]).detach()


def objective(x0, logits, cells, head, targets, mse, cfg):
    b = cells[:, 0].long()
    anchor = index(b, cells[:, 1:])
    gt, bands, missing, measured = targets
    zero = logits.sum()*0.
    initial = final = zero
    if cfg.initial_bce:
        initial = F.binary_cross_entropy_with_logits(
            logits, (bands == 0).float(), pos_weight=logits.new_tensor(cfg.positive_weight),
            reduction="sum")/max(len(logits), 1)
    output = head(x0)
    if cfg.radius_m:
        delta = output
        offset, detail = regression(delta, gt, bands, cfg)
    else:
        # Exact existing normalized centroid loss and per-axis tanh head.
        half = output.new_tensor(STEP)*.5
        delta = output*half
        pos = bands == 0
        err = F.smooth_l1_loss(output, gt/half, beta=.2, reduction="none").mean(-1)
        n = pos.sum()
        offset = (err*pos).sum()/n.clamp_min(1)
        detail = torch.stack([n, offset, offset]).detach()[:, None]
    if cfg.final_bce:
        xyz = cells[:, 1:].float()
        centers = (xyz+.5)*xyz.new_tensor(STEP) + xyz.new_tensor(EXTENT[:3])
        _, p, y = voxelize(centers+delta, b, logits.sigmoid(), anchor, missing, measured, cfg.ste)
        final = wbce(p, y, cfg.positive_weight, cfg.epsilon)
    total = (cfg.latent_weight*mse + cfg.offset_weight*offset
             + cfg.initial_bce*initial + cfg.final_bce*final)
    return total, delta, torch.stack((total, mse, initial, final, offset)).detach(), detail
