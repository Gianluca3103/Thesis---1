"""Independent REL implementation. See docs/vod_rel_b.md for implementation choices.

Sparse feature rows are always sorted by (batch, z, y, x). Integer topology
is detached. Physical positions in PGCA remain differentiable w.r.t. VLG.
"""
from itertools import product
import math
import torch
from torch import nn
import torch.nn.functional as F

EXTENT = (0., -25.6, -3., 51.2, 25.6, 2.)
GRID = (24, 320, 320)  # z, y, x. Exactly divisible by all three strides.
WIDTHS = (32, 64, 128)


def pack(bzyx, shape):
    z, y, x = shape
    b, k, j, i = bzyx.unbind(-1)
    return ((b*z+k)*y+j)*x+i


def unpack(key, shape):
    z, y, x = shape
    return torch.stack((key//(z*y*x), key//(y*x)%z, key//x%y, key%x), -1)


def average(keys, features):
    keys, inverse, counts = torch.unique(keys, sorted=True, return_inverse=True, return_counts=True)
    total = features.new_zeros(len(keys), features.size(1)).index_add_(0, inverse, features)
    return keys, total/counts[:, None].to(features.dtype)


def indices(xyz, shape):
    lo = xyz.new_tensor(EXTENT[:3])
    hi = xyz.new_tensor(EXTENT[3:])
    dims = xyz.new_tensor(shape[::-1])
    valid = ((xyz >= lo) & (xyz < hi)).all(1)
    # Clamp only for round-off just below an upper face. Out-of-range rows are dropped.
    cell = ((xyz-lo)*dims/(hi-lo)).floor().clamp_min(0).minimum(dims-1)
    return cell.long().flip(1), valid


def positions(coords, shape, dtype):
    xyz = coords[:, 1:].flip(1).to(dtype)
    lo = xyz.new_tensor(EXTENT[:3])
    step = (xyz.new_tensor(EXTENT[3:])-lo)/xyz.new_tensor(shape[::-1])
    return lo+(xyz+.5)*step


def voxelize(points, shape):
    xyz = points[:, 1:4]
    cells, valid = indices(xyz, shape)
    coords = torch.cat((points[:, :1].long(), cells), 1)
    keys, feats = average(pack(coords[valid], shape), points[valid, 1:])
    return unpack(keys, shape), feats


class SafeBN(nn.BatchNorm1d):
    def forward(self, x):
        if self.training and len(x) < 2:
            return F.batch_norm(x, self.running_mean, self.running_var, self.weight, self.bias,
                                training=False, eps=self.eps)
        return super().forward(x)


class SparseStage(nn.Module):
    """Learned 2³ stride-two convolution followed by a 3³ submanifold block.

    Gather-and-matmul implements the kernels directly, without depending on
    a particular spconv binary. Empty voxels never get feature rows.
    """
    def __init__(self, cin, width):
        super().__init__()
        self.down = nn.Sequential(nn.Linear(8*cin, width, bias=False), SafeBN(width), nn.ReLU())
        self.mix = nn.Sequential(nn.Linear(27*width, width, bias=False), SafeBN(width))
        self.register_buffer("delta", torch.tensor(list(product((-1, 0, 1), repeat=3))))

    def forward(self, c, f, shape, batch):
        child = (c[:, 1]%2)*4+(c[:, 2]%2)*2+c[:, 3]%2
        parent = torch.cat((c[:, :1], c[:, 1:]//2), 1)
        keys, inv = torch.unique(pack(parent, shape), sorted=True, return_inverse=True)
        slots = f.new_zeros(8*len(keys), f.size(1))
        slots.index_copy_(0, inv*8+child, f)
        f = self.down(slots.view(len(keys), 8*f.size(1)))
        c = unpack(keys, shape)
        # Border padding prevents wraparound in x, y, z and between scenes.
        z, y, x = shape
        padded = (z+2, y+2, x+2)
        offsets = (self.delta[:, 0]*(y+2)+self.delta[:, 1])*(x+2)+self.delta[:, 2]
        center = pack(c+c.new_tensor([0, 1, 1, 1]), padded)
        lookup = c.new_zeros(batch*math.prod(padded))
        lookup[center] = torch.arange(1, len(c)+1, device=f.device)
        neighbors = lookup[center[:, None]+offsets]
        tiles = F.pad(f, (0, 0, 1, 0))[neighbors].flatten(1)
        return c, F.relu(f+self.mix(tiles))


@torch.no_grad()
def knn(q, k, count, radius=None):
    """Exact, memory-bounded search for one scene. Inputs are in the same units."""
    if not len(k) or not len(q):
        return q.new_empty((len(q), 0), dtype=torch.long), q.new_empty((len(q), 0), dtype=torch.bool)
    width = min(len(k), count)
    ids, masks = [], []
    for part in q.split(max(1, 4194304//len(k))):
        dist = torch.cdist(part, k, compute_mode="donot_use_mm_for_euclid_dist")
        d, i = dist.topk(width, largest=False, sorted=False)
        ids.append(i)
        masks.append(d <= radius if radius is not None else torch.ones_like(d, dtype=torch.bool))
    return torch.cat(ids), torch.cat(masks)


def scenes(lc, rc, batch):
    sizes = [torch.bincount(c[:, 0], minlength=batch) for c in (lc, rc)]
    a = b = 0
    for nl, nr in torch.stack(sizes, 1).tolist():
        yield slice(a, a+nl), slice(b, b+nr)
        a, b = a+nl, b+nr


class InitialFusion(nn.Module):
    """3D-LRF-style LiDAR queries and local radar values at stage I."""
    def __init__(self, width):
        super().__init__()
        self.value = nn.Linear(width, width, bias=False)

    def forward(self, lc, lf, rc, rf, batch):
        values = self.value(rf)
        out = []
        for l, r in scenes(lc, rc, batch):
            if not len(rf[r]) or not len(lf[l]):
                out.append(lf[l])
                continue
            idx, mask = knn(lc[l, 1:].float(), rc[r, 1:].float(), 64, 8.)
            score = torch.bmm(rf[r][idx], lf[l].unsqueeze(-1)).squeeze(-1)
            att = score.masked_fill(~mask, torch.finfo(score.dtype).min).softmax(1)*mask
            out.append(lf[l]+torch.bmm(att[:, None], values[r][idx]).squeeze(1))
        return torch.cat(out)


class VirtualFusion(nn.Module):
    """REL equations 1–8. VLG, position-guided cross-attention, then AFF."""
    def __init__(self, width, count):
        super().__init__()
        self.count = count
        self.vlg = nn.Sequential(nn.Linear(width, width), SafeBN(width), nn.ReLU(),
                                 nn.Linear(width, width), SafeBN(width), nn.ReLU(),
                                 nn.Linear(width, width+3))
        # Start near the radar voxel. Offsets are unconstrained in metres.
        nn.init.normal_(self.vlg[-1].weight, std=.01)
        nn.init.zeros_(self.vlg[-1].bias)
        self.position = nn.Linear(3, width)
        self.score = nn.Sequential(nn.Linear(width, width), nn.ReLU())
        self.value = nn.Linear(width, width)
        self.local = nn.Sequential(nn.Linear(2*width, width), nn.ReLU(),
                                   nn.Linear(width, width), nn.Sigmoid())
        self.global_gate = nn.Sequential(nn.Linear(width, width), nn.ReLU(),
                                         nn.Linear(width, width), nn.Sigmoid())

    def attend(self, xyz, virtual, real_xyz, real):
        if not len(real) or not len(virtual):
            return virtual
        idx, _ = knn(xyz, real_xyz, self.count)
        pos = self.position(xyz[:, None]-real_xyz[idx])
        logits = self.score(virtual[:, None]-real[idx]+pos)
        att = (logits/math.sqrt(real.size(1))).softmax(dim=1)
        return (att*(self.value(real)[idx]+pos)).sum(1)

    def merge(self, lc, lf, vc, vf, shape, batch):
        # Average virtual-to-virtual collisions before blending common cells.
        lk = pack(lc, shape)
        vk, vf = average(pack(vc, shape), vf)
        keys, inv = torch.unique(torch.cat((lk, vk)), sorted=True, return_inverse=True)
        a, b = inv[:len(lk)], inv[len(lk):]
        left = lf.new_zeros(len(keys), lf.size(1)).index_copy_(0, a, lf)
        right = vf.new_zeros(len(keys), vf.size(1)).index_copy_(0, b, vf)
        both = torch.bincount(inv, minlength=len(keys)) == 2
        w = self.local(torch.cat((left[both], right[both]), 1))
        merged = left+right
        merged[both] = w*left[both]+(1-w)*right[both]
        coords = unpack(keys, shape)
        ids = coords[:, 0]
        total = merged.new_zeros(batch, merged.size(1)).index_add_(0, ids, merged)
        mean = total/torch.bincount(ids, minlength=batch)[:, None].clamp_min(1)
        return coords, merged*self.global_gate(mean)[ids]

    def forward(self, lc, lf, rc, rf, shape, batch):
        offsets = self.vlg(rf)
        xyz = positions(rc, shape, rf.dtype)+offsets[:, :3]
        virtual = rf+offsets[:, 3:]
        real_xyz = positions(lc, shape, lf.dtype)
        enhanced = torch.cat([self.attend(xyz[r], virtual[r], real_xyz[l], lf[l])
                              for l, r in scenes(lc, rc, batch)])
        cells, valid = indices(xyz.detach(), shape)
        vc = torch.cat((rc[:, :1], cells), 1)
        return self.merge(lc, lf, vc[valid], enhanced[valid], shape, batch)


class BEV(nn.Module):
    """One sparse pointwise projection, height concatenation and learned upsampling."""
    def __init__(self, width, height, scale, out):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(width, 8, bias=False), SafeBN(8), nn.ReLU())
        self.encode = nn.Sequential(nn.Conv2d(height*8, out, 3, padding=1, bias=False),
                                    nn.BatchNorm2d(out), nn.ReLU(),
                                    nn.ConvTranspose2d(out, out, scale, stride=scale, bias=False),
                                    nn.BatchNorm2d(out), nn.ReLU())

    def forward(self, c, f, shape, batch):
        z, y, x = shape
        flat = f.new_zeros(batch*z*y*x, 8).index_copy_(0, pack(c, shape), self.project(f))
        plane = flat.view(batch, z, y, x, 8).permute(0, 1, 4, 2, 3).reshape(batch, z*8, y, x)
        return self.encode(plane)


class Backbone(nn.Module):
    def __init__(self, shape=GRID, widths=WIDTHS, bev=64):
        super().__init__()
        if len(widths) != 3 or any(n%8 for n in shape):
            raise ValueError("Expected three strides of two")
        self.grid = shape
        self.output_channels = 6*bev
        def branch(cin):
            return nn.ModuleList(SparseStage(a, b) for a,b in zip((cin,)+widths[:2], widths))
        self.lidar = branch(4)
        self.radar = branch(7)
        self.first = InitialFusion(widths[0])
        self.virtual = nn.ModuleList([VirtualFusion(widths[1], 16), VirtualFusion(widths[2], 8)])
        self.bev = nn.ModuleList(BEV(w, shape[0]//(2**(i+1)), 2**i, bev)
                                 for i, w in enumerate(widths) for _ in range(2))

    def forward(self, lidar, radar, batch):
        shape = self.grid
        lc, lf = voxelize(lidar, shape)
        rc, rf = voxelize(radar, shape)
        maps = []
        for i in range(3):
            shape = tuple(n//2 for n in shape)
            lc, lf = self.lidar[i](lc, lf, shape, batch)
            rc, rf = self.radar[i](rc, rf, shape, batch)
            maps.append(self.bev[2*i](lc, lf, shape, batch))
            if i:
                lc, lf = self.virtual[i-1](lc, lf, rc, rf, shape, batch)
            else:
                lf = self.first(lc, lf, rc, rf, batch)
            maps.append(self.bev[2*i+1](lc, lf, shape, batch))
        return torch.cat(maps, 1)
