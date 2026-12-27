"""Optional AURA stride-one input preparation. The denoiser and decoder are unchanged."""

from typing import NamedTuple

import torch

from models.radar_lidar_stage2.minkowski_completion import gather_codes
from models.radar_lidar_stage2.sparse_geometry import GRID, voxel_indices_in_grid
from models.radar_lidar_stage2.fine_grid_latent import FINE_CHANNELS, FINE_GRID


_X, _Y, _Z = GRID.shape_zyx[::-1]


class RadarSites(NamedTuple):
    coords: torch.Tensor     # All filtered radar VoxelNet sites, in BXYZ order
    features: torch.Tensor   # Frozen 256-channel codes
    direct: torch.Tensor     # Gate-aligned codes (zero columns in R1)


def radar_inputs(source, features, parents, context):
    if context == "R1":
        direct = features.new_empty((len(parents), 0))
    else:
        direct = gather_codes(source, features, parents)[0]
    return RadarSites(source, features, direct) if context else direct


def _keys(bxyz):
    b, x, y, z = bxyz.long().unbind(1)
    return ((b * _X + x) * _Y + y) * _Z + z


def _point_keys(rows, name, device):
    xyz = [row[name].to(device, non_blocking=True) for row in rows]
    batch = torch.cat([torch.full((len(points),), i, dtype=torch.long, device=device)
                       for i, points in enumerate(xyz)])
    valid, cells = voxel_indices_in_grid(torch.cat(xyz))
    x, y, z = cells.unbind(1)
    return ((batch[valid] * _X + x) * _Y + y) * _Z + z


def _cells(keys):
    # Sorting a single integer preserves torch.unique(..., dim=0)'s BXYZ order.
    keys = torch.unique(keys, sorted=True)
    xy = keys // _Z
    bx = xy // _Y
    return torch.stack((bx // _X, bx % _X, xy % _Y, keys % _Z), 1).int()


def _present(keys, query, batch_size):
    # One byte per physical voxel, with no dense feature grid.
    mask = torch.zeros(batch_size * _X * _Y * _Z, dtype=torch.bool, device=keys.device)
    mask.index_fill_(0, keys, True)
    return mask[query]


class FastInputs:
    """Only for the frozen fine-grid AURA voxel encoders with no augmentation."""

    def __init__(self, conditioner, *, batched=False):
        if not (conditioner.fine_grid and conditioner.shared_grid and
                (conditioner.lidar_model is None or conditioner.lidar_model.fine_grid)
                and conditioner.radar_model.grid == FINE_GRID):
            raise ValueError("Fast inputs require the native-grid AURA encoders")
        self.encoder = conditioner
        self.batched = batched

    @torch.no_grad()
    def scene_maps(self, rows, device):
        # No clean points, gate coordinates or labels enter the context codec.
        cells = _cells(_point_keys(rows, "faulty_xyz", device))
        coords, latent = self.encoder.lidar_model(cells)
        return self.encoder.scene_codec.encode(coords, latent, len(rows))

    def _radar(self, rows, parents):
        context = getattr(self.encoder, "radar_context", None)
        clouds = [row["filtered_radar"].to(parents.device, non_blocking=True) for row in rows]
        encode = self.encoder.radar_model.encoder
        if self.batched:
            # The encoder uses batch IDs in its voxel keys and its sparse convolutions.
            points = torch.nn.utils.rnn.pad_sequence(clouds, batch_first=True)
            lengths = parents.new_tensor([len(r) for r in clouds])
            valid = torch.arange(points.shape[1], device=parents.device)[None] < lengths[:, None]
            sites = encode(points, valid)
            return radar_inputs(sites.coords[:, [0, 3, 2, 1]], sites.features, parents, context)
        # Preserve the original encoder launch shapes but do just one sparse join.
        coords, features = [], []
        for i, cloud in enumerate(clouds):
            sites = encode(cloud[None], torch.ones((1, len(cloud)), dtype=torch.bool, device=parents.device))
            source = sites.coords[:, [0, 3, 2, 1]]
            source[:, 0] = i
            coords.append(source)
            features.append(sites.features)
        return radar_inputs(torch.cat(coords), torch.cat(features), parents, context)

    @torch.no_grad()
    def prepare_fine_batch(self, rows, autoencoder, device, training_target):
        if autoencoder.latent_stride != 1:
            raise ValueError("Expected stride-one LiDAR decoder")
        parts = []
        for i, row in enumerate(rows):
            zyx = row["fine_zyx"].to(device=device, dtype=torch.int32, non_blocking=True)
            parts.append(torch.cat((zyx.new_full((len(zyx), 1), i), zyx.flip(1)), 1))
        parents = torch.cat(parts)
        if not len(parents):
            return None
        faulty = _point_keys(rows, "faulty_xyz", device)
        if not len(faulty):
            raise RuntimeError("Expected nonempty faulty LiDAR")
        observed = _present(faulty, _keys(parents), len(rows))
        radar = self._radar(rows, parents)
        # FineVoxelEncoder never adds sites. With zero overlap gather_codes
        # necessarily returns only zero features and false presence flags.
        if (self.encoder.lidar_model is not None and not hasattr(self.encoder, "scene_codec")
                and observed.any()):
            source, codes = self.encoder.lidar_model(_cells(faulty))
            lidar, present = gather_codes(source, codes, parents)
        else:
            codes = radar.features if isinstance(radar, RadarSites) else radar
            lidar = codes.new_zeros((len(parents), FINE_CHANNELS))
            present = observed
        target = clean_present = None
        if training_target:
            clean = _cells(_point_keys(rows, "radar_target_xyz", device))
            latent = autoencoder.encode(clean)
            target, clean_present = gather_codes(latent.C, latent.F, parents)
        return (parents, parents, target, clean_present, lidar, present, radar,
                clean_present, observed)

    @staticmethod
    def occupied(rows, fine, device, name):
        return _present(_point_keys(rows, name, device), _keys(fine), len(rows))

    @staticmethod
    def clean_cells(rows, device):
        return _cells(_point_keys(rows, "radar_target_xyz", device))


def check_equivalence(train, val, decoder, model, alpha, device, args, candidate):
    """Run before the timed trial with the real frozen checkpoints. No optimizer step."""
    from scripts.train_stage2_minkowski_completion import _epoch, _evaluate, _losses, _prepare
    from scripts.aura_ij import MSE_KEYS
    zero_latent = getattr(args, "zero_latent", False)
    occupancy_only = zero_latent or getattr(args, "occupancy_only", False)
    connected = getattr(args, "connected", False)

    def samples(dataset, batch):
        size = min(args.batch_size, len(dataset))
        return [dataset[(batch + i * len(dataset) // size) % len(dataset)] for i in range(size)]

    def backward(rows, encoder):
        model.zero_grad(set_to_none=True)
        torch.manual_seed(args.seed)
        mse, bce, _ = _losses(
            rows, decoder, model, alpha, device, latent_scale=args.latent_scale,
            rollout_steps=args.rollout_steps, gradient_steps=args.gradient_steps,
            connected=connected, seed=args.seed + 1, generated_bce=True,
            deterministic_noise=False, conditioner=encoder, forward_timestep=args.forward_timestep,
            forward_min_timestep=getattr(args, "forward_min_timestep", 0),
            occupied_weight=getattr(args, "occupied_weight", 1.),
            zero_latent=zero_latent, occupancy_only=occupancy_only,
            activation_checkpoint=args.activation_checkpoint, prediction_type=args.prediction_type,
            x0_clip=args.x0_clip, remove_ground=True)
        (args.mse_weight * mse + args.bce_weight * bce).backward()
        grads = {k: p.grad.detach().cpu().clone() for k, p in model.named_parameters() if p.grad is not None}
        model.zero_grad(set_to_none=True)
        return torch.stack((mse, bce)).detach().cpu(), grads

    def close(a, b):
        torch.testing.assert_close(a, b, atol=2e-5, rtol=1e-4)

    model.train()
    if hasattr(model, "k_recompute"):
        # Isolate the rollout optimization. Use exactly the same frozen inputs on both sides.
        policy = model.k_reuse, model.k_recompute
        for i in range(2):
            rows = samples(train, i)
            try:
                model.k_reuse, model.k_recompute = False, 4
                ref_losses, ref_grad = backward(rows, candidate)
            finally:
                model.k_reuse, model.k_recompute = policy
            losses, grad = backward(rows, candidate)
            close(ref_losses, losses)
            close(ref_grad, grad)
        print("Matched sampled K losses and parameter gradients against full recomputation")
        return

    original = candidate.encoder
    for i in range(2):
        rows = samples(train, i)
        expected = tuple(v.cpu() if v is not None else None for v in _prepare(
            rows, decoder, device, training_target=not occupancy_only, conditioner=original))
        actual = _prepare(rows, decoder, device, training_target=not occupancy_only, conditioner=candidate)
        for ref, out in zip(expected, actual):
            close(ref, out.cpu() if out is not None else None)
        del actual, expected
        ref_losses, ref_grad = backward(rows, original)
        losses, grad = backward(rows, candidate)
        close(ref_losses, losses)
        close(ref_grad, grad)

    batches = [samples(val, i) for i in range(4)]
    if not occupancy_only and not connected:
        forward = _epoch(batches, decoder, model, None, alpha, device, args, 1,
                         label="Reference x0", conditioner=original)
    reference = _evaluate(batches, decoder, model, alpha, device, args, threshold=.5, split="val",
                          conditioner=original, include_bce=True, include_forward_mse=connected)
    joint = _evaluate(batches, decoder, model, alpha, device, args, threshold=.5, split="val",
                      conditioner=candidate, include_bce=True, include_forward_mse=not occupancy_only)
    if not occupancy_only:
        key = MSE_KEYS[args.prediction_type]
        close((reference if connected else forward)[key], joint[key])
    for key in ("validation_generated_bce", "validation_occupied_bce", "validation_empty_bce"):
        close(reference[key], joint[key])
    for key in ("missing_cell_additions", "validation_occupied_voxels", "validation_empty_voxels"):
        if reference[key] != joint[key]:
            raise AssertionError(f"Different validation counts for {key}")
    print("Matched sampled encoder outputs, losses and gradients within tolerance, exact IoU counts identical")
