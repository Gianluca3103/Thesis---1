# Ground-free Stage II radar reconstruction

The four-step direct `x0` offset run uses the 64–128–256 SpConv U-Net, latent
divisor 1, the existing sparse radar gate, and frozen radar and LiDAR encoders
and decoder. The original launcher behavior is available without the ablation
options.

## Prepare before training

From the downloaded Ubuntu source checkout, set `BASE` to the project folder
that contains `Cache` and `stage2-clean`. This command only prepares targets and
runs the frozen-autoencoder audit.

```bash
BASE=/mnt/3D10B36523559581/Gianluca \
  SPCONV_LEVELS=3 RADAR_ABLATION=B PREPARE_RADAR_TARGETS=1 \
  bash scripts/run_stage2_fine_grid_ubuntu.sh spconv-divisor1-offset
```

The preparation script prints the validation `autoencoder_audit.json` path
under `$BASE/Cache/radar_ground_targets/val/`. Review the report before
training. It includes occupancy IoU, precision, recall, ground leakage and
mean Euclidean error from the predicted voxel centers to the corresponding
clean non-ground centroids. The frozen decoder predicts occupancy, so the
audit uses voxel centers for its positions. It probes the decoder's normal
empty sibling cells and the clean ground-only cells, with zero codes for
unoccupied candidates. The comparison includes non-ground and full-clean
latent statistics plus the non-ground statistics after division by the
configured latent scale.

After reviewing the audit, run the launcher without `PREPARE_RADAR_TARGETS=1`.
It starts or resumes the selected run and writes both tuned checkpoints.

```bash
BASE=/mnt/3D10B36523559581/Gianluca SPCONV_LEVELS=3 RADAR_ABLATION=B \
  bash scripts/run_stage2_fine_grid_ubuntu.sh spconv-divisor1-offset
```

| Ablation | Clean radar target | Extra ground loss weight |
|---|---|---:|
| A | Full clean LiDAR | 0 |
| B | Non-ground LiDAR | 0 |
| C | Non-ground LiDAR | 0.1 |
| D | Non-ground LiDAR | 0.5 |
| E | Non-ground LiDAR | 1.0 |

A uses a separate prepared target cache. B through E share a cache and a
frozen-autoencoder audit. Each run has its own output directory with a
`_ground_A` through `_ground_E` suffix. For custom settings, point
`RADAR_GROUND_CONFIG` at a file structured like
`configs/stage2_radar_ground_free.json`. JSON works with the standard library.
YAML syntax is also accepted when PyYAML is installed.

## Supervision and scoring

- The offline preparation reuses the clean LiDAR ground-completion plane
  labels and keeps all points inside calibrated VoD object boxes. It records
  frames with a supported fit. The matched A–E comparison scores this same
  labelled subset. A failed fit leaves a frame out of supervised ablation
  scoring. Inference still accepts any valid input frame.
- The frozen LiDAR encoder sees the selected clean points after segmentation
  and voxelization. The cache stores float32, unnormalized codes where
  occupied latents overlap radar sites. It keys those codes by the target
  mode, the encoder hash, and the fixed-frame, fault and gate manifests.
- Ground-only and empty voxels are BCE negatives. Mixed voxels are positive
  and their offsets use the centroid of the non-ground points only. The
  optional penalty averages `softplus(logit)` over all ground-only gate
  cells, independently of the occupancy BCE denominator.
- Validation reports non-ground IoU, precision, recall and F1, ground leakage
  per radar prediction, ground false positives per eligible ground-only
  candidate, and coverage of the missing non-ground voxels in the fault.
  Region IoUs compare non-ground occupancy within the candidate cells whose
  centers lie inside calibrated object, vehicle, pedestrian or cyclist boxes.
  Region IoUs are unavailable on frames without object annotations.
- The in-gate checkpoint in B–E is selected against non-ground ground truth.
  The full-scene checkpoint still compares observed LiDAR plus radar
  additions to the full clean scene. A full-scene improvement can include
  ground cells, so inspect its leakage alongside the IoU gain.
- Add `--ground-layers` to `scripts.view_stage2_radar_checkpoint` to see the
  labelled clean ground, clean non-ground, filtered radar input and radar
  ground leakage along with the reconstructed points. Add
  `--preview-ground-root` with the matching validation ground prediction
  folder to show both heads and their combined reconstruction. A completed
  two-head evaluation folder also works with `--fusion-preview`.

The radar inference path uses its original gate and conditioning. The clean
labels are used for targets, scoring and visualization. The ground labels
are geometric pseudo-labels and may be imperfect on varying slopes or
around unannotated low objects. The learned radar branch can still make
ground errors.
