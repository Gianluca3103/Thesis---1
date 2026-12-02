# Controlled Stage II architecture matrix

This trial trains one clean-LiDAR Minkowski target autoencoder, two radar
conditioning autoencoders, and two faulty-LiDAR conditioning autoencoders from
scratch. The five checkpoints are frozen and reused in all applicable Stage II
runs. Each of the 20 Stage II denoisers receives 100 epochs and optimizes only
Gaussian epsilon MSE. The target latent is 64 channels at stride 2. A single
frozen clean-LiDAR decoder reconstructs every trial.

## Invariants

- Official VoD train/validation/test splits and the existing partial-loss-only
  fault realizations are read without regeneration. The same 20-sweep radar
  input, 12-distinct-voxel/1.6 m radar gate, and synthetic injector interior
  are used throughout.
- The active Stage II latent sites are the stride-2 parents of that gate. They
  come from radar and the injector footprint, not clean LiDAR. Clean LiDAR
  supplies target latent features and evaluation labels only.
- One cosine 1,000-timestep noise schedule, Gaussian noise generator,
  64-step DDIM sampler, latent scale 4, AdamW optimization protocol, batch
  size 4, and fixed seed apply to all 20.
- A separate PyTorch generator fixes training frame order. Fixed frame IDs and
  seed determine training and validation timestep/noise draws independently
  of backbone parameter initialization.
- The same concatenation, radar projection, position encoding, and timestep
  features enter all five backbones. The radar voxel feature is projected into
  the same 768-channel input interface. All conditioning encoders are frozen.
- Validation missing-cell IoU@0.2 m at fixed occupancy threshold 0.5 selects
  the Stage II checkpoint. The full validation/test report uses that same
  threshold. A calibration-only threshold sweep is a secondary diagnostic.
- Cache manifests, every fault realization, radar support mask, filtered radar
  frame, and the five checkpoints are SHA-256 locked. The lock is checked
  before every configuration.

The radar voxel branch is the repository's native sparse radar encoder
(`PreviousStage1Sparse`, stride 8), trained with the radar-to-radar decoder.
It is **not** the original VoxelNet paper model. The faulty-LiDAR voxel branch
is `VoxelNetLatentEncoder` (voxel feature encoding plus sparse context
convolutions). Both structural LiDAR branches train faulty-to-faulty; neither
receives clean LiDAR as input.

## Reference implementations and adaptations

| Benchmark backbone | Primary reference | Adaptation used here |
|---|---|---|
| Minkowski sparse U-Net | [LiDiff](https://github.com/PRBonn/LiDiff), [MinkowskiEngine](https://github.com/NVIDIA/MinkowskiEngine) | The existing `SparseLatentDenoiser` is instantiated unchanged. |
| SpConv sparse U-Net | [SpConv](https://github.com/traveller59/spconv), [Pointcept](https://github.com/Pointcept/Pointcept), [OpenPCDet sparse U-Net](https://github.com/open-mmlab/OpenPCDet/blob/master/pcdet/models/backbones_3d/spconv_unet.py) | Same one-level 96/128-channel topology, kernel sizes and skip path as the existing Minkowski denoiser; SpConv inverse indices are checked and aligned. |
| TRELLIS-style sparse Transformer | [TRELLIS](https://github.com/microsoft/TRELLIS/blob/main/trellis/models/structured_latent_flow.py) | Sparse 4×4×4 attention windows with spatial features, adaptive timestep modulation and residual feed-forward blocks. The published rectified-flow objective and original latent space are omitted. This is an adaptation, not a byte-for-byte TRELLIS model. |
| Voxel Mamba | [Voxel-Mamba](https://github.com/gwenzhang/Voxel-Mamba) | Hilbert ordering, bidirectional fine-scale Mamba and pooled coarse-scale Mamba on the common sites. Detection heads are omitted. |
| TFDM-derived Mamba | [TFDM](https://github.com/JudgeLJX/TFDM), [paper](https://arxiv.org/abs/2503.13004) | Independently implemented local/global Mamba with timestep-controlled FFT context. TFDM's autoencoder, full original frequency encoder, scheduler and code are not used; the upstream repository has no visible license. |

The PointNet++ structural encoders in this repository use the compiled
point-operator interface from pinned [D-PCC](https://github.com/yunhe20/D-PCC)
and the PointNet++ design from [PointNet++](https://github.com/charlesq34/pointnet2).
The Mamba block is from [state-spaces/mamba](https://github.com/state-spaces/mamba).
Upstream code is fetched separately; the benchmark does not copy TFDM code.

The upstream revisions inspected while designing these adapters were LiDiff
`570e73c5c8200813adf834822f0151f12dcef105` (MIT), SpConv
`263d6b47425ef843c82f997b12d8b714013d216c` (Apache-2.0), TRELLIS
`193e0502b5cb3eb5997ec457d5340e95d09b158e` (MIT), Voxel-Mamba
`ad8172ae963a2067a8c7d938f890bce3b7e46642` (Apache-2.0), and TFDM
`12786418b49ce97ddf802c7edb40dbd64c0621f4` (no visible repository
license). The actual Mamba CUDA package is pinned to `mamba-ssm==2.2.5`, with
`causal-conv1d==1.5.2`; the PointNet++ operators use D-PCC revision
`d738f59284e505166d26127dbe21cc71e2fa62c9`. The adaptations are not
claims of exact reproduction of the published systems.
The installer builds causal-conv1d from its complete GitHub source at
`69e6dadc28b169a4c49cb86b586f64ee90242c70` and Mamba from
`e0761ece1db07e0949dd88b4f4cd440420a19fd9`; the PyPI causal-conv1d
source archive omits a C++ source file required for local compilation.

## Preflight and interpretation

The install script runs CUDA forward/backward, output-shape, finite-gradient,
batch-isolation, timestep, checkpoint and reverse-sampler checks for every
backbone. The training script then tests all 20 combinations on eight train
and four validation frames before any full 100-epoch trial. It audits the
shared decoder for target-free inference, zero/random latent features and
false candidate sites. The previous clean-to-clean 100% IoU is not evidence
that the decoder recovers missing sites: the prior removed-block audit gave
0% removed-block recall without radar-generated sites. The new Stage II
smoke runs therefore use radar-selected sites and stop if a candidate cannot
be decoded.

Run the professor launcher with `smoke` to stop after the 20 small Stage II
train/validation checks. This uses a separate output directory, trains each
shared encoder for one epoch on 32 train / 8 validation frames, and caches
PointNet++ features for only those frames. Stage II accepts a prefix feature
cache only when its data loader has a frame limit; full training still requires
the complete split. Smoke mode does not launch the 100-epoch Stage II runs.
The default `all` mode retains the full benchmark.

In `all` mode, each of the five shared models and 20 Stage II denoisers trains
for at most 100 epochs. Strictly lower validation loss resets a 15-epoch
patience counter; 15 consecutive epochs without a lower value stop that model.
The counter is saved in `last.ckpt` and survives a restart. Stage II uses its
every-epoch validation noise MSE for this decision; the other models use their
every-epoch validation training loss. Existing IoU/F1 checkpoint selection
and final validation/test evaluation remain unchanged.

The injector footprint is a synthetic oracle. It is not available for
unknown real-world faults. These results evaluate the prescribed synthetic
reconstruction area, not deployment-ready fault localization.

Full aligned 768-channel radar features at roughly 30,000 parent sites would
cost about 50 MiB per frame in float16. PointNet++ anchor features are cached;
remaining frozen features are computed online to avoid hundreds of GiB of
additional cache storage. Only the denoiser receives gradients.

## Outputs

Each configuration writes `history.jsonl`, `last.ckpt`, `best_iou.ckpt`,
`threshold_sweep.json`, and `selected_val_test.json`. The benchmark root
contains `table_a_results.csv`, `table_b_interactions.md`,
`table_c_timestep_mse.csv`, `table_d_consistency.csv`, and
`benchmark_status.json`. The report script also runs on interruption and
lists unfinished configurations without fabricating results.
`environment.json` locks the Python, Torch, CUDA, GPU, and backend versions
and the benchmark/PointNet++ operator source revisions.

Exact Stage II occupied-voxel matching uses the 0.2×0.2×0.25 m grid. A second
IoU allows one-to-one voxel-center matches within 0.2 m. The pipeline does
not report 0.1 m voxel IoU because that resolution is unsupported by this
decoder. Full-scene before/after metrics are secondary to missing-cell IoU.

One seed gives 20 measurements but no estimate of run-to-run uncertainty.
For repeated seeds, use a distinct benchmark output directory and set `SEED`
for each complete run. The same cached fault realizations remain fixed.

At the prior professor-machine rates, pretraining plus 2,000 Stage II epochs
will take multiple days on one RTX 4090. Exact duration and memory come from
the measured per-epoch history and final reports. GPU smoke checks must pass
on that machine before the full matrix starts.
