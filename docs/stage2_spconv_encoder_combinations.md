# SpConv Stage II conditioning-encoder trial

This trial fixes the SpConv U-Net, the successful one-level width-32 Minkowski
clean-LiDAR latent encoder and frozen decoder, the partial-loss-only 12-radar-
voxel/1.6 m gate, and the 64-step full-noise reconstruction path. The only
Stage II input branches that vary are the frozen radar and faulty-LiDAR
encoders:

| Run folder | Radar encoder | Faulty-LiDAR encoder |
|---|---|---|
| `voxel_voxel` | Sparse radar voxel autoencoder | VoxelNet |
| `pointnet2_voxel` | PointNet++ | VoxelNet |
| `voxel_pointnet2` | Sparse radar voxel autoencoder | PointNet++ |
| `pointnet2_pointnet2` | PointNet++ | PointNet++ |

The PointNet++ radar checkpoint and its cached 768-channel anchor features
come from the earlier successful Stage II source run. The radar voxel
checkpoint comes from the earlier 20-configuration benchmark; both read the
same density-filtered Stage II radar frames. The original PointNet++ radar +
Minkowski faulty-LiDAR SpConv result is shown as a reference. It is not one
of the four new structural-encoder trials.

If the earlier benchmark's radar-voxel `best.ckpt` was removed, `prepare`
trains that encoder from the existing filtered Stage II radar cache into
`OUT/radar_voxel`. A saved `last.ckpt` there resumes automatically. Set
`VOXEL_RADAR_CKPT` to reuse a different completed Stage-II-cropped radar
checkpoint, or `RADAR_VOXEL_EPOCHS` to change this preparatory run's limit.

For a separate higher-capacity trial, set `RADAR_VOXEL_WIDTH=128` and a new
`OUT` directory. This doubles the radar voxel backbone widths from
`16/32/64/128` to `32/64/128/256` and the stride-8 latent from 64 to 128
channels. The radar self-autoencoder decoder accepts the wider latent; Stage
II pads its 128 frozen feature channels to the same 768-channel conditioning
interface used by all configurations. The 64-channel checkpoints and their
training identity remain unchanged. The launcher smoke-checks the wide radar
model before training it and rejects a checkpoint with the wrong width.
The wide radar pretraining batch defaults to 4 on the 4090; set
`RADAR_VOXEL_BATCH` before the run to change it. All four Stage II models
still use the same Stage II batch size.
If the earlier 64-channel trial has finished both faulty-LiDAR encoders, the
wide trial snapshots those two frozen checkpoints into its own output folder.
This isolates the radar-capacity change and prevents a concurrently updated
checkpoint from changing the trial midway. Otherwise it trains them there.

The prior benchmark's structural faulty-LiDAR checkpoints cannot be reused:
their latent features were supervised by a different Minkowski autoencoder.
The launcher trains compatible VoxelNet and PointNet++ faulty-LiDAR encoders
against the **same frozen LiDAR checkpoint used by this SpConv run**, using
the existing frozen partial-loss frames. Neither encoder reads clean LiDAR at
inference. The trainer checks their decoder SHA-256 and fault-cache manifests
before use. The original clean-LiDAR latent and decoder supply targets and
the decoder-output BCE loss during training; the decoder remains frozen.

Each new SpConv U-Net starts from random weights and trains for at most 100
epochs, with batch size 4, AdamW starting at 2e-4, validation-noise-MSE LR
halving after five stagnant epochs, and early stopping after 15. The loss is
epsilon MSE plus standard generated-occupancy BCE with weight 1.0 at
unobserved gated cells. The final four of 64 reverse steps retain gradients.
Full validation at occupancy threshold 0.5 every five epochs selects the
checkpoint by full-scene exact IoU. A threshold is then calibrated on the
first 260 validation frames, and full validation and official test are scored
at that selected threshold. Exact and 0.2 m tolerant full-scene and missing-
cell IoU are written to each run's report.

On the professor machine, run
`scripts/run_stage2_spconv_encoder_combinations_professor.sh all` to prepare
compatible LiDAR encoders, smoke-check the four Stage II configurations, and
train them in sequence. `prepare`, `smoke`, `train`, and `report` phases are
also available. The launcher resumes existing per-run checkpoints and writes
`spconv_encoder_combinations.csv` as configurations finish. It reuses existing
caches and radar checkpoints; it does not regenerate faults or radar data.

The fault-area gate uses the known synthetic injector footprint. These scores
measure reconstruction in that controlled setup, not an inferred real-world
fault region.

## CPU data path and timing

Stage II reads only clean LiDAR from the fixed-frame cache; measured radar for
conditioning comes from the separate filtered-radar or PointNet++ feature
cache. Its data workers return the sparse fault-only gate coordinates, not
the unused dense support mask or filtered clean-point copy. PointNet++
features cross the worker boundary in their original FP16 storage format and
are restored to FP32 on the GPU before interpolation. These changes do not
alter the loss, gate, latent, or 64-step rollout, and existing Stage II
checkpoints remain compatible.

Set `STAGE2_TIMING_BATCHES=20` when launching a fresh run to print the first
epoch's first-batch startup wait, steady data wait per batch, and synchronized
training compute time per batch. If steady data wait is small relative to
compute, the 64-step GPU rollout is the main training cost. The timing readout
is also saved in the first epoch's `history.jsonl` record.
