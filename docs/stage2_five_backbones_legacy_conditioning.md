# Five Stage II backbones with the earlier Minkowski/PointNet++ pipeline

This trial keeps the earlier `stage2_minkowski_pointnet768_partial_only_20261125`
inputs and objective. It reads that run's frozen width-32, one-level Minkowski
clean-LiDAR encoder/decoder checkpoint and width-768 PointNet++ radar checkpoint
and feature cache. The same Minkowski encoder processes surviving faulty LiDAR.
The ≥12 radar voxels within 1.6 m partial-loss gate, 64-step Gaussian DDIM,
latent scaling, and full validation/test splits are unchanged.

Only the trainable denoiser backbone changes: Minkowski sparse U-Net, SpConv
sparse U-Net, TRELLIS-style sparse Transformer, Voxel Mamba, or TFDM-derived
Mamba. Each starts from random weights in its own output directory. Training
uses epsilon MSE plus standard BCE with weight 1.0 on frozen-decoder occupancy
logits at unobserved gated cells. The decoder remains frozen; BCE gradients
reach the denoiser through it. The final four of 64 reverse steps retain
gradients, as in the earlier trial. Every five epochs, full validation at 0.5
selects the checkpoint by full-scene exact IoU. At the end, a threshold is
selected on the first 260 validation frames, then all validation and official
test frames are scored. A shared capacity preflight keeps trainable parameter
counts within 10% of the Minkowski baseline. These models are adaptations of
the named architectures, as described in `stage2_architecture_matrix_20261201.md`.

The default maximum is 100 epochs per backbone. Starting from AdamW LR 2e-4,
the next epoch's LR halves after five consecutive epochs without a lower
validation noise MSE, and halves again after each further five such epochs.
Any lower validation noise MSE resets this count. Early stopping remains at
15 consecutive nonimproving epochs. The LR and patience state are saved in
`last.ckpt` and restored together. `train_lr`, `next_lr`, and `lr_halved` are
saved in each history row, and LR changes are printed in the epoch log.
The original source checkpoints
and caches are required; this launcher never retrains, copies, or deletes them.
`SOURCE_OUT`, `LIDAR_CKPT`, `RADAR_CKPT`, `RADAR_FEATURES`, and `CACHE_OUT`
override their respective defaults if the files moved. A separate `OUT`
preserves the current MSE-only 20-configuration benchmark.

Use the professor machine's existing Python/CUDA environment and pinned
repository checkout. Run `smoke` first for five small BCE forward/backward and
reconstruction checks, then `train` for all five. `all` runs both. `report`
prints any completed validation/test results and writes
`five_backbone_results.csv`.
