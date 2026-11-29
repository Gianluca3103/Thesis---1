# Clean LiDAR encoder comparison on VoD

This experiment compares a PointNet++ style LiDAR encoder with a VoxelNet style
LiDAR encoder. Each receives the **complete clean LiDAR voxel cloud** and
reconstructs that same cloud through the **same frozen Minkowski decoder**.
The decoder is held fixed so the comparison measures which new encoder best
serves the decoder already used by Stage II. Radar and faulty LiDAR are not
inputs. There is no masking, completion task, or union with the input at
evaluation.

Both variants use all occupied voxels in the established Stage-II grid
(0.2 × 0.2 × 0.25 m) and calibrated radar FOV crop, with no point cap.
They emit 64-channel stride-2 latent features and are trained with the same
optimizer and objective: decoder candidate BCE against clean occupancy plus
0.05 × Smooth L1 to the frozen clean teacher latent. Only the new encoder
parameters update. Width defaults to 128; parameter counts are reported
because equal width does not mean exactly equal model capacity.

Train on all 5,139 official train frames, validate on all 1,296 validation
frames every epoch, and evaluate on all 2,247 official test frames. The best
checkpoint is selected using validation **decoded exact IoU at threshold 0.5**.
A final threshold sweep selects the highest validation decoded exact IoU;
that threshold is applied unchanged to test. The report gives exact IoU,
IoU@0.2 m, F1, F1@0.2 m, and squared Chamfer distance. Scores compare
**decoder output alone** with clean LiDAR voxels, so the clean input cannot
inflate them. The 0.2 m scores use one-to-one matching of voxel centers.

## Professor machine

From a checkout containing these files:

```bash
BASE=/mnt/3D10B36523559581/Gianluca
DATA="$BASE/sensor_fusion_outputs/sensor_fusion_outputs"
REPO="$BASE/sensor_fusion_outputs/Thesis-1-lidar-encoder-ablation"
OUT="$DATA/lidar_encoder_clean_ablation_20261129"
export BASE DATA REPO OUT EPOCHS=100 WIDTH=128 WORKERS=2
bash "$REPO/scripts/run_lidar_encoder_ablation_professor.sh" all
```

The launcher reuses the trained Minkowski decoder checkpoint and the compiled
PointNet++ CUDA operator. It creates a clean-voxel cache and separate
checkpoints for each encoder. Repeat the `train` phase after interruption to
resume from `last.ckpt`. Available phases: `cache`, `smoke`, `train`, and
`evaluate`. Results are saved to `$OUT/comparison.md`,
`$OUT/comparison.json`, and each variant's `evaluation.json`.
