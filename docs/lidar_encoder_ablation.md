# LiDAR encoder comparison on VoD

This experiment compares a PointNet++ style LiDAR encoder with a VoxelNet style
voxel feature encoder. Both produce 64-channel stride-2 latent features for the
**same frozen, previously trained Minkowski LiDAR decoder**. This isolates the
encoder choice; it does not retrain or compare different decoders. The inputs are
clean VoD LiDAR occupied voxels on the established Stage-II grid (0.2 × 0.2 ×
0.25 m) and radar FOV crop. Radar and faulty LiDAR are not model inputs here.

## Training and evaluation

- Train on all 5,139 official train frames for 100 epochs by default. Validate
  on all 1,296 official validation frames every epoch. Evaluate the selected
  checkpoint on all 2,247 official test frames.
- No LiDAR point limit is used. Each encoder sees every occupied input voxel.
- Both models use AdamW, width 128, an identical decoder, and the same target:
  clean LiDAR occupancy. The objective is decoder candidate BCE plus 0.05 times
  Smooth L1 to the clean teacher's latent code at observed coarse sites. Only
  the new encoder parameters are trained. Parameter counts are reported because
  equal width does not mean exactly equal parameter capacity.
- To test recovery, hide 30% of occupied input voxels while retaining at least
  one observed voxel in each stride-2 latent block. The mask is fixed by frame
  ID on validation/test and shared between variants. Query sites come only
  from observed voxels. This is **within-block recovery**; an entirely missing
  stride-2 block cannot be reconstructed by either encoder with this decoder
  interface. A separate clean-input evaluation measures autoencoding fidelity.
- Select the best checkpoint by masked validation completed exact IoU at
  threshold 0.5. After training, choose the final occupancy threshold on
  validation from 0.05–0.95 and apply it unchanged to official test.
- Report completed and baseline exact IoU, IoU@0.2 m, exact and tolerant F1,
  missing-cell IoU, Chamfer squared distance in m², and candidate recall ceiling.
  Exact overlap counts occupied voxels; tolerance uses one-to-one matching of
  voxel centers within 0.2 m. Masked “completed” is observed input union
  decoded positives. Clean-input scores use **decoder output alone**, so the
  complete clean input cannot inflate that score. No empty background cells
  enter IoU.

## Professor machine

Run from a checkout containing these files:

```bash
BASE=/mnt/3D10B36523559581/Gianluca
DATA="$BASE/sensor_fusion_outputs/sensor_fusion_outputs"
REPO="$BASE/sensor_fusion_outputs/Thesis-1-lidar-encoder-ablation"
OUT="$DATA/lidar_encoder_ablation_20261129"
export BASE DATA REPO OUT EPOCHS=100 WIDTH=128 WORKERS=2
bash "$REPO/scripts/run_lidar_encoder_ablation_professor.sh" all
```

The launcher reuses the trained Minkowski decoder checkpoint and the compiled
PointNet++ CUDA operator. It creates its own clean-voxel cache and separate
checkpoints for both encoders. If interrupted, repeat `train`; each variant
resumes its own `last.ckpt`. The individual phases are `cache`, `smoke`, `train`,
and `evaluate`.

Results are written to `$OUT/comparison.md`, `$OUT/comparison.json`, and each
variant's `evaluation.json`. The actual metric values require running this on
the VoD data; they are not estimated in advance.
