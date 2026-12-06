# LiDAR ground completion

The LiDAR branch uses the existing partial-loss sectors and the Stage II
region of interest. A RANSAC ground plane is fitted from the surviving
LiDAR. Intersections with missing range-image directions propose candidate
returns. A dense 2D U-Net denoises a correction to the RANSAC range.

The objective combines noise prediction MSE, standard BCE on candidate
ray occupancy, and Smooth L1 on the XYZ offset of a positive return from
the center ray. Both auxiliary weights default to 1.0. Training assigns
at most one positive angular pixel to each output voxel. At inference
the highest-confidence return wins when several predictions fall in the
same voxel. Additions must remain inside the fault footprint and cannot
occupy a voxel already measured by the faulty LiDAR.

The clean ground reference is a geometric pseudo-label fitted independently
on the uncorrupted scan. The model receives the faulty scan and fault mask.
The evaluation uses synthetic injector masks and the existing forward crop.
It measures missing ground occupancy against the full pseudo-label set inside
that crop and reports the subset reachable by the model's training targets.
The report includes the RANSAC-only baseline and the sampled diffusion output.

## Run on Ubuntu

From the checkout containing the new files, use the fixed-frame, partial-loss
and fault-region caches from the Stage II trial.

```bash
BASE=/mnt/3D10B36523559581/Gianluca
DATA="$BASE/sensor_fusion_outputs/sensor_fusion_outputs"
CACHE="$DATA/e2e_pointnetpp1024_lpcr_stage2_partial_only_20261124"
OUT="$DATA/ground_lidar_ransac_diffusion"
PY="$BASE/Sensor-Fusion/.venv_model_v2/bin/python"
mkdir -p "$OUT" "$BASE/rtmp"
set -o pipefail
TMPDIR="$BASE/rtmp" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
  "$PY" -u -m scripts.train_ground_lidar_completion \
  --data-cache-root "$CACHE/fixed_frames" \
  --faulty-root "$CACHE/partial_loss_faults" \
  --fault-region-root "$CACHE/fault_regions" \
  --output-root "$OUT" \
  2>&1 | tee -a "$OUT/train.log"
```

Default validation uses all validation frames, with full reconstruction on
epoch 1, every fifth epoch, and the final scheduled epoch. The checkpoint
selected by missing-ground IoU at 0.2 m is `best_iou.ckpt`. For a smoke test,
use a separate output directory and add
`--epochs 1 --steps 4 --train-limit 16 --val-limit 8`.

## Combine with the trained radar branch

The parallel launcher trains or resumes the ground model and then runs both
diffusion branches on the same faulty scans. The default radar branch is the
saved SpConv U-Net from the five-backbone comparison with width-768
PointNet++ radar conditioning. It uses the threshold selected by that run.
The branch inputs are independent and both sample on the same GPU in turn.

The final point cloud preserves all measured faulty LiDAR returns. Where the
faulty LiDAR supports a ground plane, only radar voxel centers at least
0.15 m above the plane can be added. If a plane cannot be fitted, the radar
gate applies on its own and the report counts those frames. When both
branches propose a voxel, the XYZ return from the LiDAR branch is used.
The report includes faulty, ground-only, radar-only, and combined full-scene
metrics. Addition metrics use unobserved clean voxels wholly inside the fault
sector. The evaluator checks the merged additions against that sector before
scoring and exporting. Sample NPZ files contain full XYZ arrays.

```bash
bash scripts/run_parallel_stage2_completion_professor.sh smoke
bash scripts/run_parallel_stage2_completion_professor.sh all
```

Use the `evaluate` phase to score existing checkpoints. Set
`UNFILTERED_RADAR_OUTPUT=1` to test the union with the original radar
additions, and a separate `OUT` to preserve both reports. Override
`RADAR_RUN` and `RADAR_ENCODER` for another trained radar branch.
For a structural faulty-LiDAR conditioner, also set `FAULTY_LIDAR_CKPT`
to the original conditioning checkpoint. To reuse a separate ground run,
pass its selected checkpoint through `GROUND_CKPT` when calling `evaluate`.

### Use the voxel radar self-autoencoder

```bash
EPOCHS=75 RADAR_STAGE2_EPOCHS=100 \
  bash scripts/run_parallel_stage2_voxel_radar_professor.sh all
```

Run this after the radar-128 SpConv encoder combinations run finishes. The
launcher reads its `radar_voxel/best.ckpt`, selected by validation point
F1 at 0.2 m, and saves a fixed copy for the fusion trial.
Set `RADAR_VOXEL_AE` to the exact file when the self-autoencoder was saved
elsewhere. Set a new `OUT` to compare a later radar checkpoint because
resuming an existing trial reuses its frozen copy. Fusion evaluation loads
the Stage II model trained with that frozen copy.

Radar conditioning keeps returns from radar voxels with at least six
distinct radar voxels within 1.6 m, then crops them to the Stage II grid.
Radar reconstruction candidates use the same count and radius inside the
partial-loss footprint. The new caches are separate from the 12-voxel
caches. The launcher trains the corresponding voxel/voxel SpConv model and
uses the dense RANSAC-conditioned U-Net for the ground branch.

For subsequent voxel radar AE training, use the `radar_ae` phase. Both the
model input and its reconstruction target come from the already-filtered
6-voxel radar frames. The default first run starts from scratch. It saves
its best validation point-F1 checkpoint under `stage2_radar_voxel128_6vox_1p6m`.

```bash
RADAR_AE_EPOCHS=100 bash scripts/run_parallel_stage2_voxel_radar_professor.sh radar_ae
```

The fused results go in `stage2_parallel_ground_voxel_radar_6vox_1p6m/parallel_completion.json`.
