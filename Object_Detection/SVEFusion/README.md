# SVEFusion under LiDAR degradation and reconstruction

Three independent VoD detectors train from seeded random initialization on clean, faulty, or reconstructed LiDAR with the same original five-frame radar. The final evaluation crosses each frozen detector with all three inputs. Reading a row keeps detector weights fixed. Reading the diagonal compares detectors adapted to their respective inputs.

## Ubuntu setup

Run the commands below from a checkout or extracted archive of the thesis revision that contains this directory. The paths in the example are the thesis host's established paths. The two example reconstruction checkpoints are the Ablation B best in-gate radar run and the distance-weighted LiDAR ground run. Set both paths before exporting to lock in the validation-selected reconstruction models for the experiment. Choose a separate `DETECTOR_ROOT` to compare a different reconstruction pair.

```bash
export BASE=/mnt/3D10B36523559581/Gianluca
export VOD=/mnt/3D10B36523559581/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC
export DETECTOR_ROOT="$BASE/Object_Detection/SVEFusion"
export GPU=0
LAUNCH="$(pwd)/Object_Detection/SVEFusion"

export RADAR_CHECKPOINT="$BASE/sensor_fusion_outputs/stage2_fine_grid_256/spconv_3level_mse0.5_bce1.5_divisor1_offset0.2_steps4_ground_B/best_in_gate_iou.ckpt"
export GROUND_CHECKPOINT="$BASE/sensor_fusion_outputs/lidar_ground_completion_estimated_centroids/residual_unet_distance_weighted/best_ground_iou.ckpt"
GROUND_REV=19cfa6b242ba68566242cf1b40e37e32e9e6edeb
export GROUND_SRC="$BASE/stage2-clean/sensor-fusion-${GROUND_REV:0:7}"
mkdir -p "$GROUND_SRC"
(
  set -euo pipefail
  curl -fsSL --retry 3 "https://codeload.github.com/Gianluca3103/sensor-fusion-fault-localization/tar.gz/$GROUND_REV" \
    | tar -xz --strip-components=1 -C "$GROUND_SRC"
)

nvidia-smi
bash "$LAUNCH/install.sh"
```

The reconstruction export uses `$BASE/stage2-clean/env.sh`, the existing Stage II train/val/test files under `$BASE/Cache`, the existing ground training/validation cache under `$BASE/Cache/lidar_ground_completion_estimated_centroids`, and the frozen clean LiDAR, faulty LiDAR, and radar encoder checkpoints in `$BASE/sensor_fusion_outputs/stage2_fine_grid_256/autoencoders`. Use `CACHE`, `GROUND_CACHE`, or `AUTOENCODERS` to override those directories. The existing Stage II cache builder supports all three splits. The ground exporter uses frozen input geometry to prepare a missing inference split from cached faulty scans. The detector setup keeps its own Python environment. The pinned install targets Linux and CUDA 11.8 on compute capabilities 8.0, 8.6, and 8.9, with compiled extensions checked before the smoke test. To use a separately verified detector environment, set `SVE_ROOT` to the pinned SVEFusion checkout and `SVE_PY` to the environment's Python.

## Prepare and train

```bash
(
  set -euo pipefail
  test -s "$RADAR_CHECKPOINT"
  test -s "$GROUND_CHECKPOINT"
  bash "$LAUNCH/run.sh" export
  bash "$LAUNCH/run.sh" prepare
  bash "$LAUNCH/run.sh" verify --deep
  bash "$LAUNCH/run.sh" smoke --batch-size 2 --amp
  bash "$LAUNCH/run.sh" train --batch-size 2 --amp
)
```

The smoke performs a forward, loss, backward, finite-gradient check, optimizer update, and validation pass for each input mode. It checks calibrated radar and boxes on matched validation samples. The training launcher requires a passing smoke for the chosen dataset, GPU, precision, and batch setting. The example uses batch 2 and AMP for GPU memory. Omitting both flags uses the official batch of 4 and full precision for all modes. Training uses the official 80-epoch Adam OneCycle schedule, learning rate 0.0025, weight decay 0.05, detection range, internal voxels of 0.16 × 0.16 × 0.125 m, detection head, and losses. Flip, rotation, and scale remain joint across both sensors and the boxes. Ground-truth database sampling is disabled.

If preparation already wrote `data/dataset.json` and stopped while generating detector metadata, run `bash "$LAUNCH/run.sh" infos` to generate the VoD metadata and configs from the existing scans.

The smoke test writes metrics and a small `smoke/passed.json` marker. Model checkpoints are saved during full training. To place results on another filesystem, set `DETECTOR_OUTPUT` to an absolute path and use the same value for smoke, train, matrix, report, and visualize. The dataset and environment live under `DETECTOR_ROOT`.

Use the same settings on resume. The latest checkpoint records the completed epoch, optimizer and AMP state, and the global step used to reconstruct the OneCycle schedule.

```bash
bash "$LAUNCH/run.sh" train --batch-size 2 --amp --resume

# Select an individual run when useful. Add --resume for an existing run.
bash "$LAUNCH/run.sh" train --mode clean --batch-size 2 --amp
bash "$LAUNCH/run.sh" train --mode faulty --batch-size 2 --amp
bash "$LAUNCH/run.sh" train --mode reconstructed --batch-size 2 --amp
```

Each `outputs/<mode>/` contains `best_map.pth` selected by entire-area validation 3D mAP, `latest.pth`, periodic checkpoints, TensorBoard logs, history, config, frame IDs, seed, and dependency versions. The common flags include `--workers`, `--batch-size`, `--epochs`, `--val-every`, `--save-every`, and `--seed`. Use a separate output root for each seed when repeating the experiment.

Run `bash "$LAUNCH/run.sh" benchmark --mode clean` with the GPU idle to compare batches 2, 4, and 8, four or eight data workers, and AMP or FP32. Every trial starts from the same seed, warms up on 32 frames, and measures 128 frames including loading, forward, backward, and optimizer steps. The report lists frames per second, data wait, memory, AMP skips, and failed trials. Benchmark runs write a JSON report under `benchmarks/`.

To recover from an AMP failure, run smoke with the same batch size and AMP disabled, then use `train --resume-fp32` with the original batch size, epoch count, and validation cadence. This preserves the saved weights, optimizer state, and OneCycle position. Subsequent epochs run in FP32.

For batch sizes where FP32 uses too much memory, run smoke with `--bf16` at the intended batch size and use `train --resume-bf16` to try BF16 autocast on the same checkpoint and schedule. The benchmark accepts `--precision bf16` for throughput and memory checks. SVEFusion's focal losses use FP32 inputs in all training modes. Non-finite forward losses report the affected loss components and frame IDs.

To keep a larger effective batch after switching to FP32, add `--micro-batch-size 4` to both smoke and `train --resume-fp32`. The loader keeps the original batch size, frame order, and optimizer steps per epoch. Each microbatch runs its own forward and backward pass, and gradients are weighted by frame count before clipping and stepping once. BatchNorm statistics and auxiliary voxel-loss normalization are computed per microbatch. The epoch history records the precision and microbatch size.

## Evaluate and visualize

```bash
(
  set -euo pipefail
  bash "$LAUNCH/run.sh" matrix --split val
  bash "$LAUNCH/run.sh" visualize --split val --trained matched --confidence 0.3
  bash "$LAUNCH/run.sh" report --split val
  bash "$LAUNCH/run.sh" matrix --split test
  bash "$LAUNCH/run.sh" report --split test
)
```

Outputs include `matrix/<split>/report.md`, `matrix.csv`, `matrix.json`, recovery CSV/JSON for labeled runs, per-condition KITTI-format predictions in `kitti/`, and three-panel figures under `figures/<split>/`. Use `--trained clean` for one fixed detector across the three panels, or `--frames <id> ...` to select shared examples. Add `--raw-clean` to `matrix` for an extra unaggregated clean-input column with the same constant intensity.

The primary scores are official VoD 3D AP and mAP for the entire annotated area and driving corridor. BEV AP uses the same class thresholds, 0.50 for Car and 0.25 for Pedestrian and Cyclist. In the regional diagnostics, eligible ground-truth and predicted box centers must be inside the cached fault azimuth sector and the Stage II reconstruction bounds in LiDAR coordinates. Predictions outside the region are excluded for every input and the original `DontCare` policy is retained. The CSV includes eligible object counts, class AP, matched fault type and severity, and horizontal distance bands of 0–15 m, 15–30 m, and 30 m and beyond. Recovery is reconstructed minus faulty mAP in points, that difference divided by faulty mAP for relative gain, and divided by clean minus faulty mAP for the share of lost performance recovered when the clean score is higher. Network forward timing uses CUDA events and excludes input loading and transfer.

The local public VoD dataset has 5,139 labeled train, 1,296 labeled validation, and 2,247 public test frames. The test job produces all nine prediction exports. Official held-out test scores require the [VoD benchmark](https://tudelft-iv.github.io/view-of-delft-dataset/docs/ANNOTATION.html).

## Reproducibility and limitations

- The [official SVEFusion source](https://github.com/icdm-adteam/SVEFusion) is pinned at `258549625410c6358cbf3f134398d2928beb11ba`. The existing [thesis integration](https://github.com/Gianluca3103/SVEFusion/tree/72a105693599c1b7492e5da643249eadc2471394) is pinned at `72a105693599c1b7492e5da643249eadc2471394`. Its existing sparse-neighbor compatibility fix handles small reference sets. The adapter uses the official sensor branches, fusion blocks, and detection head. Existing reconstruction training, inference networks, and mask rules are reused.
- The LiDAR modes share a 0.20 × 0.20 × 0.25 m aggregation grid anchored at (0, −16, −2) m. Each occupied voxel uses the continuous centroid and intensity zero. The same saved faulty scan supplies both detector modes, and original returns outside the fault injector's field of view are retained. The reconstructed mode uses accepted frozen ground and radar additions from the common Stage II merger. Alternate frozen addition folders can be passed as `GROUND_ADDITIONS` and `RADAR_ADDITIONS` at preparation. They must include matching split, checkpoint, coordinate-frame, and fault manifests.
- Official five-frame radar retains its geometry, time, RCS, radial velocity, and compensated radial velocity. Training-only mean and standard deviation are fitted for the three official standardized channels. Adjacent numeric frame IDs combined with the observed radar ages flag possible cross-split accumulation in `data/dataset.json`. Scanning all 8,682 local radar files flagged zero candidate frames under this proxy. The official binaries do not identify their individual source sweeps.
- A reconstructed detector training input can come from a reconstruction checkpoint trained on the same frame. The default experiment does not generate out-of-fold reconstructions. The split-wise Stage II ROI exact occupancy IoUs in `data/dataset.json` expose the train, validation, and test reconstruction-quality differences. Test data is held out of detector and reconstruction checkpoint selection in this workflow. Historical selection of externally supplied checkpoints depends on their recorded training protocol.
- Local verification covered matched-input fixture export, integrity checks, a known-answer test of the official metric code, and the ground-completion tests. The full CUDA smoke and detector training still require the Ubuntu host. No detector AP results are available from the local checks.
