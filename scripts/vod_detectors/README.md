# Clean View of Delft detectors on Ubuntu

Run these commands from the thesis repository root. Downloading, building, checking and training are separate actions. No step downloads or modifies L4DR. This folder contains no model weights or dataset files.

## Download the released models

```bash
bash scripts/vod_detectors/run.sh download
```

The downloader needs Python 3 and internet access. It checks size, SHA-256 and ZIP integrity before publishing each file. The reference hashes were calculated from the linked releases. An existing mismatched file causes an error. Check the source before replacing it.

| File under `$WORK/weights` | Origin | Purpose |
| --- | --- | --- |
| [ppl_epoch_40.pth](https://drive.google.com/file/d/1AOiK1jD1cvKn36wFl7ZmdE7RhtsXt3Al/view) | [VoD PointPillars](https://github.com/MalazTamim/vod-3d-detection) | Third-party LiDAR baseline for MMDetection3D with pp_lidar_vod.py |
| [svefusion_vod.pth](https://drive.google.com/file/d/1xDiKM1mK2GlADhmk82ljXzgKOpXhFGfr/view) | [SVEFusion](https://github.com/icdm-adteam/SVEFusion) | Official LiDAR and five-scan radar checkpoint for the SVEFusion codebase |

Neither downloaded file initializes the training below. Keep the two releases separate from detectors trained under controlled clean-only conditions. ESAFusion, REL and ATN3D have no verified public VoD weights in this workflow.

## Prepare the RTX 4090 machine

Defaults match the thesis workstation. Override these variables before calling the launcher if paths differ. Choose a new writable directory on a mounted Linux filesystem that supports symlinks and executables.

```bash
export WORK=/media/arrubuntu20/SSD_2/VoD_detectors
export VOD=/mnt/3D10B36523559581/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC
```

Without a WORK override the launcher checks that SSD_2 is mounted. Setup expects Linux x86-64, a CUDA 12 toolkit (prefer 12.1), an NVIDIA driver, g++, curl, tar and conda. Set CUDA_HOME or CONDA_EXE if auto-detection fails. The environment is isolated under WORK/env. Use MAX_JOBS=1 if CUDA compilation runs out of host memory.

```bash
bash scripts/vod_detectors/run.sh setup
bash scripts/vod_detectors/run.sh prepare
bash scripts/vod_detectors/run.sh smoke
```

Setup fetches [HEDNet at a pinned revision](https://github.com/zhanggang001/HEDNet/tree/8694e7f07e860416bd99dbf46f952b3e6b6c0c6f), generates a dedicated OpenPCDet build with only the required model registrations and CUDA extensions, and saves installed packages to environment.txt. Use a fresh WORK if changing the source or generated configs.

Preparation uses the original clean XYZI scans, calibration and image dimensions. It creates symlinks and normalized label copies under WORK/data/vod. It follows the existing thesis mapping in scripts/prepare_stage2_svefusion.py, including bicycle → Cyclist and ignored classes → DontCare. The split check requires 5,139 training and 1,296 validation frames with disjoint IDs. Only the training split feeds object sampling. A separate prepare.log records frame details.

Smoke runs one forward and backward pass per model on a training batch and checks loss and gradient norm. It saves no weights. It is the first GPU verification step.

## Train only when ready

```bash
bash scripts/vod_detectors/run.sh start both
bash scripts/vod_detectors/run.sh status
```

Use pointpillars or safdnet instead of both to launch just one. Use train in place of start for a foreground run. The background launcher writes run.log and run.pid. A lock blocks simultaneous training in the same WORK folder. Both models must pass smoke before a joint run. They train sequentially from scratch with clean VoD and conventional object sampling, flipping, rotation and scaling. No fog injection or reconstruction is used. No validation score is selected automatically.

| Detector | Epochs | Batch | Override variables |
| --- | ---: | ---: | --- |
| PointPillars | 80 | 8 | PP_EPOCHS, PP_BATCH |
| SAFDNet | 50 | 4 | SAFD_EPOCHS, SAFD_BATCH |

Both use the camera field of view, a forward range of 0–51.2 m, lateral range of ±25.6 m and height range of −3 to 2 m. PointPillars uses 16 cm pillars. SAFDNet adapts the single-frame Waymo architecture to 4-channel VoD, Car/Pedestrian/Cyclist and an 8 cm × 8 cm × 12.5 cm grid. These are experimental settings for this thesis. The published VoD-Fog scores used other training setups.

Outputs go to `$WORK/runs/<model>_clean_bs<batch>_ep<epochs>/ckpt/`. The upstream trainer resumes from saved checkpoints in the same run directory and retains the latest three epoch checkpoints. Keep the training configuration fixed when resuming. Use a new WORK for independent replications.

For later comparisons, freeze the same final epoch across all fog densities and evaluate the same validation IDs on clean, foggy and reconstructed scans. Use one VoD-compatible evaluator throughout. The launcher stops after training to avoid reporting stock KITTI metrics as VoD scores.
