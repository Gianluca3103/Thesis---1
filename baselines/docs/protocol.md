# VoD geometry benchmark v1

The first command in the deployment message runs `scripts/vod_geometry_check.sh`. It checks CPU fixtures and the local IDs, fits a **pilot-only** density reference on 32 eligible training frames, scores observed and direct radar insertion on three development frames across L0–L4, and fetches sources and available weights. Each phase reports failures independently. No CUDA jobs, changes to Stage II, or installation of packages occur during that check. Only development and synthetic results belong in smoke reports.

## Sources and fidelity

Each linked manifest includes the exact revision, data, checkpoint provenance, optimizer, loss, batch, training duration and inference settings where known. Preserve attribution and license terms in the downloaded source directories. Review upstream checkpoints before loading them. PatchScene and LiDiff use legacy PyTorch deserialization. Their first local SHA-256 fingerprints detect subsequent changes, they do not establish authorship. A2CFlow also has published digests.

* [Radar-diffusion](../radar_diffusion/manifest.json) is an **unofficial** [Luan et al.](https://arxiv.org/abs/2404.06012) reproduction. Searches by title, authors, VoD, GitHub and checkpoint hosts did not locate verified code, a split-verified checkpoint or a matching third-party implementation. The [IR-SDE project](https://github.com/Algolzw/image-restoration-sde) supplies only the solver and conditional U-Net. The two-part reverse-step supervision and height BEV follow equations 2 and 13. Both projections use a 120° horizontal aperture in the radar frame. Height is continuous on the normalized grayscale scale. The exact U-Net, schedule, BEV threshold, decoding and original split IDs remain uncertain. The 30 m native footprint can lower full-region recall. The paper also reports XY scores. This benchmark uses XYZ.
* [PatchScene](../patchscene/manifest.json) uses the [authors' network](https://github.com/AFARI-Research/PatchScene), training loss, crop sampler, EMA, ordered rings, overlap fusion and annular sampling. Inputs use the released 50 m XY cutoff. Interactive breakpoints are disabled. The release accepts a manual batch argument without splitting the network call. The adapter can split independent evaluation calls before the same spatial fusion. Single-frame inference leaves previous-frame guidance unset. The upstream README states MIT, the pinned tree lacked a separate license file.
* [LiDiff](../lidiff/manifest.json) uses [PRBonn's](https://github.com/PRBonn/LiDiff) DiffusionPoints and RefineDiffusion training steps and DiffCompletion. Raw and refined clouds share one diffusion realization. Timing includes both passes. Conditional seeds outside 3.5–50 m are discarded. Too few seeds are repeated to allow farthest-point sampling. Empty seeds give empty outputs. No fake point is injected. Sparse training frames with no valid seed fail explicitly. Clean-scan refinement uses the released jitter distribution on the single target instead of a temporal aggregate.
* [A2CFlow](../a2cflow/manifest.json) uses the [author code](https://github.com/bonjour-npy/A2CFlow) for HDiT, projection, RAFS, velocity matching, OT coupling, distillation and sampling. Source and target are XYZI in the [VoD Velodyne 64 frame](https://github.com/tudelft-iv/view-of-delft-dataset/blob/main/docs/SENSORS_AND_DATA.md). We retain the official 64 × 1024 spherical lattice and invalid-return prior for compatibility. VoD files lack physical ring IDs. Angular bins are approximations, and calibration of that prior to VoD is unverified.
* [Dual-view radar](../dual_view_radar/manifest.json) remains blocked pending verifiable implementation details. No score or replacement model is assigned.

All new single-scan fits are **restoration adaptations**. The official accumulated scene training pipelines remain intact in upstream trees. For a separate local-map adaptation, add `--map-radius 4` to PatchScene or both LiDiff training stages with new run names. This registers at most four past and four future clean frames with VoD camera odometry and calibration, deduplicates at 10 cm, and stops at ID gaps, split boundaries and five-sweep resets. It cannot reproduce SemanticKITTI moving-point labels. Moving objects may leave trails. Scoring always uses single clean scans. For Luan's ground-excluded target, use `--remove-ground` with the [Patchwork++](https://github.com/url-kaist/patchwork-plusplus) Python bindings installed in that isolated environment and use a separate run name. No ground removal is applied to evaluation.

## Data and split

The official sorted IDs are SHA-256 pinned in [vod.json](../configs/vod.json). Runtime checks compare them with the existing release order. Train originally contains 5,139 IDs, final contains 1,296. The contiguous block 09518–09930 is reserved for development (413). A five-sweep age reset is required at 09518. This is a conservative sequence proxy based on released frame blocks and sweep history. Independent drive identifiers were unavailable. A 19-ID exclusion on both sides of held-out frames removes another 95 potential training IDs, leaving 4,631. No final IDs enter training, tuning, density fitting or map generation. Existing R2 weights have their own provenance. Audit their training and selection IDs before claiming a matched split.

Use the existing L4 radar5 release index and original ZIPs directly. No VoD download. Archive byte counts are checked on each launch. Use `prepare --verify` to stream all seven SHA-256 digests before a reportable run. Fixed severities L0–L4 are clear and beta 0.030, 0.060, 0.100, 0.200. Additional level names are `beta005 beta010 beta020 partial_loss_30 partial_loss_40 partial_loss_50 total_loss fov_filter`. Each corruption is generated or read by the same loader for every model. Additional cached simulator outputs can be assessed as separate experiments, never relabel them as the published fog. Training cycles through the four fog levels by frame and epoch. Clean is a control at evaluation. Radar is generated once per frame and shared across severities. Use `SWEEPS=20` only with the verified Doppler-compensated files. Its outputs use a separate folder. Scoring always gates on five sweeps.

## Commands on Ubuntu

Run from the downloaded commit root in Bash. All paths below are on SSD1. Use a fresh run name for every change in settings and separate names for pilot, development and final reports. The launcher checks the mount and uses RAM temporary storage. It needs the existing wide R2 source under experiment_A_l4dr_L4_only_v1. The default Stage II interpreter needs NumPy, SciPy, PyTorch, tqdm and matplotlib. Set BENCH_PY per model, keeping the detector and reconstruction environments unchanged.

```bash
O=/mnt/3D10B36523559581/Gianluca/VoD_Fog_Official_L4DR/geometric_benchmarks_v1
G="$PWD/scripts/run_vod_geometry.sh"
bash "$G" test
bash "$G" assets
bash "$G" prepare --verify
```

Assets can be retried per model with `assets --model patchscene`, or fetch only code with `--sources-only`. The two [Bonn weights](https://github.com/PRBonn/LiDiff#pre-trained-models), [PatchScene weights](https://drive.google.com/drive/folders/1n0qbbaoHPn98z7ad6McuhpNIzgQbLH-Y) and [teacher and student](https://github.com/bonjour-npy/A2CFlow/releases/tag/v1.0.0) use about 2.15 GiB combined. Google Drive may impose a quota. Missing assets do not invalidate the other source trees.

Use compatible environments if available. The following optional commands build **new** SSD environments only where needed. A2CFlow requires a driver compatible with CUDA 12.8 and matching NATTEN. These installation recipes require Linux verification.

```bash
bash scripts/vod_geometry_env.sh radar_diffusion
bash scripts/vod_geometry_env.sh patchscene
bash scripts/vod_geometry_env.sh a2cflow
R="$O/envs/radar_diffusion/bin/python"
P="$O/envs/patchscene/bin/python"
A="$O/envs/a2cflow/bin/python"
L="$O/envs/lidiff/bin/python"
```

LiDiff needs a separate Linux interpreter at L, or set L to the actual existing path. Follow the [authors' build instructions](https://github.com/PRBonn/LiDiff#dependencies) in isolation. Their Python 3.8 stack includes PyTorch 1.9, Lightning 1.5.10, PyTorch3D 0.7.1, MinkowskiEngine 0.5.4 with OpenBLAS, PyKeOps and diffusers 0.18.0. This predates Ada. A working compiled extension build on the 4090 is unverified. Do not downgrade any existing runtime. The runner imports the pinned LiDiff source directly.

### Repeatable CPU checks

After assets are available, the optional source probes exercise the solver and loss on small artificial crops and A2CFlow's projection and interpolation. Run from the commit root with the above environment variables. These checks do not establish full-size performance.

```bash
"$R" -m baselines.tests.source_probe radar_diffusion "$O/upstream/radar_diffusion-2598d73cde"
"$P" -m baselines.tests.source_probe patchscene "$O/upstream/patchscene-49de6d8486"
"$A" -m baselines.tests.source_probe a2cflow "$O/upstream/a2cflow-be4c32358c"
```

### Short GPU checks

The probe fixes the batch and noise for repeated updates in memory. It checks finite gradients and records the loss trace. Set a new name when changing batch or probe length. Probe outputs cannot resume a full fit. Test the desired production batch separately before committing a long job. Batch 1 and patch chunking below are diagnostic choices for 24 GB, and change effective training settings. The LiDiff probe pair uses the two smoke exports only on dev. For classifier-free LiDiff training use batch 2 or greater.

```bash
BENCH_PY="$R" bash "$G" smoke --model radar_diffusion --run radar-test --batch 1
BENCH_PY="$P" bash "$G" smoke --model patchscene --run patch-test --batch 1 --patch-batch 1
BENCH_PY="$A" bash "$G" smoke --model a2cflow --run flow-test --batch 1
BENCH_PY="$L" bash "$G" smoke --model lidiff --run diff-test --batch 2
BENCH_PY="$L" bash "$G" smoke --model lidiff --run refine-test --refine --batch 1
BENCH_PY="$L" bash "$G" infer --model lidiff --run diff-test --refiner refine-test --probe-pair --name lidiff_probe --levels L4 --limit 1
```

### Released inference and geometry

Use a small dev subset first. For full dev inference omit `--limit 3`. Final is opt-in via `--split final` on both inference and evaluation after freezing all choices. Partial final reports are refused.

```bash
BENCH_PY="$P" bash "$G" infer --model patchscene --released --run patch_zero --limit 3 --patch-batch 1
BENCH_PY="$A" bash "$G" infer --model a2cflow --released --run teacher_zero --limit 3
BENCH_PY="$A" bash "$G" infer --model a2cflow --released --student --run student_zero --limit 3
BENCH_PY="$L" bash "$G" infer --model lidiff --released --run lidiff_zero --limit 3
bash "$G" evaluate --run zero_dev3 --limit 3 --methods patch_zero teacher_zero student_zero lidiff_zero lidiff_zero_refined
```

### Training and resume

Only after probes succeed, run one command at a time. Repeating the **same command** resumes from latest.pth at an epoch boundary. For overnight use the helper below. It runs under nohup and follows a per-run log. All model defaults live in the manifests. Override with `--batch`, `--lr`, `--epochs` or A2CFlow `--updates`, and `--memory 0.90` for a PyTorch allocator fraction. Default FP32. Optional `--bf16` needs a compatible kernel stack. Multi-GPU training uses GPUS and CUDA_VISIBLE_DEVICES, with per-GPU batches. DDP and BF16 remain untested. Use one GPU for generated-pair stages. No hyperparameter search on final.

```bash
fit_vod_geometry() {
    local exe=$1 tag=$2 model=$3 pid log
    shift 3
    log="$O/logs/$tag.log"
    mkdir -p "$O/logs"
    BENCH_PY="$exe" nohup bash "$G" train --model "$model" --run "$tag" "$@" >>"$log" 2>&1 </dev/null &
    pid=$!
    echo "PID $pid log $log"
    tail --pid="$pid" -n 40 -f "$log"
    wait "$pid"
}
fit_vod_geometry "$R" radar radar_diffusion
fit_vod_geometry "$P" patch patchscene
fit_vod_geometry "$A" teacher a2cflow
fit_vod_geometry "$A" reflow a2cflow --flow-stage reflow --parent teacher
fit_vod_geometry "$A" student a2cflow --flow-stage distill --parent reflow
fit_vod_geometry "$L" diff lidiff
fit_vod_geometry "$L" refine lidiff --refine
```

For each run, selection minimizes fixed-seed mean dev loss on all 413 development IDs unless a training-only pilot explicitly uses `--dev-limit`. A2CFlow evaluates online loss and exports the corresponding EMA, PatchScene saves both networks. Generated A2CFlow training pairs use the previous stage's selected EMA and frame-seeded initial noise. Probe loss uses constant LR to test learning, production teacher runs use warmup and cosine decay. Each epoch logs training time, peak allocated MiB, projected training hours excluding validation, train and dev losses. Do not extrapolate a pilot to another model. A checkpoint and optimizer may use several times the FP32 parameter size. Generated pairs can add about 10 GiB per stage. For 1,296 frames × 5 levels at 180k points per cloud, one XYZ variant needs about 13 GiB before repaired copies. Monitor SSD1 separately for each run.

```bash
BENCH_PY="$R" bash "$G" infer --model radar_diffusion --run radar
BENCH_PY="$P" bash "$G" infer --model patchscene --run patch --patch-batch 1
BENCH_PY="$A" bash "$G" infer --model a2cflow --run teacher
BENCH_PY="$A" bash "$G" infer --model a2cflow --run reflow --flow-stage reflow
BENCH_PY="$A" bash "$G" infer --model a2cflow --run student --flow-stage distill
BENCH_PY="$L" bash "$G" infer --model lidiff --run diff --refiner refine
bash "$G" evaluate --run dev_comparison --methods radar patch teacher student diff diff_refined
```

### External methods

Use `import --external` for XYZ float arrays in LiDAR metres, stored under SPLIT/LEVEL/NNNNN.npy with the original five-digit ID. Name an already repaired method with suffix `_repaired` to disable another repair. For a trusted existing R2 export use its 48-frame addition blocks and policy.json. The following evaluates only L4 and never loads the reconstruction network. Verify the source is held-out and automatic before using it as a benchmark. An output file alone cannot prove absence of leakage.

```bash
R2="$(dirname "$O")/experiment_A_l4dr_L4_only_v1/radar5/repairs"
bash "$G" import --r2 --external "$R2" --split final --levels L4 --run r2_repaired
bash "$G" evaluate --split final --levels L4 --run r2_l4 --methods r2_repaired
```

## Interpretation

Outputs live under radar5 or radar20 in predictions, reports, smokes and training. Predictions are float32 XYZ, in metres in the original LiDAR frame. Raw files retain native coverage. Cropping and repair occur in the scoring process. The repair function sees only observed and generated XYZ plus a training-only density prior. It retains all observed returns and adds predictions in previously unoccupied fine cells where observed occupancy is under 50% of the train-only tile mean. This common automatic density detector reuses the repository Grid, it is separate from the proposed model's learned localizer. Its threshold is an explicit benchmark choice. The direct insertion control concatenates all calibrated radar XYZ, including clutter. Each report includes per-frame and comparison CSV and JSON and matched BEV PNGs for the first frame of each severity.

* Score the common box [0,51.2) × [−25.6,25.6) × [−3,2) m with ±70° in the radar frame. No global ground removal. Primary fault is every 2 m XY tile with any clean 0.2 × 0.2 × 0.25 m cell absent from measured LiDAR. Missing-only restricts both clouds to those exact absent cells, so interpret it as a recovery diagnostic. No true fault exists for L0. Full and object scores remain useful there.
* Radar-supported fault is the intersection with six distinct radar voxel centers within 1.6 m of a fine cell center. Pooled gate ceiling is the fraction of all missing cells inside this fixed five-sweep gate. It bounds gated missing-cell recall only. Ground uses the existing seeded clean plane and ±0.15 m. Unsupported fits omit both ground rows and set ground_supported to zero. Object regions are unions of oriented annotated boxes in camera coordinates excluding DontCare. Clean targets, fitted planes and labels are scoring-only for these masks.
* Nearest-neighbor distances are unsquared 3D Euclidean metres within each region per frame. CD is the half-sum of directed means. UCD is clean to prediction per Luan. mhd_m is the maximum of directed means, mhd_median_m averages the two directed medians, umhd_m is the clean-to-prediction median. Precision and recall use predictions and targets respectively, with inclusive 0.1/0.2/0.4 m cutoffs. F is their harmonic mean. IoU is exact set overlap of occupied cubic cells at 0.1/0.2/0.5 m anchored at the common minimum. Snap numerical boundary noise below 0.00002 cell widths. JSD in bits uses normalized point counts at 0.2 m in XYZ and XY.
* Depth MAE/RMSE use the nearest valid return per shared projected ray (64 × 1024, −25° to +3°). Coverage divides matched by occupied reference rays. Healthy preservation measures the fraction of observed points within 1 mm of clean that survive within 1 mm. Healthy preservation, generated count, latency and allocated memory are frame-level values repeated across region rows. Latency is synchronized and excludes dataset reads and export. Simple insertion time covers concatenation only. GPU peak includes resident weights.
* Comparison means are unweighted across eligible frames. Empty-vs-empty overlap and distance scores are undefined. One-sided empties count as zero overlap and F, with undefined distances. JSON null and valid counts expose these cases. Report valid counts with CD. The existing pooled metrics in vod_wide/point_metrics.py remain unchanged. Unit tests compare one-frame cases across both implementations. Do not compare macro and pooled scores interchangeably.
