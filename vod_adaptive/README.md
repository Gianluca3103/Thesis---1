# Cross-voxel offsets on VoD L4

This experiment uses the five-sweep radar input, XGBoost localization, 6-voxel / 1.6 m radar support and single-scan clean target from unified R2. Ground contributes to both the latent and occupancy labels. The frozen feature encoders and LiDAR decoder come from the existing SSD1 experiment. The denoiser and offset head train from scratch. No object detector runs.

## Running on Ubuntu

Run these commands from the extracted fog branch root with the original SSD1 mount and Stage II environment. The existing launcher checks the pinned wide-grid model, original L4 release, split, saved localizer and CUDA dependencies. It can install the existing CPU XGBoost wheel into the experiment environment. It never downloads VoD or changes input data.

```bash
r2offset() { bash scripts/run_vod_unified_r5.sh --adaptive "$@"; }
r2offset smoke baseline D
r2offset cache --workers 4
```

Smoke builds a small resumable cache on the first 32 inner frames of each split. For each requested variant it constructs a new temporary training state, runs a warm-up and up to seven timed updates at the default batch size, checks GPU anchor order, losses and gradients, then validates four inner views. Only smoke metrics are saved. No smoke weights carry forward. The cache command builds the full train and inner validation splits, reusing validated frames. Neither command starts an epoch.

For one-step screening choose the arms explicitly. Use the same config for smoke, train and evaluate. Each train invocation requires the full cache and a smoke result for every requested arm as it starts. Rerunning resumes the latest completed epoch.

```bash
r2offset smoke A B C E F
r2offset train baseline A B C D E F
r2offset evaluate baseline A B C D E F
```

For four steps, for example, compare the reference with D. Set steps to 2 for the intermediate schedule. Optional export writes each official frame's measured XYZI, measured-first fused XYZ and generated confidences.

```bash
r2offset smoke baseline D --steps 4
r2offset train baseline D --steps 4
r2offset evaluate baseline D --steps 4 --export
```

All results live under `$ROOT/adaptive_voxel_radar5_v1/stepsN/ARM/CONFIG_HASH`. ROOT is the existing SSD1 Gianluca/VoD_Fog_Official_L4DR directory. Each arm writes config.json, smoke.json, history.json, last.ckpt and best.ckpt. Evaluation writes inner.json and official.json. The cache has a separate version directory with split sizes, candidate counts, build times and projected bytes from sampled frames. A repeated full cache command measures verification time for reused frames.

## Experiment controls

Edit a local copy of experiments.json and pass its **absolute** path using `--config`. Defaults apply before per-arm overrides and the optional CLI step count. The comparison uses a fixed confidence cutoff of 0.5. Select models using the merged inner fault-area IoU. The official 1,296 validation frames are for scoring only. Use the same threshold for all arms in a given comparison.

| Arm | Offset limit | Initial WBCE | Final WBCE | Offset coefficient |
|---|---|---:|---:|---:|
| baseline | original half-voxel tanh | 1 | 0 | 0.2 |
| A | 20 cm radial | 0 | 1 | 0.1 |
| B | 40 cm radial | 0 | 1 | 0.1 |
| C | 60 cm radial | 0 | 1 | 0.1 |
| D | 80 cm radial | 0 | 1 | 0.1 |
| E | 80 cm radial | 1 | 0 | 0.1 |
| F | 80 cm radial | 0.5 | 1 | 0.1 |

The reference uses the pinned RadarPointOffsetHead, original positive-only centroid supervision, axis normalization and original loss coefficient. All seven screening runs use the same optimizer protocol. I chose one view per update to limit memory. This changes update frequency versus the historical four-view run. For historical training use the unchanged --loss-suite command. The new screen has no dynamic batch splitting. Increase batch only after a smoke check. Default settings use AdamW at 0.0001, weight decay 0.01, gradient clipping at 1, EMA 0.999, seed 3103, 40 epochs and patience 5. One step has no activation recomputation. Multi-step runs default to activation checkpointing.

## Architecture and cache

- model.py uses the pinned H start sampler and cosine schedule with 1,000 timesteps. Half of training starts are pure noise at 999 in expectation. Remaining starts use 700 through 998. One step returns x0 directly. Two steps go from the sampled start to zero. Four steps use the existing DDIM implementation. Evaluation starts at 999 with deterministic Gaussian noise. Latent MSE averages the expanded clean estimates across steps.
- cache.py uses the unchanged FogRows gate ordering and excludes voxels with measured returns. A single vectorized bounded cKDTree query per frame searches only missing geometry. A clean centroid has priority over the nearest return. Distances are in metres, with infinity for unmatched queries. A 2 micrometre tolerance handles sensor rounding at band edges. The full 0.8 m table is shared. Each arm filters by its smaller radius. Candidates without a valid target receive only occupancy and latent supervision. The cache validates frame order, original file metadata and occupancy hashes, source, split, grid, input generator, cutoff and search settings. A changed search table rebuilds the cache. Loss weights and step count do not. Augmentation is disabled and the model rejects a transformed grid.
- ops.py regresses XYZ from the 128-dimensional predicted clean code through 64 hidden units and SiLU. Initial offsets are zero. Radial tanh bounds the vector norm. The per-band Smooth L1 means use 0.20 m normalization, beta 0.2 and weights 1, 0.8, 0.6, 0.4 and 0.2. The objective adds latent MSE, initial and final BCE and offset regression with the configured coefficients.
- Hard assignment uses the half-open XYZ box [0,51.2) × [−25.6,25.6) × [−3,2) m and voxel sizes 0.2 × 0.2 × 0.25 m. Accumulation uses float32 log-space probabilistic union. The sparse domain includes eligible anchors, all missing voxels, hard destinations and valid trilinear neighbors, excluding measured occupancy. Out-of-grid points are discarded. Unreachable positives add a constant loss with zero positional gradient when no splat reaches them. Interpret final WBCE alongside coverage and geometry.
- The default gradient_separated estimator routes confidence gradients through hard assignments and coordinate gradients through trilinear splatting. The classic setting routes both gradients through the latter. The forward probabilities are identical. WBCE uses positive weight 3.5 and p' = epsilon + (1 − 2 epsilon) p. At epsilon 0.0001 a positive hard zero has derivative −34,993 before averaging. Watch head_grad, logit_grad and total_grad_before_clip for instability.
- geometry.py filters by confidence only at prediction time. It keeps in-bounds points outside the gate, merges generated pairs up to 2 mm with an all-pairs diameter bound, retains maximum confidence and removes centroids within 2 mm of measured returns. Distinct returns may occupy the same voxel. Set merge_radius_m to zero to disable merging. The reference keeps its original placement. Fused arrays preserve the original in-range measured XYZ. Generated points have no predicted intensity.

## Reading the reports

Compare measured, before, moved and merged for scene, fault and far30. Fault uses the same damaged 2 m columns as the earlier runs. Additions count unique previously unmeasured voxels. Scores include pooled exact IoU, precision, recall and in-gate IoU. Point metrics use Euclidean nearest distances, symmetric unsquared Chamfer in metres, accuracy and completeness at 20 cm, and F-scores at 5, 10, 20 and 40 cm. Empty-sided comparisons count as misses and are excluded from Chamfer sums. Full point metrics and ground/non-ground recovery are calculated every fifth epoch and during evaluation. Ground metrics use supported clean planes and count mixed voxels as non-ground.

Mean displacement and 0.1 mm histogram quantiles use all eligible candidates. Band −1 means invalid. Band errors use Euclidean distance to cached targets on inner validation only. Official predictions never load correspondence labels. Crossing and outside rates use selected in-bounds points before merging. The radar rate uses support before XGBoost, while outside_gate_rate uses the active intersection. Unique newly recovered voxels compare merged against original selected anchor occupancy. Density counts are pooled per-frame voxel counts. Per-epoch logs report batch-mean losses and count-weighted band diagnostics. No official labels participate in selection.

## Validation scope

Run vod_adaptive.test_adaptive with the wide-grid Python overlay. The launcher runs it automatically. probe.py runs a separate component benchmark on local VoD with an optional directory of simulated XYZI files. It uses full radar support without XGBoost, random latents and logits, and no backbone. Its timings exclude scan loading and gate generation. These are engineering checks only.

On an RTX 5060 Laptop GPU, eight real scans with simulated 25% retention produced 480,484 candidates, 11.07 MB of frame files and 0.47 s of correspondence search and writing. Three real VoD scans with local beta 0.200 simulations produced 197,171 candidates and 4.54 MB. Search and writing took 0.18–1.25 s across two runs. At 4,930 frames that small fog sample projects to roughly 7.46 GB and 5–34 minutes of serial correspondence and write work. The SSD1 split, localization mask, storage, worker count and cache reads can change this substantially.

On the largest local fog example with 74,631 candidates, a final 20-iteration check measured 18.83 ms per reference head and objective forward/backward versus 151.19 ms for D. Both peaked at about 239 MiB allocated including common tensors. The D merge took 276 ms on synthetic confidences. Earlier development runs ranged from 5–33 ms for the reference and 54–126 ms for D. Load and implementation changes affect these results. Full R2 smoke.json measures real update throughput, peak allocation, forward objective time and validation merge time on the target GPU. The full network was unavailable locally. No full training or official scoring was performed during development.
