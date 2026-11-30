# Autoencoder leakage and reconstruction audit — 2026-11-30

## Executive finding

The reported near-100% LiDAR score is a **clean-input-to-same-clean-voxel** result on the Stage-II radar-FOV crop (0.20 × 0.20 × 0.25 m voxels). It is **not evidence of missing-region completion**. Both current LiDAR encoders derive every stride-2 latent coordinate from occupied *clean* voxels; the frozen decoder receives those coordinates and 64 learned values per site. The coordinate support alone gives a 100% target recall ceiling. This is a declared, legitimate autoencoder input path, but it is a serious downstream shortcut if the score is interpreted as reconstruction from faulty LiDAR/radar. The latent representation is larger than the binary occupancy input in a simple float32/int32 size accounting, so this is not meaningful compression.

The current PointNet++ and VoxelNet LiDAR checkpoints are on the professor machine and were **not available locally** for destructive-feature, independent-score, or fresh-process tests. Their exact 99.99998%-class test scores are therefore **not yet independently verified** here. The earlier one-level Minkowski checkpoint was previously audited by the user's professor-machine run: clean-to-clean 100%, zero-feature 0%, and removed-block recall 0% on 64 validation frames. Those are prior results for the *teacher*, not new results for the two current students.

The radar width-1024 PointNet++ checkpoint *was* available in local WSL. On 64 held-out validation frames, independent exact voxel IoU is **60.3305%** (TP 64,988; FP 4,387; FN 38,345). Zeroing learned features drops IoU to **26.25%**, while removing anchor XYZ drops it to **0.12%**. Thus learned features matter, but the decoder also depends strongly on directly supplied input-point coordinates. A coordinate-only anchor baseline gives **30.48%** IoU and 100% precision. The radar latent is not feature-only: it consists of 512 sampled XYZ anchor positions plus 512 × 1024 features.

No exact cross-split reuse was found in the local VoD copy: 5,139 train, 1,296 validation, 2,247 test LiDAR files, with no overlapping IDs, resolved paths, or raw SHA-256 hashes. Temporal sequence overlap and professor-machine cache integrity remain unverified.

## Scope and evidence

- Code audited: repository revision `00c66d4` in `C:\Users\gianl\Desktop\Thesis\radar-stage2-e2e-publish-20261117`. No original architecture, training file, configuration, or checkpoint was changed.
- Local VoD root: `C:\Users\gianl\Desktop\Thesis\View-Of-Delft dataset\view_of_delft_PUBLIC`.
- Radar checkpoint: `/home/gianl/pointnetpp_stage2_radar20_gate12_width1024_batch4_recovered_20261113/model/best_iou.ckpt`, epoch 233, SHA-256 `009058a94d054884ef7280083cdb8b5338b5e9e424f72167590f6d5de249cbf3`.
- Radar validation cache SHA-256: `c5d373a0cb0fffc7d0cf472c621c9c7ddabe882fc31be49cc0d06486221407e3`; it matches the checkpoint identity.
- Current LiDAR checkpoint locations inferred from the professor launcher and user-provided output: `$DATA/lidar_encoder_clean_ablation_20261129/{pointnetpp,voxelnet}/best.ckpt`; frozen decoder path in `scripts/run_lidar_encoder_ablation_professor.sh:14-18`. These files were not present in the local workspace/WSL.
- User-provided evaluation log reports both students selected at **epoch 1**, validation IoU exactly 1.0; PointNet++ test IoU `0.9999998085265062` at threshold 0.30; VoxelNet test IoU `0.9999997127897867` at threshold 0.10. These are original-code claims, not independently reproduced from those checkpoints.
- That log rounds every threshold from 0.05 to 0.95 to `100.00%` on validation. Rounding hides small errors, and the saved student logits/checkpoints are needed to determine whether predictions are genuinely threshold-insensitive or whether evaluation is using stale/incorrect outputs.

## Computational dependency graph

```mermaid
flowchart LR
  L[Raw clean LiDAR] --> C[70-degree crop, Stage-II voxelization]
  C --> X[All clean occupied voxels]
  X --> E[PointNet++ or VoxelNet encoder]
  X --> P[Unique stride-2 parent coordinates]
  E --> F[64 learned values per parent]
  P --> D[Frozen generative Minkowski decoder]
  F --> D
  D --> O[8 candidate fine sites per parent + occupancy logits]
  X -. supervision and teacher distillation only .-> O
  R[Filtered radar + faulty LiDAR] --> G[Radar-gated candidate parents]
  G --> S[Stage-II diffusion]
  R --> S
  S --> FD[Predicted latent features]
  G --> DD[Same frozen decoder at Stage II]
  FD --> DD
```

For radar self-reconstruction, `scripts/radar_encoder_ablation.py:222-231` samples 512 XYZ anchors from the input, encodes local radar features at them, and gives **both** anchor XYZ and features to `AnchorDecoder.forward` (`:184-194`). The decoder explicitly adds a learned offset to the original center. There is no separate feature-only latent in that path.

## Audit checklist

Status definitions: **PASS** = verified by executed test or conclusive code path; **FAIL** = confirmed metric/implementation issue; **WARNING** = meaningful architectural or protocol limitation; **INCONCLUSIVE** = missing evidence. “No leak found” is never inferred merely from a falling loss.

| Check | Status | File and line | Evidence | Severity | Recommended action |
|---|---|---|---|---|---|
| Official split ID/path/raw-file reuse | PASS on local VoD copy | `Fault_Localization_Model/vod_dataset/vod_io.py` split loader; `scripts/audit_autoencoder_splits.py:56-76` | All 8,682 raw files hashed; zero cross-split IDs, paths, or SHA-256 collisions | Low | Repeat hash audit on professor dataset if copies differ |
| Canonical/near-duplicate cloud overlap | PASS on sampled subset | `scripts/audit_autoencoder_splits.py:77-104` | First 64/split: zero canonical-hash collisions; maximum sampled cross-split coarse Jaccard 0.0868 | Low | Extend near-duplicate screen to all frames if sequence concern persists |
| Sequence-level temporal separation | INCONCLUSIVE | VoD split files; audit JSON | No sequence IDs found in local files; numeric adjacency is insufficient evidence | Medium | Obtain official sequence metadata/timestamps and group by recording |
| Augmentation before split / validation augmentation | PASS by inspected pipeline | `models/lidar_minkowski_ae_data.py:57-107`; `scripts/train_pointnetpp_stage2_radar.py:54-74` | Official split resolved before LiDAR voxelization; no LiDAR augmentation in this AE; radar random return selection is training-only, validation selection deterministic | Low | Keep split/transform order explicit in manifests |
| LiDAR cache content matches raw files | INCONCLUSIVE | `models/lidar_minkowski_ae_data.py:70-106` | Manifest checks split/IDs/grid but cached `.npz` contents lack raw-file digest | Medium | Recompute and compare a random sample, then hash all caches if mismatch |
| Radar cache split and checkpoint identity | PASS for audited checkpoint | `scripts/pointnetpp_stage2_radar_data.py:119-158`; `scripts/train_pointnetpp_stage2_radar.py:175-188` | Saved validation manifest hash matched local cache; per-frame ID/version checked | Low | Keep manifest check in future evaluations |
| Train-only radar normalization | PASS by code | `scripts/pointnetpp_stage2_radar_data.py:169-183`; `scripts/train_pointnetpp_stage2_radar.py:198-209` | Scale fitted on train split; reused from checkpoint for eval | Low | Preserve fitted scale in checkpoint |
| Train/eval checkpoint and mode | PASS by code for radar; LiDAR checkpoint identity pending | `scripts/train_pointnetpp_stage2_radar.py:91-99,172-195,271-287`; `scripts/train_lidar_encoder_ablation.py:139-156,295-325` | Eval uses `.eval()`, no-grad, validation-selected best; test not used for optimization in code | Low | Verify professor checkpoint metadata and test cache |
| Pretrained frozen LiDAR decoder provenance | INCONCLUSIVE | `scripts/run_lidar_encoder_ablation_professor.sh:14-18`; `scripts/train_lidar_minkowski_ae.py:163-205` | Teacher training code uses train/validation separately, but actual saved teacher checkpoint and its dataset hashes were unavailable locally | Medium | Inspect checkpoint identity and match saved raw/cache split IDs |
| LiDAR clean coordinate support | WARNING | `models/lidar_encoder_ablation.py:21-27,127-129`; `models/radar_lidar_stage2/minkowski_completion.py:202-211` | Every parent is derived from clean occupied cells and passed to decoder; all target fine cells are within its 8 children | Critical for completion claims | Report coordinate support as part of latent; evaluate candidate support from faulty/radar independently |
| LiDAR ground-truth-assisted decoder output | PASS for one-level path by code; current checkpoint runtime pending | `scripts/train_lidar_encoder_ablation.py:81-95,113-125`; `models/lidar_minkowski_ae.py:99-128` | Student decoder called with `fine_targets=None`; clean target labels and teacher codes affect loss only. One-level model has no internal target-forced pruning | Medium | Run fresh-process student audit on saved checkpoints |
| VoxelNet fine geometry in encoded features | WARNING | `models/lidar_encoder_ablation.py:90-111` | Fine voxel centers, offsets inside each parent and occupancy ones enter the VFE; a 64-float code per parent can represent its 8 child occupancy bits | High | Compare trained features against zero, constant, shuffled and coordinate-only baselines |
| PointNet++ clean-derived query positions | WARNING | `models/lidar_encoder_ablation.py:52-69` | Set abstraction queries parent centers computed from clean occupied sites; no fine XYZ tensor is passed directly to the decoder | High | Test with radar-derived parent queries and false sites |
| LiDAR skip / coordinate-map bypass | WARNING, no fine-site bypass identified by code | `models/lidar_minkowski_ae.py:88-97`; `models/radar_lidar_stage2/minkowski_completion.py:202-211` | New sparse tensor constructed from declared parents and codes. Clean-derived parent support remains a major information path | High | Verify three-process export/decode/score on student checkpoints |
| LiDAR negative occupancy learning | PASS within clean-parent candidate support | `models/lidar_minkowski_ae.py:107-115`; `scripts/train_lidar_encoder_ablation.py:90-95` | BCE includes occupied and empty children of clean parents; full validation has 6,238,913 occupied of 20,019,552 candidates | Medium | Also train/test with false and missing *parent* sites |
| Target/prediction identity and metric accumulation | PASS by code; independent current LiDAR replay pending | `scripts/train_lidar_encoder_ablation.py:81-125,139-185`; `models/lidar_minkowski_ae_data.py:33-54` | Decoder logits determine prediction; clean cells supplied as target; micro TP/predicted/target summed across frames. No union with input in reported IoU | Medium | Replay saved checkpoints through independent reference metric |
| LiDAR recall ceiling under clean support | WARNING | `models/lidar_encoder_ablation.py:21-27`; coordinate audit JSON | 100% is guaranteed by construction, independent of feature quality | High | Show recall under radar/faulty support separately |
| Radar anchor XYZ side channel | WARNING | `scripts/radar_encoder_ablation.py:222-231,184-194` | Anchor-only IoU 30.48%; zero centers IoU 0.12%; exact anchor centers explicitly enter decoder | High | Declare coordinates in latent; compare to feature-only/alternative-center baseline |
| Radar learned feature contribution | PASS | `scripts/audit_radar_autoencoder_latents.py` | Original 60.33%, zero features 26.25%, cross-scene features 22.43%; three-seed corruption curve declines | High | Keep coordinate and feature ablations in model selection |
| Radar point count and loss mismatch vs LiDAR | WARNING | `scripts/train_pointnetpp_stage2_radar.py:54-74,91-126`; `scripts/radar_encoder_ablation.py:234-249` | Input sampled/repeated to 2,048 returns; output 2,048; target metric uses full filtered radar; optimized Chamfer/close/attribute, not voxel BCE | Medium | Compare at matched input/target support and matched objective before architectural conclusion |
| Radar out-of-grid metric handling | FAIL (small observed bias) | `scripts/official_dpcc_radar_data.py:126-130` | Original `_voxel_keys` drops out-of-grid output. Independent score counts 3 extra unique false-positive voxels on 64 frames (4 output points). Original IoU is ~0.0017 pp higher on this subset | Low | Count out-of-grid predictions as false positives, or explicitly report exclusion |
| Independent reference IoU known-answer cases | PASS | `scripts/audit_autoencoder_reference.py`; `tests/test_autoencoder_reference_audit.py` | 13 tests pass, including duplicates, batch IDs, threshold, empty unions, out-of-grid case and separate-file scoring | Low | Use for professor student replay |
| Independent radar checkpoint IoU | PASS on 64-frame subset | Radar audit JSON | TP 64,988; FP 4,387; FN 38,345; IoU 60.3305%, micro over unique voxels | Medium | Run all 1,296 frames for final exact comparison |
| Independent current LiDAR PointNet++/VoxelNet IoU | INCONCLUSIVE | `scripts/audit_lidar_encoder_latents.py` | Checkpoints absent locally; original log alone cannot prove exact counts | Critical | Run prepared script on professor checkpoint, both variants |
| LiDAR meaningful compression | FAIL as a compression claim | `models/lidar_encoder_ablation.py:21-27,42-129`; full-val coordinate audit | 2,502,444 parents for 6,238,913 fine voxels; 64 float32 features + 3 int32 coords/site ≈670.7 MB versus 74.9 MB for fine XYZ int32, **8.96× larger** | High | Declare representation size; if compression matters, reduce site count/width or use entropy coding |
| Radar meaningful compression | FAIL as a compression claim | `scripts/radar_encoder_ablation.py:197-231` | Per frame 512 × (3 anchor coords + 1,024 features) float32 ≈2.10 MB versus 2,048 × 7 float32 ≈57 KB, **36.68× larger** | High | Report full anchor+feature size; compress only if needed for thesis claim |
| LiDAR geometric fidelity below voxel resolution | INCONCLUSIVE | `models/lidar_minkowski_ae_data.py:19-30` | Model reconstructs occupied voxel IDs/centers, not subvoxel point offsets or original returns | Medium | Report raw-point Chamfer/F1 at several radii; do not call voxel IoU point accuracy |
| Downstream clean-support to radar-support shift | WARNING | `scripts/train_stage2_minkowski_completion.py:87-116,175-185`; `models/radar_lidar_stage2/minkowski_completion.py:41-54` | Autoencoder sees occupied clean parents; diffusion sees radar-gated candidates, including empty and missing-clean parents; clean latent codes absent at some sites become zero target codes | Critical | Measure decoder oracle and actual prediction under radar candidate support |
| Fresh-process decoder execution | PASS for radar; INCONCLUSIVE for current LiDAR students | `scripts/audit_radar_fresh_decode.py`; `scripts/audit_lidar_fresh_decode.py` | Radar frame 00032 decoded in a new process from only 512 anchors + features: IoU 57.94%, TP 1,116, FP 68, FN 742. LiDAR student test awaits checkpoint | High | Run the three LiDAR phases on both students |

## Executed adversarial experiments

### Radar PointNet++, epoch 233, first 64 usable validation frames

All scenarios used exactly the same 64 frame IDs and independent 0.2 × 0.2 × 0.25 m voxel-set IoU. The original model's reported exact voxel score excludes out-of-grid points; the reference counts those as FP. Stochastic rows used seed 3103 below; seeds 3104 and 3105 gave the same qualitative result.

| Latent / coordinate intervention | IoU | TP | FP | FN | Chamfer (m²) | Δ IoU |
|---|---:|---:|---:|---:|---:|---:|
| Trained anchor XYZ + learned features | 60.33% | 64,988 | 4,387 | 38,345 | 0.01862 | — |
| Zero learned features | 26.25% | 41,342 | 54,190 | 61,991 | 0.05207 | −34.08 pp |
| Constant ones | 3.59% | 7,442 | 104,236 | 95,891 | 0.76113 | −56.74 pp |
| Standard Gaussian features | 1.03% | 2,311 | 121,799 | 101,022 | 2.03191 | −59.30 pp |
| Mean/variance-matched Gaussian | 23.26% | 36,606 | 54,046 | 66,727 | 0.07245 | −37.07 pp |
| Shuffle features between sites | 22.13% | 35,198 | 55,734 | 68,135 | 0.09060 | −38.20 pp |
| Replace with another scene's features | 22.43% | 35,385 | 54,410 | 67,948 | 0.08906 | −37.90 pp |
| Permute feature channels | 21.89% | 38,118 | 70,861 | 65,215 | 0.07736 | −38.44 pp |
| Untrained encoder + trained decoder | 24.85% | 41,028 | 61,781 | 62,305 | 0.05840 | −35.48 pp |
| Entirely untrained model | 28.55% | 37,188 | 26,923 | 66,145 | 0.05264 | −31.78 pp |
| Zero anchor XYZ; retain features | 0.12% | 133 | 7,438 | 103,200 | 81.54402 | −60.21 pp |
| Shuffle anchor XYZ relative to features | 22.08% | 35,108 | 55,681 | 68,225 | 0.09088 | −38.25 pp |
| Original sampled anchors alone, no learned decoder | 30.48% | 31,493 | 0 | 71,840 | 0.06115 | −29.85 pp |
| Corrupt 10% of feature values | 46.46% | 59,398 | 24,502 | 43,935 | 0.02301 | −13.87 pp |
| Corrupt 25% | 40.45% | 55,525 | 33,944 | 47,808 | 0.02809 | −19.88 pp |
| Corrupt 50% | 34.54% | 49,410 | 39,714 | 53,923 | 0.03598 | −25.79 pp |
| Corrupt 75% | 29.44% | 42,200 | 39,994 | 61,133 | 0.04853 | −30.89 pp |
| Corrupt 100% | 23.17% | 36,409 | 53,809 | 66,924 | 0.07229 | −37.16 pp |

This checkpoint is not a pure coordinate copier: feature destruction causes a large drop. It is also not a feature-only structural latent: the sampled input anchors provide substantial geometry, and the decoder cannot reconstruct spatial position when they are removed. A randomly initialized decoder still gets 28.55% IoU with the original anchors on this subset; architecture plus coordinate input explain much of that baseline.
The audit JSON contains the precision, recall, F1, total predicted/target occupied voxels, input/output point counts, micro/macro IoU and empty-scene count for every row. The three seeds' progressive-corruption curves are plotted in `docs/audit_radar_corruption.png`.

### LiDAR coordinate-only test, all 1,296 validation frames

This is a checkpoint-free geometry baseline, not a reconstruction result for either current student. The targets are the exact clean voxel input of the autoencoder.

| Input to deterministic rule | IoU | TP | FP | FN |
|---|---:|---:|---:|---:|
| Copy clean occupied voxels (sanity check) | 100.00% | 6,238,913 | 0 | 0 |
| Mark all 8 children of every clean-derived parent occupied | 31.16% | 6,238,913 | 13,780,639 | 0 |
| Drop 30% of clean parents, then mark all children | 27.50% | 4,368,357 | 9,647,843 | 1,870,556 |
| Shift parent sites, then mark all children | 18.18% | 4,040,065 | 15,979,487 | 2,198,848 |

The clean parents impose complete coverage before any learning; the decoder's learned occupancy classification must remove false children. Loss on 8 children per clean parent contains both positives and negatives. The experiment does not show ability to generate missing *parents*.

### Previous teacher-only audit supplied by user

The earlier audit of the **original Minkowski LiDAR autoencoder**, on 64 validation frames, reported 417,777 fine voxels, 162,729 latent sites, 8 candidate children/site; clean-to-clean IoU 100%; zero-feature IoU 0%; 30% masked parent blocks yielded clean-target IoU 70.00% and **0% recall of removed voxels**. The target-free decoder output was identical to its evaluation output. This supports the clean-parent dependency but does not replace tests on the current PointNet++ or VoxelNet student checkpoints.

## Why LiDAR and radar differ

The LiDAR task supplies *every* clean occupied voxel and tests reconstruction of the same coarse binary occupancy. Its student output sites are the clean-derived 2× downsampled coordinates; every positive target is structurally reachable. It optimizes BCE at generated children and distills a previously trained clean LiDAR latent. The radar task samples 2,048 returns from filtered 20-sweep input, retains 512 original XYZ anchors, predicts 2,048 points, optimizes Chamfer/close/attribute loss, then scores voxel overlap against the full filtered radar cloud. These are different targets, losses, coordinate priors and effective point counts. The 100% versus 60% comparison does not isolate sensor difficulty or encoder quality.

The LiDAR metric is limited to the calibrated radar-FOV crop; `models/lidar_minkowski_ae_data.py:19-30` removes points outside that crop before input/target voxelization. A 100% exact voxel IoU here says nothing about original subvoxel positions, intensity, or the rest of the LiDAR frame. Finer 0.05 m fidelity cannot be inferred from a decoder that outputs only 0.2 × 0.2 × 0.25 m occupancy cells.

## Downstream thesis implications and minimal corrections

1. **Report the clean-site channel explicitly.** The current LiDAR latent is `(clean-derived parent coordinates, 64 features)`; the radar latent is `(sampled input anchor XYZ, 1,024 features)`. Both are information-rich and larger in raw bytes than their stated inputs.
2. **Evaluate on actual Stage-II support.** For the frozen LiDAR decoder, compare clean parents/clean features, clean parents/random features, clean parents plus false sites, radar-gated parents/oracle clean-aligned features (label clearly as an oracle), radar-gated parents/random features, and radar-gated parents/diffusion features. Score missing-cell and full-scene IoU separately. The current clean-to-clean score cannot substitute for these tests.
3. **Account for absent parents.** `gather_codes` in `models/radar_lidar_stage2/minkowski_completion.py:57-74` assigns a zero target code where a radar parent has no clean latent. That makes the diffusion target distribution and decoder behavior on empty sites materially different from clean autoencoder training.
4. **Tighten metric accounting.** Count out-of-grid radar predictions as FP, or explicitly print the number excluded. The detected bias is tiny on 64 frames but the rule should be correct.
5. **Preserve honest claims.** Current evidence supports “near-perfect reconstruction of the autoencoder's own clean voxelized input,” subject to independent checkpoint replay. It does not support “near-perfect recovery of missing LiDAR,” “lossless original point-cloud reconstruction,” or “compressed latent representation.”

## Reproducibility and pending tests

Diagnostic scripts are separate from all training/model code:

- `scripts/audit_autoencoder_splits.py` → `docs/audit_vod_splits_local.json` (all raw file SHA-256s; first 64/split canonical and near-duplicate screen).
- `scripts/audit_autoencoder_reference.py` and `tests/test_autoencoder_reference_audit.py` (13 passing known-answer tests).
- `scripts/audit_lidar_coordinate_baselines.py` → `docs/audit_lidar_coordinates_val1296.json`.
- `scripts/audit_radar_autoencoder_latents.py` → `docs/audit_radar_latents_wsl_64frames*.json` (seeds 3103, 3104, 3105).
- `scripts/audit_radar_fresh_decode.py` → `docs/audit_radar_portable_score.json`; frame 00032 was exported, decoded, and scored in three distinct processes.
- `scripts/plot_autoencoder_audit.py` → `docs/audit_radar_corruption.png`.
- `scripts/audit_lidar_encoder_latents.py` and `scripts/audit_lidar_fresh_decode.py` are prepared for both professor-machine student checkpoints. **They have not been executed on those checkpoints.**
- `scripts/run_lidar_encoder_audit_professor.sh` runs both student ablation suites and their three-process portability checks against the existing checkpoints; it does not train or alter them.

The commands used locally were:

```powershell
cd 'C:\Users\gianl\Desktop\Thesis\radar-stage2-e2e-publish-20261117'
$PY='C:\Users\gianl\miniconda3\python.exe'
$VOD='C:\Users\gianl\Desktop\Thesis\View-Of-Delft dataset\view_of_delft_PUBLIC'
& $PY -m scripts.audit_autoencoder_splits --vod-root $VOD --canonical-per-split 64 --output-json docs/audit_vod_splits_local.json
& $PY -m scripts.audit_lidar_coordinate_baselines --vod-root $VOD --cache-root docs/audit_lidar_cache --split val --limit 0 --seed 3103 --output-json docs/audit_lidar_coordinates_val1296.json
& $PY -m pytest tests/test_autoencoder_reference_audit.py -q
```

The 64-frame radar run used WSL Ubuntu 24.04 with the existing compiled PointNet++ operator; seeds 3104 and 3105 repeated the stochastic ablations on the same frame IDs:

```bash
export PYTHONPATH=/mnt/c/Users/gianl/Desktop/Thesis/radar-stage2-e2e-publish-20261117:/home/gianl/radiff_vae_vod5_local_20261112/upstream/D-PCC/models:/home/gianl/radiff_vae_vod5_local_20261112/upstream/D-PCC/models/pointops
export LD_LIBRARY_PATH=/home/gianl/venvs/stage2-local/lib/python3.12/site-packages/torch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export OMP_NUM_THREADS=4
/home/gianl/venvs/stage2-local/bin/python -m scripts.audit_radar_autoencoder_latents \
  --checkpoint /home/gianl/pointnetpp_stage2_radar20_gate12_width1024_batch4_recovered_20261113/model/best_iou.ckpt \
  --cache-root /home/gianl/pointnetpp_stage2_radar20_gate12_large_20261113/cache \
  --limit 64 --seed 3103 \
  --output-json /mnt/c/Users/gianl/Desktop/Thesis/radar-stage2-e2e-publish-20261117/docs/audit_radar_latents_wsl_64frames.json
```

After the diagnostic code is made available on the professor machine, run `AUDIT_LIMIT=64 bash scripts/run_lidar_encoder_audit_professor.sh` from that checkout. Set `AUDIT_LIMIT=0` for all 1,296 validation frames. The launcher verifies both saved student checkpoints, the exact frozen decoder, the VoD paths and the cache before running; its outputs go under `$DATA/lidar_encoder_clean_ablation_20261129/audit_20261130/`.

**Still inconclusive:** current LiDAR student feature-destruction, false-parent, independent metric, and fresh-process tests; raw cache contents versus professor files; sequence-level temporal overlap; full 1,296-frame radar latent ablations; raw-point geometric fidelity at 0.05–1.0 m; density-matched LiDAR/radar comparison; and Stage-II oracle versus actual candidate-support tests. The saved professor checkpoints and caches are required for the LiDAR and Stage-II experiments. No result has been invented for those checks.
