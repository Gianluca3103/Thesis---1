# VoD released reconstruction evaluation

Run `bash scripts/run_vod_geometry.sh overnight` on the Ubuntu workstation. It uses
the existing geometry output tree, stage2-clean Python, CUDA Torch and MinkowskiEngine.
Additional inference wheels go into private per-model directories on SSD1. It checks
source revisions, local release fingerprints, the split and fog archives. No detector
runs, training or tuning take place. Radar-diffusion needs trained weights and is excluded.

The target is 1,296 official validation frames at L4, L3, L2, L1 and L0. A seed-3103
permutation determines the frame order, with all levels requested for each frame.
Each release first runs one separate development scan at L4. Workers rotate at scan
boundaries after a short first turn and then roughly eight minutes each. A worker
exceeding one hour in one turn is stopped and recorded as failed. Other releases continue.
A 20 GiB reserve protects SSD1. Relaunch the same revision to resume after an interruption.
An inference error does not count as a zero score. A missing or mismatched R2 cache
is recorded separately. Keep the inputs and code fixed across restarts.

## Reading radar5/reports/released_v1

* `status.json` counts scored frame-level pairs out of 6,480 per job. Each worker
  has a separate log. LiDiff produces both unrefined and refined results.
* `fault.csv` reports the entire faulty region at L1–L4. Each row uses the same
  frame IDs for the observed and reconstructed scores. Positive gain means lower
  Chamfer distance in metres or higher F-score or IoU as a fraction. Missing gains
  indicate incomplete metric validity. L0 is a preservation control.
* `paired.csv` includes all regions and matched controls per cohort. Compare methods
  within a cohort. `controls` covers the independent reference pass. R2 is the existing
  VoD-trained calibrated repair and has different training provenance from the
  zero-shot releases. `_repair` denotes the common train-density repair adapter.
* `comparison.csv` appears once all release workers have scored overlapping pairs.
  It restricts all methods to their shared prefix. Both tables include per-level
  coverage (scored), region eligibility (frames) and counts for missing metric values.
  Treat partial results as progress only. Check status and coverage before reporting
  a final comparison. Use the existing protocol for definitions and dataset limitations.
* JSON equivalents and individual `frames/<job>/<level>/<fid>.json` records are
  saved alongside the reports. Raw XYZ arrays are under `radar5/predictions/released_v1_*`.
  Repair variants are computed during scoring to conserve space.

## Inference compatibility

These are VoD adaptations using author checkpoints, not reproductions on their
original datasets. A2CFlow uses the released two-evaluation student and 256-step
RAFS teacher with undilated local attention implemented in PyTorch in place of
NATTEN. PatchScene loads the EMA network strictly from checkpoint hyperparameters,
uses the published ring utilities and samples with one patch per denoiser call.
LiDiff uses the upstream completion pipeline and networks with a minimal inference
module in place of Lightning, Open3D sampling and exact Euclidean nearest neighbors
via SciPy cKDTree in place of KeOps for single-scan batches. Distance ties and
floating-point reductions may differ from native extensions. The pinned source
files and shared environments are left unchanged. Legacy checkpoints require
trusted pickle deserialization. The hashes bind them to the previous asset run,
and do not independently authenticate the authors.
