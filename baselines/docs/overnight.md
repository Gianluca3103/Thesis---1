# VoD released reconstruction evaluation

Run `bash scripts/run_vod_geometry.sh serial` on the Ubuntu workstation. It uses
the existing geometry output tree, stage2-clean Python, CUDA Torch and MinkowskiEngine.
Additional inference wheels go into private per-model directories on SSD1. It checks
source revisions, local release fingerprints, the split and fog archives. No detector
runs, training or tuning take place. Radar-diffusion needs trained weights and is excluded.

The target is 1,296 official validation frames at L4, L3, L2, L1 and L0. A seed-3103
permutation determines the frame order, with all levels requested for each frame.
Each release first runs one separate development scan at L4 unless it already passed.
Run A2CFlow Student, A2CFlow Teacher, LiDiff with its refiner, and PatchScene in that
order. Only one inference process runs at a time, with no turn or one-hour timeout.
Six CPU scorers process saved predictions. The next release waits for the current
one to finish inference and scoring. Failures are recorded and the queue continues.
A 20 GiB reserve protects SSD1. Relaunch the same revision to resume after an interruption.
An inference error does not count as a zero score. A missing or mismatched R2 cache
is recorded separately. Keep the inputs and code fixed across restarts.

## Switching an existing f92afa0 run

Supply the old controller PID as the argument after `serial` when switching from
the f92afa0 round-robin launcher. With no job lock held the argument is ignored.
With a busy lock the switch checks the previous run plan, inputs, checkpoint
hashes, controller, log, process owner, locks and CPU pool before sending signals.
It saves a checkpoint and retires only that controller and its six CPU scorers.
The current GPU subprocess retains both locks until its ordinary turn finishes.
The new runner then saves a second checkpoint, replays the saved per-scan scores,
and fills missing scores and predictions. The displayed counts can briefly start
near zero during replay. Relaunch without a PID after a normal interruption.

The `checkpoints/` subdirectories contain report copies, identities and a resume
index. The pretrained weights, immutable predictions and individual score JSONs
remain in place. Keep those directories together. No training state is created.
The original plan stays in place. The serial plan pins the upgraded code.
Worker interpreters use UTF-8. LiDiff reconstructs its DPM scheduler on CPU before
each scan, then the original sampler transfers it to CUDA. Its new prediction prefix
is `released_v1_v2_lidiff` so identities from the failed probe stay untouched.

## Reading radar5/reports/released_v1

* `queue.json` names the active release. `status.json` counts scored frame-level
  pairs out of 6,480 per job. Each worker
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
