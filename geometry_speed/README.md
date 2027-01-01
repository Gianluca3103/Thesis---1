# Resuming the VoD evaluation with measured inference optimizations

Run `bash scripts/start_vod_optimized.sh` from the pinned source tree on the Ubuntu
workstation. This launcher is for a cc29f26 serial evaluation with complete controls
and both A2CFlow models scored. The same command resumes the optimized run after
it has stopped. For a second terminal use the Stage II Python interpreter with
`scripts/watch_vod_geometry.py --optimized`. Closing the viewer leaves inference running.

## Transition and provenance

The switch checks the existing plan, source revisions, weights, R2 policy, locks,
process owner, launch directory, command lines, log and child processes. If the
old serial controller is active, it saves a progress snapshot, pauses scheduling
and waits up to four minutes for a complete scan. Only verified old job processes
receive termination signals. Unverified process sets are left alone. There is no
mid-scan checkpoint in either sampler. The last incomplete pair, if any, is kept
under `interrupted/` and regenerated as a unit. The old progress viewer will become
stale. Old reports and PatchScene 50-step arrays are retained.

The optimized run uses the same VoD IDs, levels L4 through L0, 5-sweep controls,
frozen weights, per-frame seeds, input transformations, region masks and scorer.
A2CFlow and controls reuse existing saved results. LiDiff appends missing
predictions to the previous series, tagging new timing records by implementation.
PatchScene 10 starts a separate series in `radar5/predictions/released_v1_patchscene10`.
Its 10-step single-frame inference follows the timestep choice in
[PatchScene, Table 3 and accompanying text](https://arxiv.org/pdf/2606.03915).
The authors' [example invocation](https://github.com/AFARI-Research/PatchScene)
uses 15 and the CLI default is 50. Changing steps changes the predictions.
This is a VoD adaptation with released weights. The different step counts must
remain separate in any comparison.

## Checks and limitations

The [LiDiff](https://www.ipb.uni-bonn.de/pdfs/nunes2024cvpr.pdf) configuration
retains 50 DPM steps, guidance 6.0 and the 6x refiner. The cached matcher reuses
indices only for identical ordered coordinates within a scan. A single support
point always has index zero. The private Torch binding lets the CUDA allocator
reuse free blocks across layers. The optional PyKeOps worker evaluates squared
Euclidean distance on bounded integer voxel coordinates on the GPU. Ties and
out-of-bound inputs use SciPy to preserve the previous implementation's
neighbor choices. PyKeOps dependencies install into the experiment runtime.
An unavailable extension or a failed optional trial is skipped. A failed
accelerated LiDiff inference retries using the baseline backend.

Each accelerated LiDiff candidate must match all 800 reference lookups on one
warm-up development scan. Timing excludes warm-up, data loading, scoring and
saving. Tests use the same three development pairs from L4, L2 and L0 per
candidate, evaluating both raw and refined outputs for LiDiff. PatchScene
compares denoiser microbatches 1, 2, 4 and 8 against batch 1 at **10 steps**
with the same seven rings and fusion. No automatic mixed precision is enabled.

A candidate must reduce median inference time by at least 5% and keep each
development pair within 0.001 m of the reference full-region Chamfer distance,
0.001 absolute F-score at 0.2 m and 0.5% relative output count. These are
engineering checks on three examples, not proof of numerical identity across
VoD. Their cutoffs are project choices. The reference is retained when no
candidate qualifies. Selection uses no validation scores and is frozen on resume.

## Outputs

Under `radar5/reports/optimized_v1`, see `bench/` for measurements,
`*.selection.json` for selected options, `*.timing.json` for per-backend
validation time after completion, and `comparison.csv`, `paired.csv` and
`fault.csv` for geometry. The summary latency field for LiDiff can combine
old and new timings. Use the per-backend timing files for speed comparisons.
The viewer estimates remaining time from recent file timestamps. It takes up
to 20 new scans for old timings to leave the window. An aggregate table is
final only after the common evaluation covers all 6,480 pairs. A 20 GiB free
space reserve remains in effect.
