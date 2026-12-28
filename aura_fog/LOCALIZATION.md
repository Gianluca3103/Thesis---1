# AURA AEVA fault localization

## Full XGBoost run

For the complete 2 m experiment, run `XGBOOST_ALL=1 WORKERS=4 bash scripts/run_aura_localization.sh start`. This replaces the default comparison's 500,000-tile sample with every training tile, fitting XGBoost alone on CPU. For 21,422 training views, five conditions and 256 tiles per view this is 27,420,160 rows. It reuses the same extracted features, trains the same 80 trees and uses scene-disjoint validation and test splits. The raw training matrix needs about 1.53 GiB of RAM, plus XGBoost buffers. Only a small subset of maps is rendered. All test views count toward the metrics.

The `scene-split-2m/all-xgb-*` directory includes the usual reports plus `gate_audit.csv` and `scene_bootstrap_95.json`. Read the rows with `scene=all` for pooled results. The audit also reports each test scene separately. The intervals resample complete test scenes 2,000 times at fixed trained weights and validation cutoffs. They describe scene variability and exclude training randomness. A single scene cannot provide an interval.

* **Joint coverage** is the number of missing voxels that pass both the predicted tile mask and the cached radar criterion, divided by all missing voxels. It is the maximum possible recall for additions restricted to these sites with no echo removal. Actual recall depends on the reconstruction network.
* **Candidates** count unobserved, radar-supported voxel centres in flagged tiles. The audit explicitly excludes every observed voxel. It uses the entire evaluation grid with cached radar support. Any additional frustum or model filters may reduce the candidate count. No points are added or removed.
* **Intact candidates** fall in tiles containing clear surfaces with zero missing voxels. **Empty candidates** fall in tiles with no clear occupancy. **Non-target candidates** include all permitted locations outside the missing ground truth, including unoccupied sites within genuinely damaged tiles. Candidate counts measure exposure to possible false additions. Only a reconstruction evaluation can measure actual false additions.
* Thresholds include the pooled validation objective and an additional 1% limit for each validation severity, applied with a single common threshold at inference. The test set can exceed these rates.

The three strategies answer one question. Does this bird’s-eye-view tile contain at least one clear voxel that has disappeared from the observed cloud? This is a missing-surface benchmark. It leaves fog echoes in place. It never uses the old sector mask, scores the full 32 m × 32 m view, and does not edit measurements or run the reconstruction model.

## Launch on SSD2

Run `WORKERS=2 TILE_METRES=2 bash scripts/run_aura_localization.sh start`. Read `/media/arrubuntu20/SSD_2/FZI_AURA_AEVA_Localization/run.log` for progress. Ctrl+C detaches the log viewer. Run the same command after interruption to reuse verified feature chunks. The script waits for a running AEVA fog build, then uses its cache. If incomplete, it first resumes the [AEVA fog builder](README.md). The CPU-only XGBoost wheel goes into the localization output directory if needed. The Python environment needs NumPy and SciPy. No GPU is used.

The default 2 m grid matches the cache’s missing-tile counts. To compare three scales sequentially, use `TILE_METRES="2 1 0.5"`. Each scale reads the cache independently. The 0.5 m grid assigns the original 0.2 m voxels by their centres. Tile size changes prevalence and task difficulty, so compare methods at a common resolution. Keep the disk reserve with `RESERVE_GIB=20`. Path overrides are `SSD2`, `AURA_FOG_WORK`, `LOCALIZATION_OUT`, `AURA_STAGE`, `AURA_DATA` and `STAGE2_PY`.

The script writes `scene-split-2m/results-*/comparison.html`, `metrics.csv`, `report.json`, `thresholds.json`, `models.npz` and `xgboost.json`. Open the HTML locally to inspect error maps for up to 16 test views. The table covers the entire held-out split. Metrics are fractions in the CSV and JSON files. Blank values or null indicate an undefined denominator.

## What goes into each score

1. **Density discrepancy.** Learn mean clear LiDAR occupied-voxel count per direction, 4 m range band and logarithmic radar count bin. Shrink towards the direction and range mean with ten pseudo-observations. Compute the fractional deficit relative to the expected count and multiply by R/(R+3), with R the local distinct radar voxel count. This gives zero when there is no radar evidence in the tile.
2. **LiDAR visibility.** Learn clear signal and distant-return profiles in eight angular sectors and nine radial bands per direction. Estimate the nonnegative slope of log signal loss against distance with sector estimates shrunk toward the current view. Combine 70% predicted attenuation with 30% deficit in distant occupied voxels. This heuristic never uses radar. Its score is a visibility proxy and has no physical calibration.
5. **Statistical fusion.** Compare L2-regularized logistic regression with 80 shallow CPU XGBoost trees. Both use the same features, including the first two scores, local and surrounding densities, range, radar strength and persistence over 20 sweeps, LiDAR count and signal. Pool up to 500,000 uniformly sampled training tiles with a fixed seed. Predict once per tile and preserve the score for thresholding.

Training uses only training scenes, with L0 training views providing the healthy references. A feature vector sees one observed LiDAR view and its aligned radar. The reference models use the front or rear direction known from sensor setup. No paired clear geometry, fog level, simulator mask or label is passed to the predictors. All conditions and both views of each scene remain in the same split. The loader rejects overlapping scene IDs.

For the separately labeled single-scene pilot, `--temporal-pilot` requires exactly 36 paired timestamps. Twelve train, eight calibrate and eight evaluate, with gaps of four timestamps between sets to separate the radar histories. This option is absent from the Ubuntu launcher. The pilot measures temporal transfer within one scene and cannot estimate generalization to new scenes.

## Evaluation

Select one cutoff per strategy and policy by pooled validation tile IoU, on a score grid of 0.0001, breaking ties in favour of higher thresholds. Keep the cutoff fixed across held-out scenes, directions and fog levels. The three pooled limits restrict false activation on intact surfaces to 1%, 5% or 10% during validation. An extra policy limits validation activation to 5% at each individual severity with one common threshold. These limits can be exceeded on test data.

* **Tile IoU, precision, recall and accuracy** use all tiles. An affected tile has at least one missing voxel, ground included. Predicting an empty tile as damaged counts as a false positive. Large empty areas can inflate accuracy.
* **Intact flagged** divides falsely activated tiles containing at least one clean return and zero missing voxels by all such tiles. This measures erroneous permission to reconstruct. Actual damage depends on the downstream reconstructor.
* **Missing covered** counts missing voxels inside predicted tiles divided by all missing voxels. The supported variant restricts both counts to missing voxels within 1.6 m of at least six distinct cached radar voxel centres in 3D. The cached radar has already been filtered. Treat this as a support diagnostic, separate from the original gate built on raw sweeps.
* L0 checks false alarms. L1 or L2 can contain echoes with little missing geometry. Look at per-level counts before interpreting the aggregate scores. The simulator uses a synthetic AEVA intensity proxy. A method could learn the simulator’s signal response, so real fog validation is still necessary.

## Single-view prediction

```python
import json
from pathlib import Path
from aura_fog import load_input
from aura_fog.localization import Fusion, localize

def predict(result_dir, fog_cache, split, frame, level, side):
    models = Fusion.load(result_dir)
    thresholds = json.loads((Path(result_dir) / "thresholds.json").read_text())
    cuts = {name: rules["each_level_5pct"] for name, rules in thresholds.items()}
    sensors = load_input(fog_cache, split, frame, level)
    return localize(*models, sensors["lidar"], sensors["radar"], side, cuts)
```

The result maps each method name to its score image and boolean tile mask indexed by x, y. Keep the cache selector outside inference. The masks identify candidate regions only.
