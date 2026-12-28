# Synthetic fog on FZI-AURA AEVA

This CPU job uses the original AURA motion-compensated AEVA scans and the existing AEVA 20-sweep Stage II shards. It reuses their exact split, scene and front/rear view IDs, filtered radar and clean ground annotations. It never uses the old sector dropout, keep mask or active gate. The source population is still limited to views admitted by that earlier cache, including its eligibility checks.

## Run on Ubuntu

Run `bash scripts/run_aura_fog_cache.sh start` from the checkout. The default paths under `/media/arrubuntu20/SSD_2` are

* `FZI_AURA_15000keyframes_OS2_AEVA_radar` for the dataset metadata, calibration and AEVA files. No OS2 scans are read.
* `FZI_AURA_AEVA_Stage2/cache` for the prior manifest and shards.
* `FZI_AURA_AEVA_Fog/cache` for the new benchmark and `FZI_AURA_AEVA_Fog/build.log` for progress.

The wrapper uses the existing Stage II Python and the AURA dependencies under the Stage II work directory. It requires Python 3.10+, NumPy and fzi-aura. Compressed PCD files also require the PyArrow version compatible with that environment. No installation or training takes place. Use `run` for foreground execution. In `start` mode Ctrl+C detaches the log viewer. Rerunning the same command validates the source and artifact hashes and reuses finished views.

The default two low-priority workers share CPU and storage bandwidth with training. The job hides all GPUs, uses a separate lock and checks a 20 GiB disk reserve before each timestamp. Control these settings with `WORKERS` and `RESERVE_GIB`. The reserve check cannot prevent other jobs from filling the drive. The path overrides are `SSD2`, `STAGE2_PY`, `AURA_DATA`, `AURA_STAGE` and `AURA_FOG_WORK`.

The build order is validation, training and test. Progress updates after each shard. A successful build writes `cache/complete.json`, with per-view counts in `views.csv` and totals in `summary.json` grouped by split, direction and severity. Reserve the test split for final scoring. Select thresholds on validation.

## Simulation and limits

The simulator uses the [Hahner et al. fog model](https://github.com/MartinHahner/LiDAR_fog_sim) and the existing [attributed 20 ns tables and parameters](../vod_fog/CACHE.md). The [upstream license](../vod_fog/LICENSE-Hahner.txt) applies to that adaptation. There is no View of Delft data dependency.

| Condition | L0 | L1 | L2 | L3 | L4 |
|---|---:|---:|---:|---:|---:|
| Extinction coefficient in inverse metres | 0 | 0.03 | 0.06 | 0.10 | 0.20 |

This is a synthetic stress test. The pulse-response model has no physical calibration for the [FZI-AURA](https://huggingface.co/datasets/fzi-forschungszentrum-informatik/FZI-AURA) AEVA sensors. The signed intensity field is mapped using a fixed exploratory range based on the pilot scan. The proxy is `round(clip((intensity + 80) * 4.25, 0, 255))`. The output signal is rounded equally for direct and fog returns. It is not the native intensity. The model assumes a single origin for each motion-compensated sensor cloud. All levels share the measured radar. This isolates synthetic LiDAR degradation and does not model weather-induced radar changes.

Each condition starts from the original scan in each sensor's coordinates. The random stream is keyed by seed 42, scene, timestamp index, sensor and severity, shared between both views. After simulation, the original transforms, height reference and radar frustums from Stage II are applied independently to each level. Some returns outside the clear crop can create echoes inside it. Consequently the point counts can differ. The grid dimensions are 160 × 160 × 16 with voxel sizes 0.20 × 0.20 × 0.25 m. The crop spans x from 0 to 32 m, y from −16 to 16 m and z from −2 to 2 m, excluding upper bounds. The build rejects inconsistent sensor order or clear geometry and uses the original cached coordinates verbatim for direct returns.

## Reading the data

```python
import csv
from pathlib import Path
from aura_fog import load_input, load_truth

root = Path("/media/arrubuntu20/SSD_2/FZI_AURA_AEVA_Fog/cache")
with (root / "views.csv").open() as stream:
    row = next(r for r in csv.DictReader(stream) if r["split"] == "val" and r["level"] == "3")
key = row["split"], row["frame"], int(row["level"])
sensors = load_input(root, *key)
# Pass only sensors to the method, keeping the condition and identifiers outside.
labels = load_truth(root, *key)
print(sensors["lidar"].shape, sensors["radar"].shape, labels["echo"].sum())
```

The private storage format pools coordinates across severities. Reading entire NPZ archives directly would expose clear geometry and row mappings. Only the decoded result from `load_input` belongs in inference. It gives the current float32 XYZI, an aligned sensor index into `config.json` → `config.lidars`, and the original filtered radar N × 7. Doppler fields remain zero as in the source cache.

Use `load_truth` for scoring or supervision. Its labels include

* `echo`, a boolean per observed row marking simulated soft returns, and `lost`, a boolean per L0 row marking replaced clean returns.
* `clean` and `non_ground`, the clear occupied voxel keys and the subset containing clean non-ground returns. Keys use `(x * 160 + y) * 16 + z`.
* `missing` and `extra`, the differences between clear and observed voxel sets. `missing_non_ground` restricts the missing set to non-ground keys.
* `missing_after_removal`, missing clean keys after removing every labeled echo. This also counts real surfaces hidden by a fog return in the same voxel.
* `missing_tiles` and `extra_tiles`, 16 × 16 arrays of voxel counts in 2 m × 2 m columns. There is no prescribed decision threshold for a damaged tile.

An echo can occupy a real voxel, so a point-level removal score and an occupancy score answer different questions. On L0, all fault masks must be empty. Measure false alarms and damage to clean returns on that control. Keep results separate by severity and direction.
