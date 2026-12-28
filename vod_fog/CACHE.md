# VoD fog and ground-truth cache

The cache pairs each source scan with a clear control and four independent simulated fog levels. The builder keeps the original row order and full XYZI scan, including backscatter and returns outside the scoring grid. It does not run a reconstruction model, remove echoes or inject angular dropouts.

## Ubuntu

From the checkout, run `bash scripts/run_vod_fog_cache.sh start`. This uses the existing Stage II Python with NumPy and six CPU workers. Ctrl+C exits the log view. To run in the foreground use `run` instead of `start`. The output is under `/media/arrubuntu20/SSD_2/VoD_Fog_Benchmark`. The launcher accepts SSD2, VOD, STAGE2_PY, FOG_WORK, WORKERS and RESERVE_GIB environment variables.

Rerun the same command after interruption. The builder checks source and output hashes for each frame and rebuilds incomplete or damaged entries. Changing the source path, split lists, simulator tables, NumPy version or seed requires a separate output directory. The launcher prevents two builds from sharing the same work directory. Read `cache/COMPLETE.json` only after a successful exit. If 20-sweep stacks are missing, the builder writes the LiDAR inputs and labels, reports the affected frames in `cache/missing_radar.txt` and exits without marking the cache complete. Restore those inputs and rerun. No short-stack fallback is used.

For a small portable check use a separate directory and Python 3.10+ with NumPy.

```bash
python -m unittest -v vod_fog.test_cache
python -m vod_fog.cache --vod-root "$VOD" --out "$SSD2/VoD_fog_smoke" --limit 3
```

## Inputs and labels

The default split order is validation, training and test. Each split uses the IDs from the corresponding official LiDAR ImageSets list. The labels describe simulated degradation and do not require object annotations. Keep all versions of a scan in its original split. Estimate thresholds on training or validation and reserve test for the final comparison.

| Level | Condition | Extinction in inverse metres |
|---|---|---:|
| L0 | Clear | 0 |
| L1 | Light | 0.03 |
| L2 | Moderate | 0.06 |
| L3 | Dense | 0.10 |
| L4 | Severe | 0.20 |

Each severity is simulated from the clear scan before cropping. The seed derives from 42, the five-digit frame ID and the level. The injector uses 20 ns tables, gamma 1e-6, noise 10, variant v1 and no gain. It keeps the original parameter initialization order, including the default beta before overriding alpha. The levels follow the [L4DR evaluation protocol](https://github.com/ylwhxht/L4DR#about-fog-simulation-during-training-and-testing). These are new draws with reproducible seeds.

```python
from pathlib import Path
from vod_fog.cache import load_input, load_truth, occupancy

cache = Path("/media/arrubuntu20/SSD_2/VoD_Fog_Benchmark/cache")
sample = ("val", "08334", 3)
sensors = load_input(cache, *sample)
# Run the method on sensors alone. Keep identifiers and severity in the evaluation loop.
observed = occupancy(sensors["lidar"], sensors["radar_from_lidar"])
target = load_truth(cache, *sample)
print(len(observed), target["echo"].sum(), len(target["missing"]), len(target["extra"]))
```

The per-level input archive contains only an N × 4 float32 LiDAR array. L0 is the clear control. Shared inputs contain the calibration and one copy of the existing `radar_20frames_verified_doppler_radial` stack. Radar XYZ is transformed to LiDAR coordinates. RCS, radial velocity, compensated velocity and time index are retained. The transform named `radar_from_lidar` converts LiDAR coordinates to radar coordinates for the scoring footprint. Use `radar=False` in load_input for LiDAR-only methods.

Ground truth is stored separately in `ground_truth/<split>/<frame>.npz`. Never pass L0, echo flags, counterpart scans, severity, seed or target masks to a method evaluating a degraded scan. The loader exposes the following targets for one level.

| Key | Meaning |
|---|---|
| echo | Boolean flag for each full-scan input row. True means the simulator replaced a surface return with a fog echo. Attenuation alone leaves the flag false. |
| clean | Sorted unique clean voxel IDs in the scoring volume, including ground |
| missing | IDs occupied in the clean scan and absent in the observed scan |
| extra | IDs occupied in the observed scan and absent in the clean scan |
| missing_tiles, extra_tiles | 16 × 16 arrays of voxel counts in 2 m × 2 m horizontal tiles indexed by x and y |

Use the same row selection on the echo mask if preprocessing crops or reorders the scan. Row i of L0 is the original counterpart of row i at each severity. A fog point can share a voxel with a valid surface, so point labels and voxel labels answer different questions. Ground truth is independent of the tested radar support rule. A tile contains missing geometry when its missing count exceeds zero. This labels observable geometry loss, not the presence of atmospheric fog in empty space.

The fixed footprint is ±70° in the radar frame within the Stage II LiDAR grid. The grid spans x from 0 to 32 m, y from −16 to 16 m and z from −2 to 2 m with upper bounds excluded. Cell size is 0.20 × 0.20 × 0.25 m. Use `np.unravel_index(ids, (160, 160, 16))` to recover x, y and z indices. Count false removal of true points separately from missed fog echoes. For localization, report coverage of all missing voxels, coverage conditional on support, and false triggers on L0. For reconstruction, report full-grid IoU and additions-only IoU separately.

The CSV files list individual frames and conditions. Each split summary pools voxel counts before computing raw input IoU as (clean − missing) / (clean + extra). These scores describe the input before intervention. They include ground and are distinct from an in-gate non-ground benchmark.

## Attribution

The simulator and losslessly converted lookup tables adapt [Martin Hahner et al., Fog Simulation on Real LiDAR Point Clouds for 3D Object Detection in Adverse Weather, ICCV 2021](https://github.com/MartinHahner/LiDAR_fog_sim), under [CC BY-NC 4.0](LICENSE-Hahner.txt). The adaptation vectorizes the response calculation, converts the dictionaries to float64 NumPy arrays indexed in decimetres and exposes a per-return replacement mask. No VoD data is distributed here.
