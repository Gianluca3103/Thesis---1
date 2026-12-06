# Stage II radar density geometry comparison

The current rule is 12 distinct radar voxels within 1.6 m. This diagnostic
compares it with seven proposed rules on all 1,296 partial-loss validation
frames, using the existing fixed 20-sweep radar, faulty LiDAR, and injector
footprint caches. No model is retrained.

| Distinct radar voxels | Radius (m) |
| ---: | ---: |
| 12 (current baseline) | 1.6 |
| 12 | 2.0 |
| 8 | 1.6 |
| 6 | 1.6 |
| 14 | 2.0 |
| 16 | 2.0 |
| 16 | 2.2 |
| 18 | 2.2 |

Each rule is measured in two places. First, the original radar frame is
filtered by counting distinct radar voxels around each radar voxel, then
cropped to the Stage II region. Second, each Stage II cell must have enough
distinct radar voxels within the rule radius and be wholly inside the
synthetic partial-loss sector. Observed faulty LiDAR voxels are removed from
addition candidates. The unchanged cached 12/1.6 m gate is verified against
the comparator for every frame.

The report includes active and addition cells per frame, the geometric
ceiling on missing-clean-cell recall, the fraction of addition candidates
that truly contain missing clean LiDAR, and the radar encoder input retention.
The latter fraction is a geometry diagnostic rather than a trained model's
precision. Results are reported overall and separately for 30%, 40%, and
50% partial loss. The HTML viewer has eight independent toggles and includes
every qualifying voxel in the selected frames.

Run with the current professor-machine caches:

```bash
BASE=/mnt/3D10B36523559581/Gianluca
DATA="$BASE/sensor_fusion_outputs/sensor_fusion_outputs"
CACHE="$DATA/e2e_pointnetpp1024_lpcr_stage2_partial_only_20261124"
SRC="$BASE/sensor_fusion_outputs/Thesis-1-stage2-architecture-matrix"
OUT="$DATA/stage2_radar_density_geometry_20261206"
PY="$BASE/Sensor-Fusion/.venv_model_v2/bin/python"
mkdir -p "$OUT"
REPO="$SRC" PYTHONPATH="$SRC" "$PY" -u -m scripts.compare_stage2_radar_density_rules \
  --vod-root /mnt/3D10B36523559581/View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC \
  --data-cache-root "$CACHE/fixed_frames" \
  --faulty-root "$CACHE/partial_loss_faults" \
  --fault-region-root "$CACHE/fault_regions" \
  --support-cache-root "$CACHE/radar_support12vox_1p6m" \
  --output-root "$OUT" --query-workers 4 \
  2>&1 | tee "$OUT/geometry.log"
```

Open `viewer/index.html` through a local HTTP server if the file browser
shows HTML source instead of the rendered page. The CSV and JSON reports do
not require a browser.
