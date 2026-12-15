# TULIP geometric refinement

The refiner consumes frozen combined XYZ and emits exactly one XYZ per input index. The Stage II merger and both reconstruction heads are reused as-is. The learned operation is used only for reconstructed returns that have a unique native pixel and a calibrated ray intersecting the same Stage II voxel.

The range network adapts the [official TULIP implementation at 76203bf](https://github.com/ethz-asl/TULIP/tree/76203bfe75dfb50a5d8d07af0196f8296f243cda). It uses 1×4 row tokens, alternating 2×8 rectangular window and shifted-window blocks, hierarchical patch merging and unmerging, and U-Net skip connections. It reads a full image at once and adds a full-scene attention layer at the coarsest resolution so each output can use context across the sweep. The last linear layer undoes 1×4 tokenization and crops internal padding back to the original angular grid. Width 96 and depths 2/2/2/2 match TULIP Base. A shorter or narrower model can be selected for development.

## Required inputs

- The existing frozen `ground/<split>/<frame>.npz` and `radar/<split>/<frame>.npz` exports and their manifests. By default the detector workflow placed these under `$BASE/Object_Detection/SVEFusion/reconstruction`.
- The existing Stage II fault cache and fault sectors. Packing uses the original faulty cache as measured LiDAR and gives LiDAR-head additions priority using the existing merger. The packed scene keeps the footprint of those source scans. For wider measured context, provide a complete combined scene snapshot from the same frozen pipeline.
- A **calibrated native 360-degree ray grid**. VoD distributes deskewed XYZ and reflectance. The project’s existing estimated beam tables and virtual bins do not provide calibrated return rays. No factory beam table or native azimuth bin count is assumed. The calibration must be expressed in the same LiDAR reference frame as the frozen points. [VoD sensor and data documentation](https://github.com/tudelft-iv/view-of-delft-dataset/blob/main/docs/SENSORS_AND_DATA.md)

The JSON uses `geometry_mode: "calibrated_native"`, a `calibration_source` string, ascending `beam_elevations_rad`, native `azimuth_bins`, `azimuth_span_rad: 6.283185307179586`, `azimuth_offset_rad` at the leading bin edge, and `min_range_m` and `max_range_m`. Optional fields are `beam_azimuth_corrections_rad` with one angle per row, a common `origin_xyz_m` in the cloud reference frame, and `max_beam_error_rad`. By default the LiDAR frame origin is used. A common-origin angular grid describes nominal reference-frame rays. Exact deskewed firing rays would also require per-return timing and sensor motion.

Each packed file has `xyz[N,3]` and `provenance[N]` with 0 for measured LiDAR, 1 for LiDAR-head predictions, and 2 for radar-head predictions. An existing complete snapshot with those arrays can be used directly if its split directory has a `manifest.json` containing `split`, `frame_ids`, and `coordinate_frame: "lidar"`. This route preserves the point representation already present in the supplied scene. For exact original measured XYZ, use a pre-centroid snapshot.

## Run on Ubuntu

Use the Stage II Python environment, which already loads the frozen branch data. The refiner uses PyTorch and NumPy. Evaluation uses SciPy, and visualization uses Matplotlib.

```bash
BASE=/mnt/3D10B36523559581/Gianluca
VOD="$BASE/../View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC"
WORK="$HOME/tulip-geometric-refinement"
GEOMETRY=/absolute/path/to/calibrated_vod_native_rays.json
FROZEN="$BASE/Object_Detection/SVEFusion/reconstruction"
CODE="$PWD"
source "$BASE/stage2-clean/env.sh"
cd "$CODE"
export PYTHONPATH="$CODE${PYTHONPATH:+:$PYTHONPATH}"

"$STAGE2_PY" -u -m scripts.tulip_refinement pack \
  --cache "$BASE/Cache" --frozen "$FROZEN" --output "$WORK/scenes" --splits train val

"$STAGE2_PY" -u -m scripts.tulip_refinement train \
  --scenes "$WORK/scenes" --geometry "$GEOMETRY" --clean-root "$VOD/lidar" \
  --output "$WORK/model" --epochs 30 --batch-size 2 --workers 4

"$STAGE2_PY" -u -m scripts.tulip_refinement infer \
  --scenes "$WORK/scenes" --geometry "$GEOMETRY" --checkpoint "$WORK/model/best.pth" \
  --split val --output "$WORK/refined"

"$STAGE2_PY" -u -m scripts.tulip_refinement evaluate \
  --scenes "$WORK/scenes" --geometry "$GEOMETRY" --refined "$WORK/refined" \
  --clean-root "$VOD/lidar" --split val --output "$WORK/evaluation"

"$STAGE2_PY" -u -m scripts.tulip_refinement visualize \
  --scenes "$WORK/scenes" --geometry "$GEOMETRY" --refined "$WORK/refined" \
  --clean-root "$VOD/lidar" --split val --output "$WORK/figures"
```

Run from the thesis source checkout. Add `--resume` to training to continue from `latest.pth`. The best checkpoint is selected by validation masked range L1. The default uses FP32, and `--bf16` is available for training. Inference takes the frozen reconstruction, calibration, and trained weights. Evaluation and visualization open the clean reference separately after inference.

## ROS HDL-64E S3 reference grid

`scripts/convert_tulip_velodyne_calibration.py` converts the [ROS reference YAML](https://github.com/ros-drivers/velodyne/blob/8cdc0f37c8d6df1614bdbc424dd09f40a3c29251/velodyne_pointcloud/params/64e_s3-xiesc.yaml) using Python with PyYAML. It uses the 64 elevation and rotation angles, a common ray origin and 2,048 uniform azimuth columns by default. These are nominal rays from a reference sensor applied to existing VoD XYZ. The converter records the source URL and checksum. Use the resulting JSON for `--geometry` and add `--allow-reference-grid` to training, inference, evaluation and visualization. Use a separate model output directory for this experiment. Previously packed scenes can be reused.

## Geometry and metrics

- Input channels contain the nearest overall range, nearest ranges and presence masks for each provenance, collision count, and a feasible-refinement mask. Every return retains its original index. A pixel with multiple projected returns provides scene context but all reconstructed returns in that pixel remain fixed. Off-grid returns and points whose assigned pixel ray misses their original voxel also remain fixed.
- A slab intersection gives the native ray’s admissible range inside the original voxel. The model predicts a bounded range within that interval. The converted XYZ is checked again after casting to the original dtype. Every frame runs assertions for measured XYZ bytes, point count, and per-point voxel identities, which also guarantee identical occupied voxel sets.
- The target is the nearest clean return on the same pixel if it occupies the same voxel and its range is in the admissible interval. The loss is the mean absolute range error in metres over those pixels. Geometry checks and projection work independently of the clean target.
- Range MAE uses the same feasible target pixels for both clouds. Chamfer is the mean of the two Euclidean nearest-neighbor means in the fixed set of reconstructed occupied voxels. Point-to-plane is the absolute distance to local planes estimated from clean neighborhoods, with valid normals required for both members of each original/refined pair. Occupancy IoU is also scored against clean LiDAR over the whole scene. The report includes original-vs-refined occupancy IoU, point counts, moved reconstructed percentage, counts by origin, and the number of unresolved returns by reason.
