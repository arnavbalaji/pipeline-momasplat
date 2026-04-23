# Session Summary: Circular Trajectory Sampler

## Goal
Create an offline `CircularTrajectorySampler` class that computes circular base trajectory deltas for each demo without running OmniGibson. It uses the object gsplat model for depth rendering and segmentation masks to find the 3D object centroid, then generates a CW+ACW sweep trajectory around it. Output both `base_deltas` and `cam_deltas` that closely match the reference `tiago_topdown_rpc_client.py`.

## Files Created

### `circular_trajectory_sampler.py`
Main script with `CircularTrajectorySampler` class. Key design decisions:
- **Back-projection convention**: Uses OpenCV camera frame (X-right, Y-down, Z-forward) matching gsplat/COLMAP, NOT the USD convention used in `tiago_topdown_rpc_client.py`
- **Depth source**: Object gsplat model rendered at the derived object pose (`T_OC = derive_object_pose(T_WO, T_WC)`)
- **Mask source**: `il_frames_padded/{demo}/masks_0/000000.png` — resized to gsplat render resolution via `cv2.INTER_NEAREST` if resolutions differ
- **Valid pixel filtering**: `mask & (alpha > 0.5) & (depth > 0)` to avoid noisy splat fringes
- **Centroid**: Mean of back-projected valid pixels in scene COLMAP world coordinates, using calibrated principal point (cx=877.16, cy=577.06) not gsplat default image center
- **Orbit in sim coordinates**: Centroid is converted from COLMAP to sim world via `R_SIM_TO_COLMAP` / `T_SIM_TO_COLMAP`, then orbit happens in sim XY ground plane with base at origin (matching tiago client exactly)
- **Trajectory pattern**: CW+ACW sweep (same as `tiago_topdown_rpc_client.py`), with 3 torso offset rounds `[0.0, +0.1, -0.1]`, totaling ~100 deltas
- **Base delta format**: `[dx, dy, dtorso, dyaw]` where `dx,dy` are sim-world XY displacements relative to base at origin
- **Cam delta format**: `[tx, ty, tz, rx, ry, rz]` in camera optical frame, consumable by `render_cam_delta_nvs.py`
- **Output**: `circular_traj_deltas.json` per-demo (with both `base_deltas` and `cam_deltas`) + centroid visualization images

### Key methods:
- `_render_object_depth()` — renders object depth via gsplat at scene camera pose
- `_backproject_centroid()` — back-projects masked pixels to 3D world coordinates
- `_circular_trajectory_deltas()` — generates CW+ACW sweep with torso rounds, returns `(base_deltas, cam_deltas)`
- `_save_visualization()` — draws red circle at projected centroid on segmentation mask
- `process_demo()` / `run()` — per-demo and batch entry points

### Hardcoded constants:
- `TORSO_CAM_T_OPT_PER_UNIT = [-0.0213, -1.5406, -1.2751]` — torso-to-camera delta per unit torso offset, measured from OmniGibson logs
- `R_SIM_TO_COLMAP` — 3x3 rotation: `R_colmap @ USD_TO_OPT @ R_usd.T` (computed from demo_21 first frame)
- `T_SIM_TO_COLMAP = [-2.750, 4.918, 7.848]` — translation: `cam_colmap - scale * R_SIM_TO_COLMAP @ cam_sim` (= base position in COLMAP world)
- `CAM_SIM_INITIAL = [0.2326, 0.1421, 1.2025]` — initial camera position in sim (fixed for all demos)

## Coordinate Transform: Sim ↔ COLMAP

The core challenge was mapping between OmniGibson sim world and COLMAP world:
```
p_colmap = scale * R_SIM_TO_COLMAP @ p_sim + T_SIM_TO_COLMAP
p_sim = R_SIM_TO_COLMAP.T @ (p_colmap - T_SIM_TO_COLMAP) / scale
```
- `scale = 5.6` (delta_scale from config)
- COLMAP XY ≠ sim ground plane — the axes are rotated, so orbiting in COLMAP XY gives wrong results
- The orbit must happen in sim XY, then base positions are converted back to COLMAP for cam_delta computation

### Camera displacement includes yaw-induced motion
When the base yaws, the camera (offset from base) also translates. The full camera displacement:
```python
cam_in_base = Rz(-origin_yaw) @ CAM_SIM_INITIAL
cam_new_sim = [bx, by, 0] + Rz(yaw) @ cam_in_base
disp_cam_sim = cam_new_sim - CAM_SIM_INITIAL
cam_t = R_wc.T @ R_SIM_TO_COLMAP @ disp_cam_sim  # (scale/delta_scale cancel)
```

### Rotation mapping
Sim yaw (around sim Z) maps to COLMAP world via:
```python
R_yaw_colmap = R_SIM_TO_COLMAP @ Rz(dyaw) @ R_SIM_TO_COLMAP.T
R_delta_local = R_wc.T @ R_yaw_colmap @ R_wc  # in camera optical frame
```

## Files Modified

### `configs/circular_traj_config.yaml`
Added sampler-specific keys: `il_frames_dir`, `num_deltas`, `max_angle_deg`, `torso_offsets`, `calib_cx`, `calib_cy`

### `documentation.md`
Added script reference and quick-run command in both the Key Scripts and Quick Reference sections

## Reused Utilities
- `processing_utils/object_render_utils.py`: `load_runner`, `get_intrinsics`, `render_single_pose_raw`
- `processing_utils/compose_utils.py`: `compute_T_WO`, `derive_object_pose`, `build_pose_dict`

## Reference Code
- `tiago_topdown_rpc_client.py` (`circular_base_trajectory`, `backproject_centroid`) — adapted trajectory generation and back-projection logic, but switched from USD to OpenCV camera convention
- Reference cam_deltas: `/data/sateesh/3D-moma/27th_feb_exp3_processed/cam_delta_circular_traj.json` (37 entries, demo_21, torso=0 only)
- OmniGibson torso logs: `/data/sateesh/3D-moma/3dmoma-action-generation/rendering_visualizations/torso_test/logs/demo_21.log`

## Validation Results (demo_21 vs reference)

| Metric | Value |
|---|---|
| Translation max L2 error | 0.015 |
| Translation mean L2 error | 0.006 |
| Rotation max error | 2.35 deg |
| Rotation mean error | 1.12 deg |
| Radius | 0.656 (ref: 0.674) |
| Torso cam_deltas | Perfect match |

The ~2-3% residual error comes from centroid back-projection (gsplat depth estimation vs exact sim ground-truth centroid).

## Testing Status
- [x] Run on demo_21, verified against reference cam_deltas — close match
- [x] Centroid visualization — red dot centered on object in mask
- [x] JSON output — ~100 base_deltas + cam_deltas per demo, first delta is [0, 0, 0, 0]
- [x] Torso offset rounds produce correct cam_delta groups (torso entry 0 matches expected values)
- [x] Run on all demos — 10 demos processed, 18 skipped (missing object poses)
- [ ] Feed cam_deltas to `render_cam_delta_nvs.py` to verify visual rendering quality
- [ ] Verify the sim↔COLMAP transform holds for demos other than demo_21 (it was calibrated from a single frame)

## Known Limitation
`R_SIM_TO_COLMAP` and `T_SIM_TO_COLMAP` were calibrated from a single frame (demo_21, frame 0). If there's noise in that COLMAP pose, the error propagates to all demos. A more robust approach would fit the transform from multiple frames via least-squares. The transform should be correct in principle (it maps between two fixed coordinate systems), but single-frame calibration is sensitive to per-frame pose noise.

## Output Locations
- All demos: `/data/sateesh/3D-moma/27th_feb_exp3_processed/circular_traj_deltas_all_demos_v2/`
- Demo_21 comparison: `/data/sateesh/3D-moma/27th_feb_exp3_processed/circular_traj_deltas_demo21_sim_orbit/`

## Run Command
```bash
CUDA_HOME=/lusr/cuda-12.1.1 PATH=/lusr/cuda-12.1.1/bin:$PATH \
  /data/sateesh/miniconda3/bin/conda run -n gsplat_wg \
  python circular_trajectory_sampler.py \
  --config configs/circular_traj_config.yaml \
  --demo_names demo_21
```

For all demos (in tmux):
```bash
tmux new-session -d -s circular_traj \
  "cd /data/sateesh/3D-moma/pipeline_scripts && \
   CUDA_HOME=/lusr/cuda-12.1.1 PATH=/lusr/cuda-12.1.1/bin:\$PATH \
   /data/sateesh/miniconda3/bin/conda run -n gsplat_wg \
   python circular_trajectory_sampler.py \
   --config configs/circular_traj_config.yaml \
   --out_dir /data/sateesh/3D-moma/27th_feb_exp3_processed/circular_traj_deltas_all_demos_v2"
```
