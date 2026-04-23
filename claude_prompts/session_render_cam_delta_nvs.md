# Session Summary: Camera-Delta NVS Script

## Goal
Create a script (`render_cam_delta_nvs.py`) that applies camera deltas from `cam_base_deltas.json` to render composed scene + object NVS images, with optional robot compositing. Refactor shared functions into a new utility module to reduce duplication.

## Files Created

### `processing_utils/compose_utils.py`
Shared compositing utilities extracted from existing scripts:
- `compute_T_WO`, `derive_object_pose` — from `test_composed_novel_view_synthesis.py`
- `render_composed_frame`, `render_composed_frame_with_depth` — from `test_composed_novel_view_synthesis.py` (depth variant is new)
- `build_pose_dict`, `get_robot_frames` — from `reconstruct_scene_object_robot.py`
- `composite_robot`, `composite_with_depth` — from `reconstruct_scene_object_robot.py`

### `render_cam_delta_nvs.py`
Main script. Key design decisions:
- **Camera delta convention** follows `render_scene_images.py` in wild-gaussians (camera-local frame):
  - `[dx, dy, dz]` scaled by `delta_scale`, applied as translation in camera-local frame using original rotation: `t_new = t_wc + R_wc @ (delta[:3] * scale)`
  - `yaw` (radians, not scaled) applied as post-multiply rotation about camera Y: `R_new = R_wc @ R_y(yaw)`
  - Order: translate first (in original frame), then rotate
- Uses `scipy.spatial.transform.Rotation` for yaw (matching reference script)
- YAML config + CLI overrides pattern (same as `reconstruct_scene_object_robot.py`)
- **Delta naming strategy**: loads both `cam_deltas` and `base_deltas` from JSON:
  - Applies `cam_deltas[i]` for rendering (camera perturbations)
  - Uses `base_deltas[i]` values formatted as string labels (e.g., `"0.1_0_0_0.2"`) for output directory naming
  - Makes output structure self-documenting about the actual perturbations applied
- **Depth maps**: Always renders with depth and saves composed depth maps:
  - For each frame + delta combo: saves `XXXXXX.png` (image) and `XXXXXX_depth.npy` (composed depth, float32)
  - Depth compositing strategy: object depth where `obj_alpha > 0`, scene depth elsewhere
  - Depth-aware robot compositing uses `composite_with_depth()` which handles depth ordering
- Outputs: per-frame PNGs + depth maps (`frames/demo/<label>/XXXXXX.png`, `.../XXXXXX_depth.npy`), per-delta MP4s (`videos/demo/demo_<label>.mp4`), saved deltas (`cam_deltas/demo/cam_deltas.npy`)
- Frame sampling via `--sample_rate N` and `--skip_initial_frames`
- Robot compositing optional (gated by `robot_dir` config), supports depth-aware mode
- **Helper function** `format_delta_label(delta)`: converts `[dx, dy, dz, yaw]` to readable string like `"0.1_-0.05_0_0.2"`

## Files Modified

### `test_composed_novel_view_synthesis.py`
- Removed local definitions of `compute_T_WO`, `derive_object_pose`, `render_composed_frame`
- Now imports from `processing_utils.compose_utils`
- Removed unused imports: `render_single_pose_raw`, `composite_frame`, `make_camera`, `render_frame`

### `reconstruct_scene_object_robot.py`
- Removed local definitions of `build_pose_dict`, `get_robot_frames`, `composite_robot`, `composite_with_depth`
- Now imports from `processing_utils.compose_utils`

### `documentation.md`
- Added `render_cam_delta_nvs.py` entry under Synthesis & Evaluation
- Added `compose_utils.py` entry under Utilities
- Added quick reference command for camera-delta NVS

## Files Referenced (read-only, for understanding)

| File | Purpose |
|------|---------|
| `/data/sateesh/3D-moma/wild-gaussians/render_scene_images.py` | Reference for camera delta application convention (lines 158-172) |
| `cam_base_deltas.json` | Delta format: `{"cam_deltas": [[dx,dy,dz,yaw], ...], "base_deltas": [...]}` |
| `processing_utils/object_render_utils.py` | Existing utils reused: `load_runner`, `get_intrinsics`, `render_single_pose_raw`, `composite_frame`, `save_mp4_and_frames` |
| `processing_utils/scene_render_utils.py` | Existing utils reused: `load_colmap_cameras`, `make_camera`, `render_frame` |
| `render_scene_train_set.py` | Orbit pose generation pattern (not refactored — left for separate PR) |
| `render_object_train_set.py` | Object rendering patterns |

## Config Schema for `render_cam_delta_nvs.py`

```yaml
scene_checkpoint: /path/to/scene_ckpt
scene_colmap_dir: /path/to/colmap
scene_images_dir: /path/to/images       # optional
scene_poses: /path/to/scene_poses.npz

object_ckpt: /path/to/ckpt.pt
object_data_dir: /path/to/filtered_obj_data
object_poses: /path/to/obj_poses.npz

cam_deltas_json: /path/to/cam_base_deltas.json
delta_scale: 19.6

robot_dir: null                          # optional
start_stop_json: /path/to/global_start_end_frames.json
demo_names: []                           # empty = all

sample_rate: 1
skip_initial_frames: 0
obj_alpha: 1.0
robot_alpha: 0.8
depth_scale: 14.0
use_depth: true
out_dir: /path/to/output
fps: 5
save_frames: true
save_videos: true
```

## Iteration 2: Depth Maps & Better Delta Naming

### Changes Made

**Output Structure**
- Changed from: `frames/demo/XXXXXX_delta_I.png`
- Changed to: `frames/demo/<label>/XXXXXX.png` where `<label>` is derived from `base_deltas`
- Depth maps now saved alongside: `frames/demo/<label>/XXXXXX_depth.npy`

**Depth Rendering**
- Now always call `render_composed_frame_with_depth()` instead of sometimes using `render_composed_frame()`
- All code paths (with/without robot, depth-aware/naive) now produce composed depth maps
- Depth compositing: use object depth where object alpha > 0, else scene depth (simple, fast approach)
- Depth values pre-scaled by `depth_scale` before saving (consistent with image-based depth conventions)

**Delta Naming**
- Load both `cam_deltas` and `base_deltas` from JSON
- Render using `cam_deltas[i]` (camera perturbations)
- Label directories using `base_deltas[i]` values formatted as strings (e.g., `"0.1_0_-0.05_0"`)
- Output structure now self-documents what the perturbations are

**Code Additions**
- `format_delta_label(delta)` helper: converts `[dx, dy, dz, yaw]` → `"dx_dy_dz_yaw"` string
- Updated `process_demo()` signature: added `base_deltas` parameter
- Both `cam_deltas` and `base_deltas` loaded in `main()`

**Removed**
- `render_composed_frame` import (always use `_with_depth` variant now)
