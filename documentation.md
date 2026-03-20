# 3D-MoMa Pipeline Documentation

Pipeline for reconstructing static scenes and dynamic objects using Gaussian Splatting, then compositing them for novel-view synthesis.

## Pipeline Overview

```
Raw Video + HDF5 → Segmentation → Scene/Object Reconstruction → Synthesis
```

1. **Segmentation** (`run_segmentation.py`): GSAM + SAM2 → masks
2. **Scene** (`run_scene_gsplat_with_gsam.py`): COLMAP + Gaussian Splatting
3. **Object** (`run_object_gsplat.py`): COLMAP + Sim3 align + Gaussian Splatting  
4. **Synthesis** (`test_composed_novel_view_synthesis.py`): Render + composite

---

## Key Scripts

### Segmentation
**`run_segmentation.py`** - Generate object/scene masks using GSAM + SAM2
- **Input**: `il_frames_padded/`, `merged.mp4`, `global_start_end_frames.json`
- **Output**: Masks in `il_frames_padded/demo_*/masks_{obj_id}/`, scene masks in `{colmap_dir}/scene_masks/`
- **Usage**: `python run_segmentation.py --config config_scene.yaml`

### Scene Reconstruction
**`run_scene_gsplat_with_gsam.py`** - Full scene reconstruction
- **Input**: `merged.mp4`, `global_start_end_frames.json`, scene masks
- **Output**: COLMAP model, gsplat checkpoint, interpolated poses
- **Usage**: `python run_scene_gsplat_with_gsam.py --config config_scene.yaml`

**`render_scene_train_set.py`** - Verify scene reconstruction
- **Args**: `--colmap_dir`, `--checkpoint`, `--out_dir`, `--images_dir`, `--orbit_frames`, `--offset_frames`
- **Output**: Training renders, orbit/offset videos

### Pose Interpolation (standalone)
**`interpolate_poses_smooth.py`** - Dense pose interpolation with smoothness, cyclic outlier removal, and ease-in
- **Input**: COLMAP data dir, JSON `{key: [start_frame_id, end_frame_id]}`
- **Output**: `.npz` with `camtoworld (N,4,4)`, `frame_indices`, `image_names`, `segment_meta`
- **Key args**:
  - `--ease_power` (default 2.0): ease-in exponent; >1 = slow start, bigger changes at end
  - `--cyclic_ratio` (default 0.45): drops keyframe K if `d(prev,next) < ratio*d(prev,K)` (backtracking)
  - `--smooth_trans_thr` (default 0.03) + `--smooth_rot_thr` (default 2.0°): drop near-stationary keyframes
  - `--se3_rot_weight` (default 1.0): rotation weight in SE(3) distance
  - `--k`, `--perc`: global kNN outlier detection (same as original)
  - `--interpolate_to_end`: hold last pose to desired end frame
- **Usage**:
  ```bash
  conda run -n wg python interpolate_poses_smooth.py \
    --data_dir <colmap_dir> \
    --il_start_end_frames_path <frames.json> \
    --out_npz poses.npz
  ```

### Object Reconstruction
**`run_object_gsplat.py`** - Per-object reconstruction pipeline
- **Input**: `merged_demos_{obj_idx}/`, scene COLMAP, `global_start_end_frames.json`
- **Output**: Filtered images, aligned COLMAP, gsplat checkpoint, interpolated poses
- **Usage**: `python run_object_gsplat.py --config config_sim3.yaml`
- **Key params**: `object_index`, `iou_threshold`, `skip` (filter|crop|vggt|sim3|gsplat|interpolation)

**`render_object_train_set.py`** - Verify object reconstruction
- **Modes**: Orbit (camera moves) / Turntable (`--turntable`, object rotates)
- **Args**: `--ckpt`, `--data_dir`, `--out_dir`, `--orbit_frames`, `--offset_frames`, `--orbit_360`, `--white_bg`

### Synthesis & Evaluation
**`test_object_gsplat.py`** - Unified object evaluation (turntable + paste + wandb)
- **Args**: `--render_train`, `--render_paste`, `--turntable_frames`, `--offset_frames`, `--background_dir`, `--poses`, `--wandb_project`

**`test_composed_novel_view_synthesis.py`** - Composed scene+object NVS
- **Args**: `--scene_checkpoint`, `--scene_colmap_dir`, `--scene_images_dir`, `--object_ckpt`, `--object_data_dir`, `--object_poses`, `--start_stop_json`, `--orbit_radius` (1.0), `--orbit_angle` (15.0), `--orbit_axis`, `--offset_horiz` (0.2), `--offset_vert` (0.2), `--reconstruction`, `--recon_sample_rate`
- **Output**: Orbit/offset videos per demo, reconstruction videos, logged to wandb
- **Orbit**: Scene-centric (focal point along camera forward axis), identical to `render_scene_train_set.py`

**`render_and_paste_object.py`** - Render object and composite onto background
- **Args**: `--ckpt`, `--data_dir`, `--background_dir`, `--out_dir`, `--poses` (optional)
- **Output**: Composited videos per segment

**`render_cam_delta_nvs.py`** - Camera-delta NVS: scene + object (+ optional robot) at perturbed camera poses
- **Input**: `scene_poses_interpolated.npz`, `obj_poses_interpolated.npz`, `cam_base_deltas.json`, `global_start_end_frames.json`; optionally `robot_dir/demo_*/` for robot compositing
- **Config**: YAML config (all fields overridable via CLI)
- **Args**: `--config` (required), `--delta_scale` (19.6), `--sample_rate` (1), `--obj_alpha` (1.0), `--robot_alpha` (0.8), `--depth_scale` (14.0), `--fps` (5), `--save_frames`, `--save_videos`, `--no_depth`, `--save_h5`, `--source_h5_dir`, `--h5_out_dir`, `--overwrite_h5`, `--render_robot`, `--use_rpc`, `--ik_root_out_dir`
- **Camera delta convention**: 6-element `[tx, ty, tz, rx, ry, rz]` — translation in camera optical frame scaled by `delta_scale`, rotation as Euler xyz in degrees (not scaled). `t_new = t + R_old @ (delta_t * s)`, `R_new = R_old @ R_delta`
- **Compositing**: same as `reconstruct_scene_object_robot.py` — depth-based by default; robot optional
- **HDF5 output** (`--save_h5`): produces per-(demo, delta) HDF5 files matching the IK pipeline format. Requires `--source_h5_dir` (directory with source `demo_*.h5` files) and `robot_dir` to be set. When enabled, all frames are rendered (ignoring `sample_rate`/`skip_initial_frames` for h5; PNG/video sampling still applies). EE poses are rebased via `processing_utils/rebase_utils.py` (pure numpy/scipy, no OmniGibson dependency). Output: `h5_out_dir/demo_{name}_pose_{dx}_{dy}_{dz}_{yaw}.h5` with `obs/{left,right,left_original,tiago_head_image,robot_depth,robot_mask}`, `actions`, `actions_original`
- **IK pipeline integration** (`render_robot: true`): calls `ik_pipeline_rpc.py` (or `ik_pipeline.py` when `use_rpc: false`) before synthesis. Renders robot images to `ik_root_out_dir/rendered_robot/<demo>/<delta_label>/`, writes `cam_deltas.json` there, then sets `robot_dir = ik_root_out_dir/rendered_robot` automatically. Skips IK if `ik_overwrite: false` and output already exists (checks `cam_deltas.json` + all per-demo/delta dirs). Key IK config fields: `ik_conda_env` (required), `ik_data_dir` (required), `cam_extrinsics_json`, `cam_offset_json`, `ik_root_out_dir` (default: `out_dir/robot_renderings`), `ik_single_frame` (render 1 frame per delta)
- **Output**: `out_dir/frames/demo_name/XXXXXX_delta_I.png`, `out_dir/videos/demo_name/demo_name_delta_I.mp4`, `out_dir/cam_deltas/demo_name/cam_deltas.npy`, `out_dir/h5_saved/demo_*_pose_*.h5` (when `--save_h5`)
- **Usage**:
  ```bash
  CUDA_HOME=/lusr/cuda-12.1.1 PATH=/lusr/cuda-12.1.1/bin:$PATH conda run -n gsplat3 \
  python render_cam_delta_nvs.py --config config_cam_delta_nvs.yaml \
    [--sample_rate 10] [--delta_scale 19.6] [--save_videos]

  # With HDF5 output:
  CUDA_HOME=/lusr/cuda-12.1.1 PATH=/lusr/cuda-12.1.1/bin:$PATH conda run -n gsplat3 \
  python render_cam_delta_nvs.py --config config_cam_delta_nvs.yaml \
    --save_h5 --source_h5_dir /path/to/original_il_data [--overwrite_h5]
  ```

**`circular_trajectory_sampler.py`** - Offline circular trajectory sampler (no OmniGibson)
- **Input**: `scene_poses_interpolated.npz`, `obj_poses_interpolated.npz`, `global_start_end_frames.json`, object gsplat checkpoint, segmentation masks in `il_frames_padded/demo_*/masks_0/`
- **Config**: YAML config (all fields overridable via CLI)
- **Args**: `--config` (required), `--num_deltas` (100), `--max_angle_deg` (45), `--out_dir`, `--demo_names`
- **How it works**: For each demo's first frame, renders object depth via gsplat, loads segmentation mask, back-projects masked pixels to 3D to find the object centroid, then generates a CW+ACW circular sweep trajectory (with 3 torso offset rounds) around the centroid
- **Base delta format**: `[dx, dy, dtorso, dyaw]` — XY displacement in world frame, torso lift offset, yaw to face object
- **Output**: `out_dir/circular_traj_deltas.json` (per-demo centroid + base_deltas), `out_dir/visualizations/{demo}_centroid_vis.png`
- **Usage**:
  ```bash
  CUDA_HOME=/lusr/cuda-12.1.1 PATH=/lusr/cuda-12.1.1/bin:$PATH conda run -n gsplat3 \
  python circular_trajectory_sampler.py --config configs/circular_traj_config.yaml \
    [--demo_names demo_21] [--num_deltas 100]
  ```

**`reconstruct_scene_object_robot.py`** - Per-demo reconstruction compositing scene + object + robot
- **Input**: `scene_poses_interpolated.npz`, `obj_poses_interpolated.npz`, robot images dir (`robot_dir/demo_*/XXXXXX.png`), `global_start_end_frames.json`
- **Config**: `config_reconstruct_27th_feb_exp3.yaml` (example); all fields overridable via CLI
- **Args**: `--config` (required), `--robot_alpha` (0.8), `--obj_alpha` (1.0), `--depth_scale` (14.0), `--fps` (5), `--save_frames`, `--no_depth`
- **Compositing**: depth-based by default — object always on top of scene (no depth test); robot depth-tested against scene+object (only shown where robot is closer). `--no_depth` reverts to naive alpha-blend
- **Depth scale**: gsplat scene/object depths are divided by `depth_scale` to match robot depth units (robot `_depth.npy` files)
- **Output**: `out_dir/videos/demo_name.mp4`; optionally `out_dir/frames/demo_name/XXXXXX.png` and `out_dir/depth_maps/demo_name/XXXXXX_depth.npy` (when `--save_frames` with depth enabled)
- **Skips**: demos with no robot images in `robot_dir/demo_name/`; frames missing any of scene/object/robot
- **Usage**:
  ```bash
  CUDA_HOME=/lusr/cuda-12.1.1 PATH=/lusr/cuda-12.1.1/bin:$PATH conda run -n gsplat_wg \
  python reconstruct_scene_object_robot.py --config config_reconstruct_27th_feb_exp3.yaml
  ```

---

## Utilities

### `pipeline_utils.py`
- `load_config(path)` - Load YAML with inheritance
- `run_command(cmd, env_name, work_dir, ...)` - Run in conda env with CUDA control

### `processing_utils/scene_render_utils.py`
- `load_colmap_cameras()`, `make_camera()`, `render_frame()`

### `processing_utils/object_render_utils.py`
- `load_runner()`, `render_single_pose()`, `composite_frame()`, `log_video_to_wandb()`

### `processing_utils/config_utils.py`
- `load_config_and_args()` — YAML config + CLI override loader for `render_cam_delta_nvs.py`

### `processing_utils/compose_utils.py`
- `compute_T_WO()`, `derive_object_pose()` — object pose derivation from scene/object c2w
- `render_composed_frame()`, `render_composed_frame_with_depth()` — scene+object compositing
- `build_pose_dict()` — load interpolated poses NPZ → dict
- `get_robot_frames()`, `composite_robot()`, `composite_with_depth()` — robot compositing

---

## Config Structure

```yaml
base_config: /path/to/base.yaml  # scene scripts
# base: /path/to/base.yaml       # object scripts only

paths:
  input_dir: /data/scene_name
  epic_fields_code_dir: /data/epic-fields-code

data:
  nav_demo: demo_0
  colmap_dir_name: scene_colmap

env:
  colmap_env: epic_fields
  nerf_env: wg
  gsplat_env: wg
  cuda_devices: "0"

params:
  method: wild-gaussians
  skip: ""  # comma/space separated
  object_indices: [0, 1]
```

---

## Data Conventions

### `global_start_end_frames.json`
Maps demo names to `[man_start, man_end, nav_end, end_exclusive]`
- **man_start/end**: Manipulation phase frames
- **nav_end**: Last navigation frame  
- **end_exclusive**: First frame of next demo

### File formats
- **Images**: 6-digit zero-padded (`000123.png`), BGR channel order
- **Poses**: Camera-to-world `[3, 4]`, saved as `.npz` with keys `image_names`, `camtoworld`
- **Intrinsics**: `[fx, fy, cx, cy]`

---

## Quick Reference

### Segmentation
```bash
python run_segmentation.py --config config_scene.yaml
```

### Scene Reconstruction
```bash
python run_scene_gsplat_with_gsam.py --config config_scene.yaml

# Verify with orbit videos
python render_scene_train_set.py \
  --colmap_dir <colmap_dir> --checkpoint <ckpt> \
  --images_dir <images> --out_dir <out> \
  --orbit_frames 30 --last_n 50 --skip_train
```

### Pose Interpolation (standalone)
```bash
# With all three improvements (calibrated for 27th_feb_exp3 scale)
conda run -n wg python interpolate_poses_smooth.py \
  --data_dir <colmap_dir> \
  --il_start_end_frames_path <frames.json> \
  --out_npz poses.npz \
  --ease_power 2.0 --cyclic_ratio 0.45 \
  --smooth_trans_thr 0.03 --smooth_rot_thr 2.0

# Linear interpolation only (disable new features)
conda run -n wg python interpolate_poses_smooth.py \
  --data_dir <colmap_dir> \
  --il_start_end_frames_path <frames.json> \
  --ease_power 1.0 --cyclic_ratio 0.0 \
  --smooth_trans_thr 0.0 --smooth_rot_thr 0.0
```

### Object Reconstruction
```bash
python run_object_gsplat.py --config config_sim3.yaml

# Verify (turntable mode)
CUDA_HOME=/lusr/cuda-12.1.1 conda run -n gsplat3 \
python render_object_train_set.py \
  --ckpt <ckpt.pt> --data_dir <data> --out_dir <out> \
  --orbit_frames 60 --orbit_360 --turntable \
  --offset_frames 30 --white_bg --fps 10
```

### Unified Evaluation
```bash
# Object only
CUDA_HOME=/lusr/cuda-12.1.1 conda run -n gsplat3 \
python test_object_gsplat.py \
  --ckpt <ckpt.pt> --data_dir <data> --out_dir <out> \
  --render_train --turntable_frames 60 --turntable_360 \
  --offset_frames 30 --wandb_project 3dmoma_pipeline

# Paste onto background
CUDA_HOME=/lusr/cuda-12.1.1 conda run -n gsplat3 \
python test_object_gsplat.py \
  --ckpt <ckpt.pt> --data_dir <data> --out_dir <out> \
  --render_paste --background_dir <bg> --poses <poses.npz> \
  --save_frames --wandb_project 3dmoma_pipeline

# Composed NVS
CUDA_HOME=/lusr/cuda-12.1.1 conda run -n gsplat3 \
python test_composed_novel_view_synthesis.py \
  --scene_checkpoint <scene_ckpt> --scene_colmap_dir <scene_colmap> \
  --scene_images_dir <scene_images> --object_ckpt <obj.pt> \
  --object_data_dir <obj_data> --object_poses <obj.npz> \
  --start_stop_json <frames.json> --out_dir <out> \
  --orbit_frames 30 --orbit_radius 1.0 --offset_frames 30 --fps 10

# Circular trajectory sampler (offline, no OmniGibson)
CUDA_HOME=/lusr/cuda-12.1.1 PATH=/lusr/cuda-12.1.1/bin:$PATH conda run -n gsplat3 \
python circular_trajectory_sampler.py --config configs/circular_traj_config.yaml \
  [--demo_names demo_21] [--num_deltas 100] [--max_angle_deg 45]

# Camera-delta NVS (scene + object + optional robot at perturbed poses)
CUDA_HOME=/lusr/cuda-12.1.1 PATH=/lusr/cuda-12.1.1/bin:$PATH conda run -n gsplat3 \
python render_cam_delta_nvs.py --config config_cam_delta_nvs.yaml \
  [--sample_rate 10] [--delta_scale 19.6] [--save_videos] [--no_depth]

# Camera-delta NVS with HDF5 output (rebased EE poses + actions)
CUDA_HOME=/lusr/cuda-12.1.1 PATH=/lusr/cuda-12.1.1/bin:$PATH conda run -n gsplat3 \
python render_cam_delta_nvs.py --config config_cam_delta_nvs.yaml \
  --save_h5 --source_h5_dir /path/to/original_il_data [--overwrite_h5]

# Per-demo scene+object+robot reconstruction (depth compositing on by default)
CUDA_HOME=/lusr/cuda-12.1.1 PATH=/lusr/cuda-12.1.1/bin:$PATH conda run -n gsplat_wg \
python reconstruct_scene_object_robot.py \
  --config config_reconstruct_27th_feb_exp3.yaml \
  [--robot_alpha 0.8] [--fps 5] [--save_frames] [--depth_scale 14.0] [--no_depth]
```

---

## Conda Environments

| Env | Purpose |
|---|---|
| `epic_fields` | COLMAP extraction |
| `wg` | nerfbaselines, interpolation |
| `sam2` / `gsam` | Segmentation |
| `gsplat3` | Object rendering (requires `CUDA_HOME=/lusr/cuda-12.1.1`) |
| `gsplat_wg` | Scene+object+robot reconstruction |
| `fastvggt` | VGGT structure estimation |
