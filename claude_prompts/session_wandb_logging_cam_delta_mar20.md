# Session: Add wandb video logging to render_cam_delta_nvs.py (Mar 20, 2026)

## Context
Added wandb integration to `render_cam_delta_nvs.py` to log per-delta videos organized by demo. Ran a test experiment on demo_21 with pre-rendered robot data.

## Changes

### 1. `processing_utils/config_utils.py` — wandb CLI args
- Added `--wandb_project` (default `None`) and `--wandb_run_name` (default `None`) CLI args
- Added corresponding defaults in the config loader

### 2. `render_cam_delta_nvs.py` — wandb init, logging, finish
- Import `log_video_to_wandb` from `object_render_utils`
- `main()`: lazy `import wandb` + `wandb.init()` when `wandb_project` is set
- `process_demo()`: collects all per-delta videos in a dict, logs them in a **single `wandb_run.log()` call per demo** (avoids step slider in wandb UI)
- `main()`: `wandb.finish()` after demo loop

### 3. `processing_utils/object_render_utils.py` — channels-first fix
- `log_video_to_wandb()`: added `.transpose(0, 3, 1, 2)` before `wandb.Video()` — wandb expects `[T, C, H, W]` (channels-first), not `[T, H, W, C]`

### 4. Robot frame sampling fix
- In `process_demo()`, when `has_robot=True`, set `sampled_set = set(delta_frames)` so all robot-available frames are included in videos/PNGs
- Previously, `sampled_set` was built from scene/object sampled frames (skip + sample_rate), which didn't overlap with robot frame indices, resulting in empty videos

### 5. New config: `configs/config_cam_delta_all_demos_wandb_mar20.yaml`
- All 28 demos (no `demo_names` filter)
- `skip_initial_frames: 99` (100th frame as start), `sample_rate: 25`, `fps: 2`
- Pre-rendered robot from `robot_renderings_mar_15/rendered_robot` (no IK pipeline)
- `save_frames: true`, `save_videos: true`
- `wandb_project: 3dmoma_pipeline`, `wandb_run_name: cam_delta_all_demos_mar20`

### 6. `documentation.md`
- Updated `render_cam_delta_nvs.py` args list to include `--wandb_project`, `--wandb_run_name`

## Bug Fixes

### Black wandb videos
- **Problem**: `wandb.Video()` expects numpy arrays in `[T, C, H, W]` format but `log_video_to_wandb()` passed `[T, H, W, C]`
- **Fix**: Added `.transpose(0, 3, 1, 2)` in `object_render_utils.py`

### Empty videos in robot mode
- **Problem**: `sampled_set` was built from `common_frames` (scene+object sampled frames at global indices like 10832, 10857, 10882) but robot `delta_frames` were at different global indices (10764, 10769, ..., step 5). No overlap → `frames_pil` stayed empty → no videos saved
- **Fix**: In robot mode, set `sampled_set = set(delta_frames)` to include all robot-available frames

### Step slider in wandb UI
- **Problem**: Logging one video per `wandb_run.log()` call created separate steps, showing a confusing step slider
- **Fix**: Collect all per-delta videos into a dict, log once per demo with a single `wandb_run.log(log_dict)` call

## Test Run

### Command
```bash
CUDA_VISIBLE_DEVICES=2 CUDA_HOME=/lusr/cuda-12.1.1 PATH=/lusr/cuda-12.1.1/bin:$PATH \
  /data/sateesh/miniconda3/bin/conda run -n gsplat_wg \
  python render_cam_delta_nvs.py \
  --config configs/config_cam_delta_all_demos_wandb_mar20.yaml \
  --demo_names demo_21
```

### Environment
- Conda env: `gsplat_wg` (has nerfbaselines + gsplat + wandb)
- GPU: 2 (NVIDIA RTX A6000)

### Results
- 20 videos saved locally (9 unique delta labels, some deltas repeated in the 20 cam_deltas)
- 20 media files uploaded to wandb
- Wandb run: https://wandb.ai/sakumar/3dmoma_pipeline/runs/plspze63
- Output dir: `/data/sateesh/3D-moma/27th_feb_exp3_processed/cam_delta_all_demos_wandb_mar20/`
- Frames saved for debugging in `frames/demo_21/<delta_label>/`

### Notes
- Uses `gsplat_wg` env (not `gsplat3`) because `nerfbaselines` is not installed in `gsplat3`
- No IK pipeline needed — uses pre-rendered robot from `robot_renderings_mar_15/rendered_robot`
- `skip_initial_frames: 99` + `sample_rate: 25` only affects non-robot mode; in robot mode all available robot frames are used for videos
