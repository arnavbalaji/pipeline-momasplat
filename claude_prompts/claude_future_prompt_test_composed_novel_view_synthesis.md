# test_composed_novel_view_synthesis.py — Status & Known Issues

## Summary
Renders composed scene+object videos for manipulation demos. Two independent modes:
- **NVS** (default): renders orbit + offset novel views around the man_start frame camera. Scene camera looked up from COLMAP directly (same as `render_scene_train_set.py`). Orbit uses `R_rot @ R_orig` (no look-at) so it passes through the reference pose exactly. Object pose derived as `T_OC_new = inv(T_WO) @ T_WC_new` where `T_WO = T_WC @ inv(T_OC)`.
- **Reconstruction** (`--reconstruction`): renders at actual recorded camera poses for all frames in `[man_start, end_exclusive)`, sampled every `--recon_sample_rate` (default 10). Works even if man_start is missing. Produces one video per demo in `reconstruction_videos/`.

Key invariants:
- Scene poses always from COLMAP (not NPZ); `--scene_poses` is unused legacy arg
- Object poses always from `--object_poses` NPZ
- NVS and reconstruction are independent — NVS skipping a demo does not prevent reconstruction from running

## What the script does

### NVS mode (default)
For the first frame of each manipulation demo where both scene + object poses exist:
1. Looks up scene camera directly from COLMAP (`scene_cam_by_name` dict, identical to `render_scene_train_set.py`)
2. Derives `T_WO = T_WC @ inv(T_OC)` for object placement
3. Generates orbit (camera sweeps around scene focal point, identical to `render_scene_train_set.py`) and offset (lateral translate) novel poses
4. Renders scene at each novel pose via nerfbaselines; derives object pose as `T_OC_new = inv(T_WO) @ T_WC_new`; renders object via gsplat; alpha-composites
5. Saves orbit + offset videos locally; optionally logs to wandb (`--log_wandb`)

### Reconstruction mode (`--reconstruction`)
For all frames in each demo's range `[man_start, end_exclusive)` sampled every `--recon_sample_rate` frames:
1. Looks up scene camera and object pose by frame name; skips frames missing either
2. Renders scene at actual recorded camera pose; composites object at derived pose
3. Saves one video per demo to `reconstruction_videos/`

## Key design decisions
- **Scene poses from COLMAP directly** — not from a poses NPZ. `scene_cam_by_name` maps frame basename → COLMAP camera object (pose + intrinsics). This is identical to how `render_scene_train_set.py` operates.
- **`--scene_poses` is now unused** (legacy arg kept for CLI compatibility)
- **`_look_at_c2w` uses `cross(up, fwd)`** — correct for `world_y` orbit axis (both scripts match)
- **Default orbit axis is `world_y`** — produces horizontal orbit movement; both scripts use `world_y` by default
- **Orbit is scene-centric** — focal point = `t_orig + radius * forward` (point along camera forward axis), NOT the object splat mean. This is identical to `render_scene_train_set.py`. Controlled via `--orbit_radius` (default 1.0).
- **`do_nvs` and `--reconstruction` are independent** — a demo missing man_start in COLMAP skips NVS but still runs reconstruction (which tolerates any missing frames gracefully)

## Default values (smaller for composed scenes)
- `--orbit_radius 1.0` (scene script uses 3.0)
- `--orbit_angle 15.0` (scene script uses 30.0)
- `--offset_horiz 0.2` / `--offset_vert 0.2` (scene script uses 2.0)

## Known issues / TODO
- Object placement accuracy depends on sim3 alignment quality between scene and object COLMAP

## Run commands

### NVS only
```bash
CUDA_HOME=/lusr/cuda-12.1.1 PATH=/lusr/cuda-12.1.1/bin:$PATH \
  /data/sateesh/miniconda3/bin/conda run -n gsplat3 \
  python test_composed_novel_view_synthesis.py \
    --scene_checkpoint <ckpt> --scene_colmap_dir <colmap> \
    --scene_images_dir <images> \
    --object_ckpt <obj.pt> --object_data_dir <obj_dir> --object_poses <obj.npz> \
    --start_stop_json <json> --out_dir <out> \
    --orbit_frames 30 --orbit_radius 1.0 --offset_frames 30 --fps 10
```

### Reconstruction only
```bash
CUDA_HOME=/lusr/cuda-12.1.1 PATH=/lusr/cuda-12.1.1/bin:$PATH \
  /data/sateesh/miniconda3/bin/conda run -n gsplat3 \
  python test_composed_novel_view_synthesis.py \
    --scene_checkpoint <ckpt> --scene_colmap_dir <colmap> \
    --scene_images_dir <images> \
    --object_ckpt <obj.pt> --object_data_dir <obj_dir> --object_poses <obj.npz> \
    --start_stop_json <json> --out_dir <out> \
    --reconstruction --recon_sample_rate 10 \
    --orbit_frames 0 --offset_frames 0 --fps 10
```

### Both
```bash
CUDA_HOME=/lusr/cuda-12.1.1 PATH=/lusr/cuda-12.1.1/bin:$PATH \
  /data/sateesh/miniconda3/bin/conda run -n gsplat3 \
  python test_composed_novel_view_synthesis.py \
    --scene_checkpoint <ckpt> --scene_colmap_dir <colmap> \
    --scene_images_dir <images> \
    --object_ckpt <obj.pt> --object_data_dir <obj_dir> --object_poses <obj.npz> \
    --start_stop_json <json> --out_dir <out> \
    --orbit_frames 30 --orbit_radius 1.0 --offset_frames 30 \
    --reconstruction --recon_sample_rate 10 \
    --fps 10 --log_wandb --wandb_project 3dmoma_pipeline
```
