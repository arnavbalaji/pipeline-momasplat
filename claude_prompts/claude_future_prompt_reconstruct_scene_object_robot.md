# reconstruct_scene_object_robot.py — Status & Design

## Summary
Renders per-demo reconstruction videos compositing three layers:
1. **Scene** gsplat (background) — rendered via nerfbaselines at scene pose
2. **Object** gsplat (alpha-blended onto scene) — rendered via gsplat3 at object pose
3. **Robot** RGB image (mask-composited on top) — loaded from pre-rendered PNG + `_robot_mask.npy`

Only processes demos where robot images exist in `robot_dir/demo_name/`. Uses frame intersection (scene pose ∩ object pose ∩ robot image) per demo.

## Key Files
- **Script**: `reconstruct_scene_object_robot.py`
- **Example config**: `configs/config_reconstruct_27th_feb_exp3.yaml`
- **Environment**: `gsplat_wg` (has both nerfbaselines and gsplat)

## Frame Indexing Conventions

### Scene + Object poses
Both `scene_poses_interpolated.npz` and `obj_poses_interpolated.npz` use **global frame indices** (matching filenames like `010733.png` in the scene images dir). Keys: `frame_indices` (int32), `camtoworld` (N,4,4).

### Robot images
Robot images are **locally indexed per demo**, starting from 0. Files: `{robot_dir}/{demo_name}/{local_idx:06d}.png`.

**Local → global mapping**:
```
global_frame = robot_offset[demo] + local_robot_frame
robot_offset[demo] = end_exclusive of the PREVIOUS demo (0 for first demo)
```

Precomputed before the demo loop:
```python
sorted_demos = sorted(start_stop.keys(), key=lambda k: start_stop[k][0])
robot_offset = {}
prev_end = 0
for demo in sorted_demos:
    robot_offset[demo] = prev_end
    prev_end = int(start_stop[demo][3])
```

Verified for `demo_21`: robot_offset = 10704 (= end_exclusive of demo_20). Robot frames 0–225 → global 10704–10929. demo_21 man_start=10733, so frames 10704–10732 have no scene/object pose; intersection handles this naturally.

Each robot frame also has `_depth.npy` and `_robot_mask.npy`. The mask is loaded and used to composite only robot pixels (mask > 0) onto the scene+object layer.

### global_start_end_frames.json
`demo_name → [man_start, man_end, nav_end, end_exclusive]`
Scene/object frames filtered to `[man_start, end_exclusive)`.

## Demo loop
For each demo in `sorted_demos`:
1. Skip if `robot_dir/demo_name/` doesn't exist or has no PNGs
2. Convert robot local frames → global via `robot_offset[demo]`
3. `common_frames = sorted(scene_frames ∩ obj_frames ∩ robot_global_set)`
4. For each frame: render scene → composite object → load robot PNG + mask → blend robot where mask > 0
5. Write to `out_dir/videos/{demo_name}.mp4`; optionally save frames to `out_dir/frames/{demo_name}/{frame_idx:06d}.png` (global index)

## Config structure
All fields in YAML; any field overridable via CLI:
```yaml
scene_checkpoint, scene_colmap_dir, scene_images_dir, scene_poses
object_ckpt, object_data_dir, object_poses
robot_dir, start_stop_json, out_dir
robot_alpha (0.8), obj_alpha (1.0), fps (5), save_frames (false)
```

## Paths for 27th_feb_exp3
- Scene ckpt: `.../gsplat_scene_curr/checkpoint-50000`
- Scene COLMAP: `.../scene_colmap/colmap` (sparse/0 inside)
- Scene images: `.../scene_colmap/frames`
- Scene poses: `.../scene_poses_interpolated.npz`
- Object ckpt: `.../object_gsplat_results_iou_0.7_obj_0_fixed_intrinsics/ckpts/ckpt_59999_rank0.pt`
- Object data: `.../filtered_obj_0_all_0.7`
- Object poses: `.../filtered_obj_0_all_0.7/obj_poses_interpolated.npz`
- Robot dir: `.../omnigibson_rendering_27th_feb/rendered_robot`
- JSON: `.../global_start_end_frames.json`

## Run command
```bash
CUDA_HOME=/lusr/cuda-12.1.1 PATH=/lusr/cuda-12.1.1/bin:$PATH \
  /data/sateesh/miniconda3/bin/conda run -n gsplat_wg \
  python reconstruct_scene_object_robot.py \
    --config configs/config_reconstruct_27th_feb_exp3.yaml \
    [--robot_alpha 0.8] [--fps 5] [--save_frames]
```

## Output
```
out_dir/videos/demo_21.mp4
out_dir/frames/demo_21/010733.png  # (if --save_frames; named by global index)
```

## TODO / Future
- Use `_depth.npy` for depth-based compositing (z-order robot vs object)
- Currently only `demo_21` has robot renders available in 27th_feb_exp3
