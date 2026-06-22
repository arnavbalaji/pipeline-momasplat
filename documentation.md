# 3D-MoMa Pipeline Documentation

Pipeline for reconstructing static scenes and dynamic objects using Gaussian Splatting, then compositing them for novel-view synthesis.

> New here? Read [walkthrough_milk_bottle.md](walkthrough_milk_bottle.md) for an end-to-end run (reconstruction + generation). Expected input data format: [data_format.md](data_format.md).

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
**`run_segmentation.py`** / **`run_segmentation_parallel.py`** - Generate object/scene masks using GSAM + SAM2
- **Input**: `il_frames_padded/`, `merged.mp4`, `global_start_end_frames.json`
- **Output**: Masks in `il_frames_padded/demo_*/masks_{obj_id}/`, scene masks in `{colmap_dir}/scene_masks/`
- **Stages** (gated independently via `params.skip`): `gsam` → `sam2` → `postprocessing` (02a/02b/02c per-object + 03a–03d combined). Merging within postprocessing now uses `merge_demos_parallel.py`, which symlinks files by default (`--link-mode {symlink,hardlink,copy}`).
- **External repos**: `gsam_repo`, `gsam_script`, `sam2_repo` configurable via `env`; defaults preserved.
- **Usage**: `python run_segmentation_parallel.py --config configs/segmentation_<scene>.yaml`

**`run_segmentation_parallel_diff.py`** - Re-run segmentation only for demos whose `start_clicks.json` changed
- **Input**: `--config` (same schema as `segmentation_conf.yaml`; `class_name`/`class_names_json` not needed — GSAM is skipped), `--old_clicks` and `--new_clicks` JSON paths
- **Behavior**:
  - Diffs the two clicks JSONs; demos that differ (modified or added) are "changed".
  - Writes a filtered `changed_start_clicks.json` and runs `run_sam_video_parallel.py` on those demos only (with `--overwrite`).
  - Aggregate steps (`generate_masked_rgb_*`, `merge_demos_*`, `pack_rgba_*`, `invert_masks`, `sam2_sanity_check`) re-run with `--overwrite` because they pool all demos.
  - If no demos changed, only copies the new clicks file into place and exits.
  - Skips GSAM and the manual verification gate (caller supplies clicks).
- **Output**: Updated SAM2/merged outputs under `gsam_data_dir`; logs and `diff_manifest.json` under `{input_dir}/scene_logs/segmentation[_cropped]_diff/`
- **Flags**: `--dry_run` prints the diff and exits without running anything
- **Usage**:
  ```bash
  python run_segmentation_parallel_diff.py \
    --config configs/segmentation_<scene>.yaml \
    --old_clicks <old_start_clicks.json> \
    --new_clicks <new_start_clicks.json>
  ```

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
  - `--smooth_trans_thr` (default 0.05) + `--smooth_rot_thr` (default 3.0°): drop near-stationary keyframes. Note: 3.0° default has not been verified against prior-scale scenes.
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
- **Key params**: `object_index`, `iou_threshold`, `maximum_gap`, `skip` (filter|crop|vggt|sim3|gsplat), `use_ba`, `center_crop`, `nav_demo`, `reference_frame_idx`, `wandb_project`
- **Output dir**: `<root>/filtered_obj_<idx><suffix>_all_<iou>/` (suffix distinguishes viewpoint variants)
- **Stages**: filter → optional crop → VGGT/Colmap (env `fastvggt`) → copy rgba → Sim3 (env `fastvggt`) → simple_trainer (env `gsplat_wg`) → pose interpolation. Per-stage logs at `<output>/pipeline_logs/0X_*.log`.

**Per-viewpoint rule**: VGGT cannot fit a coherent reconstruction across heterogeneous camera viewpoints. Run **one config per (object_index × viewpoint)**. Mixing demos from different viewpoint folders into one VGGT run produces broken geometry. The utility scripts below enforce this convention.

#### Utility scripts (`utility_scripts/`)
- **`generate_obj_configs.py`** — Reads `<root>/metadata.json` + `<root>/skip_demos.json`, groups man demos by viewpoint, emits one YAML config + one `vggt_demo_names_<view>.json` per (viewpoint × IoU). Default IoU sweep: 0.7 0.8. Auto-creates `intrinsics.json` from a constant fallback if missing. Supports `--test` to also emit test-mode configs pointing at 50-frame test subsets, `--wandb-project`, `--cuda-devices`, `--skip "sim3 gsplat"`.
- **`resolve_reference_indices.py`** — Resolves per-viewpoint VGGT reference frames from `<root>/data_params.json`. Converts demo-local PNG names to global filenames via `merged_demos_<idx>/rgb/` symlink-target lookup (authoritative; the math via `global_start_end_frames.json` diverges when demos are skipped between merge iterations). Missing-policy options: `prompt`, `skip`, `error`, `last100` (deterministic mid-tail-of-man-phase fallback). Copies resolved-frame PNGs into `sam2_sanity_check/reference_frames_obj<idx>/` for visual review.
- **`make_test_subset.py`** — Builds 50-frame symlink-only test subsets per viewpoint at `<root>/il_frames_padded_test_<view>/merged_demos_<idx>/{rgb,masks_X,masked_rgb_X,images_rgba_X}/`. Pins viewpoint reference frames into each subset (must_include logic).
- **`launch_obj_gsplat_parallel.sh`** — Launches multiple configs in parallel tmux sessions. Pre-warms the 4.7 GB VGGT ckpt into page cache once (avoids disk thrash from 6 concurrent ckpt loads). Sets `WANDB_API_KEY` from `/mnt/efs/.secrets/wandb_api_key`, `WANDB_DIR=/tmp/wandb_<session>` (avoids the namespace-package shadow), and per-session `CUDA_VISIBLE_DEVICES`. Format: `SESSION=GPU=CONFIG_PATH ...`.
- **`summarize_viewpoint_runs.py`** — Aggregates VGGT runs for one viewpoint, logs a wandb Table to project `fastvggt_run_summaries` with run name `<dataset>_<viewpoint>_<YYYY-MM-DD>_summary`. Reads `sparse_ba/` via pycolmap to extract registered frame count + 3D point count. Run after each viewpoint's IoU sweep finishes.

#### Empirical findings (drawer-data, 4-viewpoint, object 0)

| Strategy | Frames in | Reg | Pts3D | Final BA cost |
|---|---|---|---|---|
| Per-viewpoint isolated (view2 alone) | 38 | 28 | **116,235** | 0.22 px |
| Per-viewpoint isolated (view3 alone) | 41 | 32 | 36,076 | 0.21 px |
| Mixed-viewpoint, uniform 1/12 of man (filter SKIPPED) | 400 | 296 | n/a | n/a |
| Mixed-viewpoint, IoU 0.9 filter, no nav | 391 | 124 | n/a | n/a |
| Mixed, IoU 0.92 + gap=50, alt ref frame (good anchor) | 163 | 105 | 9,703 | 0.36 px |
| Mixed, IoU 0.92 + gap=50, original ref (poor anchor) | 233 | 51 | 12,284 | 0.39 px |

- **Per-viewpoint runs produce 5-10× denser models** than mixed-viewpoint runs at comparable BA cost.
- **Reference frame choice matters substantially** — 2× swing in registered count for the same input set with a different ref. Mid-manipulation-phase frames anchor better than boundary frames.
- **Uniform sampling outperforms IoU filter** for raw registration count. IoU+gap optimizes for diversity but VGGT's track predictor benefits from frame-to-frame coherence that IoU filtering removes.

#### Bug fixes baked into the code
- **VGGT 400-frame cap** at `eval_custom_colmap.py:522` — outputs over 400 get silently chopped (sorted natsort, tail loses).
- **`wandb.init` namespace shadow** — empty `wandb/` runtime dir in cwd shadows the installed wandb. Always set `WANDB_DIR=/tmp/wandb_<session>` outside repo cwd.
- **`WANDB_PROJECT` propagation** — `eval_custom_colmap.py:471` now reads `os.environ.get("WANDB_PROJECT", "FastVGGT-logs")` so `params.wandb_project` from obj configs flows to VGGT runs.
- **Reference-frame protection** (3 layers): test subsets pin refs (must_include in `make_test_subset.py`); `filter_frames.py --always-keep <ref>` splices ref back even if IoU filter would drop it; `eval_custom_colmap.py` re-adds ref if demo-filter drops it.
- **Filter copy step tolerates missing src** — wraps `shutil.copy` in try/except, logs `Copy summary: copied=X, missing/skipped=Y`, continues. Lets you delete frames from source mid-run without crashing.
- **Filter parallel-RGB prefetch** — added to `_filter_man_frames`. Eliminates per-frame `cv2.imread` of full-res 1920×1080 PNGs in the iou>=0.9 tie-break path. ~5× total filter speedup. Memory: ~38 GB cache for ~6500 RGBs.
- **Default workers 16 → 48** in mask prefetch (host has 96 cores).
- **Conda path auto-detection** in `run_object_gsplat.py` — tries `/home/ec2-user/miniconda3`, `/data/sateesh/miniconda3`, `~/miniconda3`, `~/anaconda3`.
- **`maximum_gap` config plumbing** added (was previously a CLI-only flag of `filter_frames.py`).
- **VGGT exits 0 on `❌ Reference frame not found`** — bare `return` in eval_custom_colmap doesn't propagate failure. Watch wrappers should match `======= END <name> (exit N) =======` (true exit code), not the literal `pipeline finished` string.

#### Quick recipe: per-viewpoint sweep
```bash
# 1. Resolve references
python utility_scripts/resolve_reference_indices.py \
    --root-dir <root> --object-index 0 --missing-policy last100

# 2. Generate configs
python utility_scripts/generate_obj_configs.py \
    --root-dir <root> --object-index 0 --iou-thresholds 0.7 0.8 \
    --skip "sim3 gsplat" --wandb-project <name> --test

# 3. Optional: build 50-frame test subsets
python utility_scripts/make_test_subset.py --root-dir <root> --object-index 0 --n-frames 50

# 4. Launch in parallel (pre-warms ckpt, staggers init)
utility_scripts/launch_obj_gsplat_parallel.sh \
    v1_07=0=<root>/configs/obj_config_obj0_view1_iou070.yaml \
    v1_08=1=<root>/configs/obj_config_obj0_view1_iou080.yaml ...

# 5. After IoU sweep finishes per viewpoint, log wandb summary table
python utility_scripts/summarize_viewpoint_runs.py \
    --root-dir <root> --object-index 0 --viewpoint view2
```
See `.claude/skills/run-object-gsplat/SKILL.md` for the full reference, including hand-rolled config patterns, format of `metadata.json`/`skip_demos.json`, and per-stage skip semantics.

**`render_object_train_set.py`** - Verify object reconstruction
- **Modes**: Orbit (camera moves) / Turntable (`--turntable`, object rotates)
- **Args**: `--ckpt`, `--data_dir`, `--out_dir`, `--orbit_frames`, `--offset_frames`, `--orbit_360`, `--white_bg`

### Synthesis & Evaluation
**`test_object_gsplat.py`** - Unified object evaluation (turntable + paste + wandb)
- **Args**: `--render_train`, `--render_paste`, `--turntable_frames`, `--offset_frames`, `--background_dir`, `--poses`, `--wandb_project`

**`test_composed_novel_view_synthesis.py`** - Composed scene+object NVS
- **Config**: `--config <yaml>` (YAML config file, same pattern as `render_cam_delta_nvs.py`). All fields can be overridden via CLI args.
- **Config fields**: `scene_checkpoint`, `scene_colmap_dir`, `scene_images_dir`, `object_ckpt`, `object_data_dir`, `object_poses`, `start_stop_json`, `out_dir`, `demo_names`, `orbit_frames` (30), `orbit_radius` (3.0), `orbit_angle` (15.0), `orbit_axis` (world_y), `offset_frames` (30), `offset_horiz` (1.0), `offset_vert` (0.5), `fps` (5), `save_frames`, `no_collage`, `reconstruction`, `recon_sample_rate` (10), `wandb_project`, `wandb_run_name`, `log_wandb`
- **Example config**: `configs/config_composed_nvs_example.yaml`
- **Output**: Orbit/offset videos per demo, reconstruction videos, logged to wandb
- **Orbit**: Scene-centric (focal point along camera forward axis), identical to `render_scene_train_set.py`

**`render_and_paste_object.py`** - Render object and composite onto background
- **Args**: `--ckpt`, `--data_dir`, `--background_dir`, `--out_dir`, `--poses` (optional)
- **Output**: Composited videos per segment

**`render_cam_delta_nvs.py`** - Camera-delta NVS: scene + object (+ optional robot) at perturbed camera poses
- **Input**: `scene_poses_interpolated.npz`, `obj_poses_interpolated.npz`, `cam_base_deltas.json`, `global_start_end_frames.json`; optionally `robot_dir/demo_*/` for robot compositing
- **Config**: YAML config (all fields overridable via CLI)
- **Args**: `--config` (required), `--delta_scale` (19.6), `--sample_rate` (1), `--obj_alpha` (1.0), `--robot_alpha` (0.8), `--depth_scale` (14.0), `--fps` (5), `--save_frames`, `--save_videos`, `--no_depth`, `--save_h5`, `--source_h5_dir`, `--h5_out_dir`, `--overwrite_h5`, `--render_robot`, `--use_rpc`, `--ik_root_out_dir`, `--max_deltas` (subsample), `--wandb_project`, `--wandb_run_name`
- **Delta JSON formats**: Supports two formats: (1) **Flat**: `{"cam_deltas": [...], "base_deltas": [...]}` — same deltas for all demos. (2) **Per-demo**: `{demo_name: {"cam_deltas": [...], "base_deltas": [...], "centroid_world": [...], ...}}` — different deltas per demo (e.g., from `circular_trajectory_sampler.py`). Format is auto-detected.
- **`cam_deltas_post_process: true`**: Convert sim-frame sampler output to COLMAP cam-local OPT in-process before rendering (same transform as `colmap_deltas_from_sampler.py`). Auto-detects sibling `base_delta_ik_perturbed.json` next to `cam_deltas_json`; fails fast if missing. Implies `cam_deltas_already_colmap: true`. Writes an audit snapshot to `out_dir/perturbed_cam_deltas_colmap.json`. Ref frame picked by `cam_deltas_ref_frame` (`man_start` default, or `nav_start`).
- **Delta subsampling** (`--max_deltas N`): Evenly subsample to N deltas per demo when the input has more than N.
- **Camera delta convention**: 6-element `[tx, ty, tz, rx, ry, rz]` — translation in camera optical frame scaled by `delta_scale`, rotation as Euler xyz in degrees (not scaled). `t_new = t + R_old @ (delta_t * s)`, `R_new = R_old @ R_delta`
- **Compositing**: same as `reconstruct_scene_object_robot.py` — depth-based by default; robot optional
- **HDF5 output** (`--save_h5`): produces per-(demo, delta) HDF5 files matching the IK pipeline format. Requires `--source_h5_dir` (directory with source `demo_*.h5` files) and `robot_dir` to be set. When enabled, all frames are rendered (ignoring `sample_rate`/`skip_initial_frames` for h5; PNG/video sampling still applies). EE poses are rebased via `processing_utils/rebase_utils.py` (pure numpy/scipy, no OmniGibson dependency). Output: `h5_out_dir/demo_{name}_pose_{dx}_{dy}_{dz}_{yaw}.h5` with `obs/{left,right,left_original,tiago_head_image,robot_depth,robot_mask}`, `actions`, `actions_original`
- **IK pipeline integration** (`render_robot: true`): calls `ik_pipeline_rpc.py` (or `ik_pipeline.py` when `use_rpc: false`) before synthesis. Renders robot images to `ik_root_out_dir/rendered_robot/<demo>/<delta_label>/`, writes `cam_deltas.json` there, then sets `robot_dir = ik_root_out_dir/rendered_robot` automatically. Skips IK if `ik_overwrite: false` and output already exists (checks `cam_deltas.json` + all per-demo/delta dirs). Key IK config fields: `ik_conda_env` (required), `ik_data_dir` (required), `cam_extrinsics_json`, `cam_offset_json`, `ik_root_out_dir` (default: `out_dir/robot_renderings`), `ik_single_frame` (render 1 frame per delta)
- **Output**: `out_dir/frames/demo_name/XXXXXX_delta_I.png`, `out_dir/videos/demo_name/demo_name_delta_I.mp4`, `out_dir/cam_deltas/demo_name/cam_deltas.npy`, `out_dir/h5_saved/demo_*_pose_*.h5` (when `--save_h5`)
- **Note**: Always use `conda run --no-capture-output` so script output streams to the terminal. Without it, output is buffered/suppressed and nothing is logged until the process exits.
- **Usage**:
  ```bash
  CUDA_HOME=/lusr/cuda-12.1.1 PATH=/lusr/cuda-12.1.1/bin:$PATH conda run --no-capture-output -n gsplat_wg \
  python render_cam_delta_nvs.py --config config_cam_delta_nvs.yaml \
    [--sample_rate 10] [--delta_scale 19.6] [--save_videos]

  # With HDF5 output:
  CUDA_HOME=/lusr/cuda-12.1.1 PATH=/lusr/cuda-12.1.1/bin:$PATH conda run --no-capture-output -n gsplat_wg \
  python render_cam_delta_nvs.py --config config_cam_delta_nvs.yaml \
    --save_h5 --source_h5_dir /path/to/original_il_data [--overwrite_h5]
  ```

**`circular_trajectory_sampler.py`** - OmniGibson-integrated circular trajectory sampler
- **Env**: `behavior` (OmniGibson RPC client); automatically calls `compute_centroids.py` in `gsplat_wg` as subprocess
- **Input**: Config YAML, H5 demo files (for joint states), OG RPC server running on specified port
- **Config**: YAML config (all fields overridable via CLI)
- **Args**: `--config` (required), `--num_deltas` (100), `--max_angle_deg` (45), `--out_dir`, `--demo_names`, `--og_host` (127.0.0.1), `--og_port` (5558), `--h5_demo_dir`, `--randomize_radius`, `--randomize_torso`, `--cam_extrinsics_json`, `--cam_offset_json`
- **How it works**:
  1. Invokes `compute_centroids.py` (gsplat_wg subprocess) to get object centroids per demo
  2. Connects to OG RPC server, loads joint states from H5 files
  3. For each demo: sets up OG scene (joints, table, cameras); generates a single circular sweep around centroid with uniform angular spacing on [-max_angle, +max_angle] plus Gaussian jitter (std = 0.5 × step size) per sample. Each sample gets independent ±`lateral_range` lateral + ±`orient_range_deg` yaw perturbations (defaults: 0.05 m, 5.0 deg). `np.random` is seeded with `hash(demo_name)` so each demo gets a distinct reproducible random stream. Renders robot + topdown views at each pose.
  4. Computes cam deltas from actual OG camera poses (more accurate than analytical)
  5. Optional per-step radius randomization: N(0, 1.5cm) clamped ±5cm (radial base offset)
  6. Optional per-step torso randomization: N(0, 1.5cm) clamped ±5cm
- **Base delta format**: `[dx, dy, dtorso, dyaw]` — XY displacement in sim world, torso lift value, yaw to face object
- **Cam delta format**: `[tx, ty, tz, rx, ry, rz]` — translation in optical frame, rotation as Euler xyz degrees (from actual OG camera poses)
- **Output**: `out_dir/circular_traj_deltas.json` (per-demo centroid + base_deltas + cam_deltas), `out_dir/visualizations/{demo}_centroid_vis.png`, `out_dir/visualizations/{demo}_sampled_positions.png` (top-down scatter of sampled base + camera positions + centroid), `out_dir/visualizations/{demo}_trajectory_collage.gif`
- **Prerequisites**: OG RPC server running in tmux: `conda run -n behavior python tiago_topdown_rpc_server.py --port 5558`
- **Usage**:
  ```bash
  # Start OG server first (in tmux, on a free GPU)
  CUDA_VISIBLE_DEVICES=4 conda run -n behavior python \
    /data/sateesh/3D-moma/3dmoma-action-generation/tiago_topdown_rpc_server.py --port 5558

  # Run sampler (behavior env)
  conda run -n behavior python circular_trajectory_sampler.py \
    --config configs/circular_traj_config.yaml \
    [--demo_names demo_21] [--num_deltas 100] \
    [--randomize_radius] [--randomize_torso]
  ```

**`visualize_circular_sampler.py`** - Standalone viz for sampled base positions (no OmniGibson)
- **Env**: any env with `numpy`, `matplotlib`, `scipy`, `PyYAML` (e.g., `gsplat_wg`)
- **Input**: Same YAML config as `circular_trajectory_sampler.py` + a precomputed `centroids.json`
- **What it does**: Reuses `CircularTrajectorySampler._generate_trajectory_poses` and `_save_positions_viz` to regenerate poses and render the top-down PNG (base positions + centroid + table + distance rings + scale bar). Skips OG camera positions since it doesn't run the simulator.
- **Args**: `--config` (required), `--centroids_json` (default `{out_dir}/centroids.json`), `--demo_names`, `--num_deltas`, `--max_angle_deg`, `--randomize_radius`, `--randomize_torso`, `--cam_yaw_offset_deg` (default 0)
- **Usage**:
  ```bash
  python visualize_circular_sampler.py \
    --config configs/circular_traj_mar_28_from_prev.yaml \
    --demo_names demo_0
  ```
- **Use case**: Iterate on sampling strategy (angular spacing, jitter std, perturbation ranges) and plot styling without spinning up the OG server.

**`circular_trajectory_sampler_ikaligned.py`** - ik_pipeline-aligned variant of the circular sampler
- **Env**: `behavior` (OmniGibson RPC client); invokes `compute_centroids.py` in `gsplat_wg` as subprocess
- **Purpose**: Same sampling behavior as `circular_trajectory_sampler.py`, but produces `cam_deltas` that are numerically aligned with `/data/sateesh/3D-moma/3dmoma-action-generation/ik_pipeline.py`, so the output JSON can be fed directly into the IL generation + `render_cam_delta_nvs.py` pipeline without recalibration.
- **Key differences vs. circular_trajectory_sampler.py**:
  1. Asserts/documents the expected camera intrinsics (`K_ros`, `cam_resolution` config keys, defaulting to ik_pipeline's 480p preset). Server must be booted with matching defaults.
  2. **Two-pass torso→cam offset** measured once per run before the per-pose loop (ik_pipeline lines 423-441). Scaled by each pose's `dz_torso` and added into `total_world_delta`. When `randomize_torso=false`, the term is zero — safe to always run.
  3. **Near-zero clipping** on emitted cam_deltas (`|v| < 1e-4 → 0`), matching ik_pipeline.
  4. **Fixed origin cam pose across demos** (instance-level, set on the first demo's first pose). Gate via `use_fixed_origin_across_demos` config flag (default `true`).
- **New config keys**: `K_ros`, `cam_resolution` ([h,w]), `use_fixed_origin_across_demos`, `torso_probe_delta` (probe used for the two-pass offset, default 0.05 m), `thumbnails_dir` (optional — path to a thumbnails root produced by `render_sampled_thumbnails.py`).
- **New CLI flags**: `--thumbnails_dir`, `--use_fixed_origin_across_demos` (in addition to all flags of the base sampler).
- **Plot**: the emitted `{out_dir}/visualizations/{demo}_sampled_positions.png` is **zoomed to the camera sample region** with a full-world inset in the corner (table + centroid + zoom-window marker). When `thumbnails_dir` is provided, ~12 evenly-spaced rendered thumbnails are overlaid along their sampled base positions.
- **Usage**:
  ```bash
  conda run -n behavior python circular_trajectory_sampler_ikaligned.py \
    --config configs/circular_traj_mar_28_from_prev.yaml \
    [--demo_names demo_0] [--thumbnails_dir /path/to/thumbnails]
  ```

**`visualize_circular_sampler_ikaligned.py`** - Standalone viz for the ik-aligned sampler (no OmniGibson)
- Mirrors `visualize_circular_sampler.py` but imports `CircularTrajectorySamplerIKAligned`. Supports `--thumbnails_dir` so you can preview the plot with rendered thumbnails overlaid before running OG. Analytical cam_deltas still skip the torso→cam offset term; see the ikaligned sampler docstring for calibration limits.

**`plot_combined_two_sets.py`** - Per-demo overlay of two `cam_deltas` JSONs on one top-down plot
- **Purpose**: Compare an older "set A" (e.g. `circular_cam_deltas_v4.json` produced by `circular_trajectory_sampler_ikaligned.py`) against a new "set B" (e.g. output of `replay_base_deltas_through_og.py`) in the same sim frame, so you can see where the new samples sit relative to the original sweep.
- **Inputs**: `--config` (YAML, for `table_dims`), `--json_a` (filtered by `--max_norm_a`, default 0.20 m L2 on `cam_delta` translation — origin idx 0 always preserved), `--json_b` (plotted in full).
- **Visual style**: set A = viridis dots + steelblue arrows (current per-demo style); set B = `darkorange` X markers + `darkorange` arrows; shared origin = crimson ring; centroid = red star. Landscape 14×9 canvas.
- **Thumbnails**: `--thumbnails_dir` enables tiered thumbnail overlay (origin big, 2 angular extremes medium, 4 middle small) from set A's retained samples, keyed by original sample index in `{thumbnails_dir}/{demo}/index.json`.
- **Output**: one PNG per demo at `{out_dir}/{demo}_combined.png`; `out_dir` defaults to `{dirname(json_b)}/visualizations_combined`, overridable with `--out_dir`.
- **Usage**:
  ```bash
  /data/sateesh/miniconda3/bin/conda run -n behavior \
    python plot_combined_two_sets.py \
      --config configs/circular_traj_apr_12.yaml \
      --json_a /.../circular_traj_apr_12/circular_cam_deltas_v4.json \
      --json_b /.../small_deltas_viewpoint2_replay/cam_deltas.json \
      --max_norm_a 0.20 \
      --thumbnails_dir /.../circular_traj_apr_12/thumbnails
  ```

**`render_sampled_thumbnails.py`** - Render low-res scene+object thumbnails at sampled cam_deltas
- **Env**: `gsplat3` (requires `CUDA_HOME=/lusr/cuda-12.1.1`). Scene checkpoint loaded via `nerfbaselines.load_checkpoint`; object via `load_runner`.
- **Input**: Same YAML config as the circular sampler (for `scene_*`, `object_*`, `start_stop_json`, `out_dir`) + a per-demo `cam_deltas.json` (e.g., `circular_traj_deltas.json`).
- **What it does**: For each demo, picks the earliest frame with both scene and object poses, computes `T_WO` once, applies each `cam_delta` to that reference scene pose via `apply_cam_delta`, renders scene+object via `render_composed_frame_with_depth`, downsamples to a thumbnail. Skips robot/IK — purely a visualization preview.
- **Args**: `--config` (required), `--cam_deltas_json` (default `{out_dir}/circular_traj_deltas.json`), `--thumbnails_subdir` (`thumbnails`), `--thumb_size` (160), `--max_deltas` (subsample), `--demo_names`, `--delta_scale`, `--skip_existing`.
- **Output**: `{out_dir}/thumbnails/{demo}/delta_{i:03d}.png` + `{out_dir}/thumbnails/{demo}/index.json` (maps `i → base_delta, cam_delta, path`). Consumed directly by the ikaligned sampler/viz when `thumbnails_dir` is set.
- **Usage**:
  ```bash
  CUDA_HOME=/lusr/cuda-12.1.1 PATH=/lusr/cuda-12.1.1/bin:$PATH \
    /data/sateesh/miniconda3/bin/conda run -n gsplat3 \
    python render_sampled_thumbnails.py \
      --config configs/circular_traj_mar_28_from_prev.yaml \
      --cam_deltas_json /path/to/circular_traj_deltas.json \
      --max_deltas 40
  ```

**`compute_centroids.py`** - Object centroid computation via gsplat depth + segmentation masks
- **Env**: `gsplat_wg` (requires CUDA); called as subprocess by `circular_trajectory_sampler.py`
- **Input**: Object gsplat checkpoint, scene/object poses, segmentation masks, start_stop_json
- **Config**: Same YAML config as `circular_trajectory_sampler.py`
- **Args**: `--config` (required), `--out_dir`, `--demo_names`
- **How it works**: For each demo's first frame, renders object depth via gsplat, loads segmentation mask, back-projects masked pixels to 3D to find the object centroid in COLMAP-world and sim-world coordinates
- **Output**: `out_dir/centroids.json` (per-demo `centroid_world`, `centroid_sim`, `centroid_2d`, `first_frame`), `out_dir/visualizations/{demo}_centroid_vis.png`
- **Usage** (typically called automatically, but can run standalone):
  ```bash
  CUDA_HOME=/lusr/cuda-12.1.1 PATH=/lusr/cuda-12.1.1/bin:$PATH conda run -n gsplat_wg \
  python compute_centroids.py --config configs/circular_traj_config.yaml \
    [--demo_names demo_21] [--out_dir ...]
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

### `sim3_io.py` — Sim3 loader (sim ↔ COLMAP)
Single source of truth for the `R_SIM_TO_COLMAP`, `T_SIM_TO_COLMAP`, `delta_scale`
triple. Each dataset stores a fitted `sim3.json` next to its processed root.
Entry-point scripts (`render_cam_delta_nvs.py`, `compute_centroids.py`,
`sample_and_ik_unified.py`) read `sim3_json` from their YAML config and call
`sim3_io.set_active(<path>)` once at startup; library functions retrieve the
transform via `sim3_io.get_active()` (returns a `Sim3(R, T, scale)` dataclass).

### `fit_sim3_umeyama_fk.py` — Sim3 fitter (FK + Umeyama)
Fits a fresh `sim3.json` for a new dataset. No `cam_height_sim` assumption and
no OG dependency — pairs FK-derived sim-world cam centers (`head_fk.t_base_camera`
applied to per-frame `obs/base`, `obs/head_joints`, `obs/torso` from h5) with
COLMAP cam centers from `scene_poses_interpolated.npz`, then runs Umeyama
with scale fixed to `depth_scale`. Anchors are bootstrapped from an initial
(R, T) and refined; converges in ~3 iters.

```bash
python fit_sim3_umeyama_fk.py \
    --scene_poses     /data/sateesh/3D-moma/<dataset>_processed/scene_colmap/scene_poses_interpolated.npz \
    --start_stop_json /data/sateesh/3D-moma/<dataset>_processed/global_start_end_frames.json \
    --h5_demo_dir     /mnt/efs/<dataset> \
    --cam_offset_json /home/ec2-user/3dmoma-action-generation/cam_offsets/cam_offset_26th_feb.json \
    --delta_scale     <depth_scale from unified_config.yaml> \
    --out_json        /data/sateesh/3D-moma/<dataset>_processed/sim3.json
```

The script prints a baseline RMS using the prior R/T and a per-iteration
breakdown; healthy fits land at <30 mm cam-center residuals on a multi-room
scene. The implied cam plane height should match the URDF FK chain
(~1.20 m at `torso=0.20 m`, scaling linearly with torso lift).

After fitting, point your dataset's runtime config (e.g.
`configs/generation_config_<dataset>.yaml`) at the new file with
`sim3_json: <path>` and the unified pipeline picks it up automatically.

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

### Segmentation config (`run_segmentation*.py`)

```yaml
env:
  cuda_devices: "1,2,3,4,5"     # NO spaces (parsed as comma-separated)
  gsam_env: "gsam2"
  sam2_env: "sam2"
  gsam_repo:   "/data/sateesh/gsam2/Grounded-SAM-2"   # external repo (optional, has default)
  gsam_script: "grounded_sam2_gd1.5_demo.py"          # relative to gsam_repo (optional, has default)
  sam2_repo:   "/home/ec2-user/sam2-momasplat"        # external repo (optional, has default)

params:
  skip: ""                  # tokens: gsam, sam2, postprocessing (comma/space separated)
  use_box_prompt: false
  center_crop_colmap: false
  overwrite_gsam: false
  overwrite_sam2: false

data:
  input_dir: "/data/scene_name"
  class_name: "object"
  num_objects: 1
  colmap_dir_name: "scene_colmap"

  # Optional: parents to keep visible in the scene reconstruction. Listed
  # parents are excluded from the invert_masks union, so their pixels remain
  # in scene_colmap/scene_masks. Defaults to [] (every object carved out, the
  # standard wild-gaussians setup). Names must match `objects[*].name` (or
  # `class_name` in the legacy single-class form).
  # scene_keep_objects: ["drawer_top"]
```

**Skip tokens:**
- `gsam` — skip Grounded-SAM extraction (requires `start_clicks.json` to already exist).
- `sam2` — skip SAM2 video segmentation (requires `demo_*/masks_*` to already exist).
- `postprocessing` — skip 02a/02b/02c per-object steps + 03a–03d combined steps.
- `invert_masks` — skip just the scene-mask inversion step (e.g. when iterating on `scene_keep_objects` and only that step needs redoing).

**`scene_keep_objects` mechanics:** wired through to `data/invert_masks_parallel.py`'s new `--masks_dirs` flag. When set, the driver passes the per-parent `merged_demos_<j>/masks_<j>` dirs for parents NOT in the keep list; `invert_masks_parallel.py` ORs them frame-by-frame and inverts. When unset (default), the driver passes the precomputed `merged_demos_combined/masks_combined` via the legacy `--masks_dir` path.

**External repos** (`gsam_repo`, `gsam_script`, `sam2_repo`): if unset, defaults to the values shown above.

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

### Coordinate Frames

Four frames interact across the pipeline. Staying consistent with their
handedness, scale, and cam-local basis is load-bearing for cam-delta
correctness; mis-applying any of them produces perceptible offsets
(e.g. centroid projection drifting 100+ px off the object).

| Frame | Axes | Cam-local basis | Units | Where used |
|---|---|---|---|---|
| **COLMAP world** | arbitrary (fit by SfM) | **OPT** — opencv optical: X-right, Y-down, Z-forward | COLMAP units (unitless; scene ≈ a few units across) | scene_poses_interpolated.npz, object obj_poses_*.npz, scene_c2w in gsplat, `centroid_world` in centroids.json |
| **OG sim world** | Z-up, X-forward (OG default) | **USD** — OG camera convention: X-right, Y-up, Z-backward | meters | OG RPC cam pose (`cam.get_position_orientation()`), sampler's `cam_pos_local/cam_quat_local`, IK pipeline's `pC_A,qC_A` and `pc_B,qc_B`, `centroid_sim` |
| **xtion ROS optical** | same physical cam as USD | **OPT** | meters | `robot.links["xtion_rgb_optical_frame"]` before `xtion_pose_to_cam_pose` flips to USD |
| **Image pixel** | (u→right, v→down) | n/a | px | `projection_uv` in sampler JSON, `intrinsics.json` (1920×1080) |

#### Cam-local basis flip

```python
FLIP = diag(1, -1, -1)     # USD → OPT, self-inverse
```

This is a 180° rotation about X; it flips Y (up↔down) and Z
(forward↔backward) while keeping handedness. Applies ONLY to the
cam-local axes — never to world axes.

Converting a vector expressed in USD cam-local basis to OPT cam-local
basis: `v_opt = FLIP @ v_usd`. Converting a rotation: `R_opt = FLIP @
R_usd @ FLIP^T`.

`ik_pipeline_rpc.py` uses this flip (`_USD_TO_OPT`) when emitting
`cam_delta`; removing it silently leaves deltas in USD basis and the
renderer (which expects OPT, to match scene_c2w) rotates around the
wrong axes.

#### Sim ↔ COLMAP world alignment (SIM3)

A rigid-plus-scale transform, calibrated once on demo_21's first
frame, fixed in [`compute_centroids.py:55-61`](compute_centroids.py#L55-L61):

```python
R_SIM_TO_COLMAP = 3x3 rotation  # ≈ 123° rotation; sim +Z maps to colmap −Y
T_SIM_TO_COLMAP = 3-vector      # [-2.75, 4.92, 7.85]
delta_scale     = 6.934         # sim-meters → COLMAP units
```

**Position**
```
pos_colmap = T_SIM_TO_COLMAP + delta_scale · R_SIM_TO_COLMAP @ pos_sim
pos_sim    = R_SIM_TO_COLMAP^T · (pos_colmap − T_SIM_TO_COLMAP) / delta_scale
```

**Orientation** (cam-to-world; note the basis flip on the cam-local side)
```
R_cw_colmap_OPT = R_SIM_TO_COLMAP · R_cw_sim_USD · FLIP
R_cw_sim_USD    = R_SIM_TO_COLMAP^T · R_cw_colmap_OPT · FLIP
```

**Projection is invariant** under this SIM3: projecting the centroid
through either `(cam_sim, centroid_sim)` in sim world or
`(SIM3(cam_sim), centroid_world)` in COLMAP world yields the same
pixel (within rounding). This is why the sampler's `projection_uv`
round-trips cleanly.

#### Per-demo SIM3 residual

`SIM3(·)` is NOT the alignment between OG sim and any given demo's
COLMAP c2w. It is a single global fit. For demo_128 the residual
between `SIM3(pC_A_sim @ anchor, H5 head)` and `scene_c2w[45958]` is
≈ **24 cm in translation, 3.88° in rotation**. This residual is what
breaks "Option A" — composing a sim-frame cam_delta onto
`scene_c2w[F]`: you stack the residual onto the rotational part of
the delta.

Workaround: emit cam_delta relative to `scene_c2w[ref]` directly,
using the sampler's `cam_pos_local/cam_quat_local` mapped into COLMAP
via SIM3. See [`colmap_deltas_from_sampler.py`](colmap_deltas_from_sampler.py)
and `cam_deltas_already_colmap: true` in the renderer config. Applied
to `scene_c2w[ref]` via the existing `apply_cam_delta` path, the
reconstructed cam pose equals `SIM3(sampler_cam_sim)` exactly — no
SIM3 at render time.

#### cam_delta schema

6-element `[tx, ty, tz, rx, ry, rz]` in **cam-local OPT basis** of
the "before" reference cam pose.

- `tx, ty, tz` — **metric** meters. Renderer multiplies by
  `delta_scale` to convert to COLMAP units.
- `rx, ry, rz` — degrees, extrinsic XYZ Euler (scipy's
  `Rotation.as_euler("xyz", degrees=True)`).
- Renderer applies as `T_new = T_before @ [R_delta | t_delta·scale]`.

For the post-processor output, the reference cam is
`scene_c2w[man_start]` (COLMAP frame); for the sampler's raw output
the reference is `pC0_sim` (sim frame) — mixing them produces the
residual-amplified errors above.

#### Reference-frame bookkeeping

- Sampler start index: `start_idx = start_end_frames[demo][0] -
  start_end_frames[demo][2]` (h5-local). `probe_frames_after_start:
  [N]` → probe frame = `start_idx + N`.
- IK pipeline start index: `start_idx = start_end_frames[demo][0]`
  (raw). `ik_start_index_offset: N` → `gen_start_idx = start_idx +
  N`.
- These **differ** — sampler's start is offset by `ss[2]`. Aligning
  both to demo man_start (h5 152 for demo_128) needs:
  sampler `probe_frames_after_start: [149]` and renderer
  `ik_start_index_offset: 0`.
- Renderer looks up `scene_c2w[robot_offset + h5_idx]`;
  `robot_offset = cumulative end-exclusive of prior demos` from
  `global_start_end_frames.json` sorted by start.

---

## Data Utilities

### `data/generate_initial_video_parallel.sh`
End-to-end pipeline that generates videos, extracts IL frames, merges videos, extracts padded frames, generates H5 files, and runs `create_dataset.py` for a given input directory of raw H5 demos.

- **Input**: Directory of raw `demo_*.h5` files
- **Output**: `output_root/` with `videos/`, `il_frames_start_end/`, `il_frames_padded/`, `original_il_data/`, `processed_il_data/`, `processed_il_vis/`, `start_end_frames.json`, `global_start_end_frames.json`, `merged.mp4`
- **Resume**: Each sub-step has skip logic for already-processed demos (except `create_dataset.py` which overwrites)
- **Path handling**: All sub-script invocations resolve from `$SCRIPT_DIR` (derived from `$0`), so the shell script can be invoked from any cwd.
- **Usage**:
  ```bash
  conda activate wg
  bash pipeline_scripts/data/generate_initial_video_parallel.sh <input_dir> <output_root_dir> [workers]
  ```

### `data/create_dataset.py`
Preprocesses individual demo H5 files into grouped, training-ready H5 datasets. Resizes images to 224x224, center-crops non-square images, converts `tiago_head_image` from BGR to RGB, normalizes depth, and slices to single-hand actions.

- **Input**: Directory of per-demo H5 files (from `generate_h5_files.py`)
- **Output**: Grouped H5 file(s) `data_N_to_M.h5` with preprocessed observations
- **Args**: `--data_path`, `--save_path`, `--group_size` (default 100), `--vis_dir` (optional: save 5 sample 224x224 frames every 5th demo), `--render` (live display)
- **Usage**:
  ```bash
  python data/create_dataset.py --data_path <original_il_data> --save_path <processed_il_data> \
    [--vis_dir <vis_output>] [--group_size 100]
  ```

### `data/merge_preprocessed_folders.py`
Merge two mutually exclusive preprocessed folders (output of `generate_initial_video_parallel.sh`) into a single unified folder using symlinks — no frame data is copied.

- **Input**: Two preprocessed folders, each containing `start_end_frames.json`, `global_start_end_frames.json`, `il_frames_padded/demo_*/`, `videos/demo_*.mp4`
- **Output**: `out_dir/` with:
  - `meta.json` — maps each merged demo → `{source_folder, original_demo}`
  - `metadata.json` — merged nav/man classification (`{"nav": [...], "man": [...]}`)
  - `start_end_frames.json` — merged local indices (B demos renamed if conflict)
  - `global_start_end_frames.json` — A entries unchanged; B entries shifted by A's total frame count
  - `il_frames_padded/demo_*/` — directory symlinks to original source dirs
  - `videos/demo_*.mp4` — file symlinks to original source videos
  - Globally-indexed dirs (`merged_demos_*`, `scene_masks`, `shared_frames_*`) — symlinked with offset-renamed filenames
- **Demo renaming**: if B's `demo_N` names clash with A's, B's demos are remapped sequentially after A's max index
- **Usage**:
  ```bash
  python data/merge_preprocessed_folders.py folder_a/ folder_b/ --out_dir merged/
  # Subset selection:
  python data/merge_preprocessed_folders.py folder_a/ folder_b/ --out_dir merged/ \
    --demo_names_a demo_0 demo_1 --demo_names_b demo_0 demo_2
  ```

### `meta.json` schema
```json
{
  "demo_0": {"source_folder": "/abs/path/to/folder_a", "original_demo": "demo_0"},
  "demo_2": {"source_folder": "/abs/path/to/folder_b", "original_demo": "demo_0"}
}
```

### `register_colmap.py`
Register frames from one or more new viewpoints into an existing COLMAP sparse model in a single pass. Automates the cross-registration workflow from `documentation_colmap_registration.md`.

- **Input**: Existing scene_colmap dir (with `colmap/sparse/0/`, `colmap/database.db`), one or more viewpoint specs
- **Steps**: Creates combined frames dir → COLMAP feature extraction → vocab tree matching → image registration → post-process (remove base model frames, strip prefix)
- **Conda env**: `colmap-env`
- **Args**:
  - `--existing_model` — path to existing scene_colmap dir
  - `--viewpoints` — one or more specs in format `prefix:frames_dir:homo_path[:offset]` (offset is the global frame number offset applied when renaming frames in post-processing, default 0)
  - `--out_dir` — output workspace directory
  - `--gpu` — GPU index (default 0)
  - `--sparse_idx` — sparse model index (default 0)
  - `--vocab_tree` — path to vocab tree binary
- **Output**: `out_dir/sparse_final/` — COLMAP model with only the newly registered frames (prefix stripped, global offsets applied)
- **Usage**:
  ```bash
  # Single viewpoint
  conda run -n colmap-env python register_colmap.py \
    --existing_model /path/to/scene_colmap \
    --viewpoints vp1:/path/to/shared_frames_merged:/path/to/homo90.txt:0 \
    --out_dir /path/to/output --gpu 0

  # Multiple viewpoints with global offsets
  conda run -n colmap-env python register_colmap.py \
    --existing_model /path/to/scene_colmap \
    --viewpoints \
      vp1:/path/to/vp1/shared_frames_merged:/path/to/vp1/homo90.txt:0 \
      vp2:/path/to/vp2/shared_frames_merged:/path/to/vp2/homo90.txt:24995 \
      vp3:/path/to/vp3/shared_frames_merged:/path/to/vp3/homo90.txt:36427 \
    --out_dir /path/to/output --gpu 0
  ```

### `data/test_merge_preprocessed_folders.py`
Regression test for `merge_preprocessed_folders.py`. Creates two 2-demo subsets from an existing preprocessed folder, merges them, and verifies all outputs.
- **Requirements**: source folder with ≥4 demos
- **Usage**:
  ```bash
  python data/test_merge_preprocessed_folders.py \
    --source_dir /path/to/preprocessed_folder \
    --tmp_dir /tmp/merge_test
  ```

---

## Quick Reference

### Segmentation
```bash
python run_segmentation.py --config config_scene.yaml

# Re-run only demos whose clicks changed (skips GSAM + verification gate)
python run_segmentation_parallel_diff.py \
  --config configs/segmentation_<scene>.yaml \
  --old_clicks <old_start_clicks.json> \
  --new_clicks <new_start_clicks.json>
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
  --config configs/config_composed_nvs_example.yaml
# Override specific values via CLI:
#   --demo_names demo_0 demo_1 --orbit_angle 30

# Circular trajectory sampler (OG-integrated, behavior env)
# 1. Start OG server (tmux, free GPU)
CUDA_VISIBLE_DEVICES=4 conda run -n behavior python \
  /data/sateesh/3D-moma/3dmoma-action-generation/tiago_topdown_rpc_server.py --port 5558
# 2. Run sampler (auto-calls compute_centroids.py in gsplat_wg)
conda run -n behavior python circular_trajectory_sampler.py \
  --config configs/circular_traj_config.yaml \
  [--demo_names demo_21] [--num_deltas 100] [--max_angle_deg 45] \
  [--randomize_radius] [--randomize_torso]

# ik_pipeline-aligned variant (drop-in cam_deltas for the IL generation pipeline)
conda run -n behavior python circular_trajectory_sampler_ikaligned.py \
  --config configs/circular_traj_config.yaml \
  [--demo_names demo_0] [--thumbnails_dir /path/to/thumbnails]

# Preview rendered thumbnails at sampled cam_deltas (scene+object only, no robot)
CUDA_HOME=/lusr/cuda-12.1.1 PATH=/lusr/cuda-12.1.1/bin:$PATH \
  /data/sateesh/miniconda3/bin/conda run -n gsplat3 \
  python render_sampled_thumbnails.py \
    --config configs/circular_traj_config.yaml \
    --cam_deltas_json /path/to/circular_traj_deltas.json \
    --max_deltas 40

# Standalone ik-aligned viz (no OG) with thumbnail overlay
conda run -n gsplat_wg python visualize_circular_sampler_ikaligned.py \
  --config configs/circular_traj_config.yaml \
  --demo_names demo_0 --thumbnails_dir /path/to/thumbnails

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
| `gsplat3` | Object rendering (legacy; broken pycolmap — use `gsplat_wg` instead) |
| `gsplat_wg` | Scene+object+robot reconstruction; object centroid computation (`compute_centroids.py`) |
| `behavior` | OmniGibson rendering (circular trajectory sampler) |
| `fastvggt` | VGGT structure estimation |
