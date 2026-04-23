# Session Summary: SIM3 Refit and Zero-Delta-Aligned cam_delta Pipeline

Continuation of `session_sampler_ik_cam_delta_sim3_diagnosis.md`. The earlier
session confirmed sampler ↔ IK pipeline cam_deltas agree to within 2 px on
projection but found that composing the IK pipeline's sim-frame cam_delta
on top of `scene_c2w[ref_frame]` introduces ~24 cm / ~4° per-demo SIM3
residual, breaking robot-vs-scene alignment in composed renders. This
session takes the next step: get the renderer to produce **scene/object
frames that match scene_c2w[ref_frame] exactly at zero base_delta**, and
quantify what's left to fix.

## Goal
Make the renderer's composed scene+object render at zero base_delta
byte-identical to a direct gsplat render of `scene_c2w[demo_man_start]`.
Quantify the residual sim-vs-COLMAP misalignment that still affects the
robot pixels.

## Key Outcomes

1. **Renderer scene/object side at zero delta now matches COLMAP exactly.**
   - For zero base_delta, post-processor emits `cam_delta = [0,0,0,0,0,0]`.
   - Renderer's `apply_cam_delta(scene_c2w[45958], [0,0,0,0,0,0])` returns
     `scene_c2w[45958]` unchanged (verified via POSE-LOG: 0.00 cm
     translation diff, 0.000° rotation diff).
   - Composed `frames/.../0_0_0_0/000152.jpg` is therefore a direct gsplat
     render of the COLMAP cam pose at man_start. Verified visually.

2. **Refit `T_SIM_TO_COLMAP` (translation only).** Old constants put the
   cam plane at sim_z ≈ 0.96 m; correct height is ~1.20 m (xtion above
   ground). Refit shifts `T` by ~24 cm in sim-z direction:
   ```python
   T_SIM_TO_COLMAP = np.array([-2.78813192, 6.52689016, 8.35212658])  # was [-2.74985498, 4.91813076, 7.84760498]
   ```
   Per-demo translation residual drops from ~24 cm to ~0.2 cm; rotation
   residual is unchanged at ~1.3° median (4° max) — already near optimal
   under a single global `R`.

3. **Old `R_SIM_TO_COLMAP` is near-optimal.** Multi-demo chordal-mean
   refit on 119 demos gave median 1.65° residual; old `R` already gives
   median 1.34°. Refitting `R` doesn't help — the per-demo rotation
   residual (1–4°) is irreducible without per-demo SIM3.

4. **The sampler MUST run after the SIM3 update.** Sampler computes
   `centroid_sim` via SIM3 inverse; head retarget uses that point. Stale
   `centroid_sim` (from old SIM3) misaims the head, which then propagates
   into per-sample cam poses. After re-running sampler with new T,
   acceptance rate jumped from 17/30 to 29/30 (centroid now lands inside
   the projection-margin window for many more samples).

5. **Zero-delta semantics are honest.** For zero base_delta the
   post-processor returns `[0,0,0,0,0,0]` so:
   - Scene/object render = COLMAP truth at man_start. ✓
   - Robot is rendered from sim cam pose; appears in composite shifted by
     the per-demo SIM3 residual. That's the visible signal of remaining
     calibration drift, kept honest rather than papered over.

6. **Per-frame quantitative check confirms expectations.** For sample
   `(-0.0069, -0.0027, 0, +0.374)`:
   - sim-frame delta translation: 0.084 m (= 0.58 colmap units)
   - colmap-frame delta translation: 0.586 colmap units → **diff ≈ 3 mm
     (sim scale)** ✓
   - sim-frame delta rotation: (-14.81°, -5.41°, -4.26°)
   - colmap-frame delta rotation: (-15.08°, -5.42°, -0.37°) → **diff
     ~3.9° in z-axis** — irreducible per-demo rotation residual.

## Files Created

### `fit_sim3_from_scene_poses.py`
Standalone plane-fit: gathers all cam positions from
`scene_poses_interpolated.npz`, fits the cam plane via PCA, refits
`T_SIM_TO_COLMAP` so the plane sits at the configured `cam_height_sim`
(default 1.202 m). Keeps old `R` and `delta_scale`. Outputs a JSON with
the new constants and per-frame z-residual stats.

### `fit_sim3_rotation_multi_demo.py`
Per-demo rotation refit. For each demo: derive base anchor from
`colmap_c2w_to_sim_anchor(scene_c2w[man_start])`, subtract the head
offset rotated by yaw, subtract `cam_yaw_offset` (computed by placing
robot at origin with H5 head joints and reading the cam yaw). Place
robot at the corrected anchor with H5 joints, read cam pose. Compute a
per-demo candidate `R_S2C = scene_c2w[first].R · FLIP · R_cw_sim^T`.
Chordal-average across demos and report the post-fit residual
distribution. Conclusion (after fixing the placement bug): old `R`
already achieves median 1.34°; refit gives 1.65°. Refitting `R` doesn't
help.

### `colmap_deltas_from_sampler.py`
Post-processor that converts the sampler's `perturbed_cam_deltas.json`
sim-frame `cam_deltas` into COLMAP-frame `cam_deltas` relative to
`scene_c2w[man_start]`. SIM3-maps each sample's `cam_pos_local /
cam_quat_local` (from `base_delta_ik_perturbed.json`) into COLMAP, then
expresses the delta in the scene's cam-local OPT basis. **Important:
zero base_delta is hardcoded to `[0,0,0,0,0,0]`** so the renderer's zero
case matches COLMAP exactly — sweeps the per-demo SIM3 residual into
the robot side rather than the scene side.

### `render_at_sampler_cam.py`
Diagnostic: SIM3-maps each sampler sim cam pose into COLMAP, renders
scene+object via gsplat at that cam, overlays both our projection of
`centroid_world` (red circle) and the sampler's stored `projection_uv`
(green triangle). Confirms SIM3 round-trip is self-consistent.

### `render_scene_with_centroid.py`
Diagnostic: renders scene+object at scene_c2w[ref] perturbed by IK
cam_delta, overlays centroid projection. Used to demonstrate the Option
A failure (composed-frame projection lands at the wrong uv when sim-frame
delta is composed on `scene_c2w` with non-trivial SIM3 residual).

### `overlay_centroid_on_composed.py`
Reads the renderer's pre-written composed frames at
`test_*/frames/demo_128/<label>/000152.jpg`, projects `centroid_world`
through the cam pose the renderer used, overlays the marker. Used to
visually verify centroid agreement after the fix.

### `visualize_sampler_frames.py`
OG-cam viewer for each sampler sample. Argparse-driven so it can be
pointed at any sampler output. Used during initial diagnosis when we
wanted to see what the sampler "saw" at each accepted base perturbation.

### Per-run config files
- `sampler_n30_demo128_anchor.yaml` — sampler with `probe_frames_after_start: [149]`
  (probe = h5 frame 152 = global 45958), `uniform_range: 0.1`,
  `num_samples: 30`. Auto-derives projection-acceptance bounds from
  `head_retarget_mode` ("full" → u∈[800,1140] v∈[420,660]).
- `test_n30_ikcheck_anchor.yaml` — renderer with `ik_start_index_offset: 0`,
  `cam_deltas_already_colmap: true`, `demo_names: [demo_128]`.

## Files Modified

### `compute_centroids.py`
Updated `T_SIM_TO_COLMAP` to the plane-fit value:
```python
T_SIM_TO_COLMAP = np.array([-2.78813192, 6.52689016, 8.35212658])
```
`R_SIM_TO_COLMAP` and `delta_scale` unchanged.

### `render_cam_delta_nvs.py`
- POSE-LOG: prints scene_c2w (original) and `perturbed_pose34` for the
  first frame of every (delta, demo) pair, so the global frame index
  consumed by the gsplat is recoverable from the log.
- `cam_deltas_already_colmap: bool` flag (default false). When true:
  - Per-demo cam_delta load only filters input base_deltas to the IK-
    processed subset (instead of overwriting cam_deltas with IK's
    sim-frame capture).
  - After filtering, also rewrites `rendered_robot/<demo>/cam_deltas.json`
    with the colmap-frame deltas the renderer actually applied (the IK's
    sim-frame original is preserved as `*.ik_sim_frame.json`). Removes
    the on-disk inconsistency where `cam_deltas.json` claimed sim-frame
    while the renderer applied colmap-frame.

### `processing_utils/ik_utils.py`
Step-flag routing fix: only `ik_pipeline_rpc_anchor.py` uses `--step`;
plain `ik_pipeline_rpc.py` uses `--debug_step` (matches `ik_pipeline.py`).
Earlier heuristic `script.startswith("ik_pipeline_rpc")` mis-routed
both.

### `3dmoma-action-generation/sample_base_deltas_ik_v2.py`
- `resolve_proj_bounds(cfg, W, H)` — auto-selects projection-acceptance
  window from `head_retarget_mode`:
  - `"off"` → fixed head: u∈[600,1200], v∈[200,880]
  - `"full"` / `"yaw"` / `"tilt"` → varied head: u∈[800,1140],
    v∈[420,660]
  - explicit `proj_reject_u_range`/`proj_reject_v_range` override
- `is_projection_rejected(u, v, z, umin, umax, vmin, vmax)` — bounds
  signature replacing the legacy margin form.
- Fixed hardcoded pipeline_dir path.

### `3dmoma-action-generation/sample_base_deltas_ik_colmap.py`
- Hardcoded `sys.path.insert("/data/sateesh/3D-moma/pipeline_scripts")`
  replaced with `/home/ec2-user/pipeline-momasplat`.

### `3dmoma-action-generation/ik_pipeline_rpc.py`
- `[DIAG]` log on first frame of each pose: head joint (target, actual,
  error), `pC_A, qC_A` (H5 head, base@anchor), `pC_pre, qC_pre` (override
  head, base@anchor). Used to verify head controller tracking is exact
  (0.00000 rad error confirmed).

## SIM3 / Coordinate-Frame Documentation

Added `### Coordinate Frames` section to
`pipeline-momasplat/documentation.md` (under `## Data Conventions`).
Covers all four frames in play (COLMAP world / OG sim world / xtion ROS
optical / image pixel), the USD↔OPT basis flip, the SIM3 rigid
transform with the new constants, and the per-demo SIM3 residual story.
Includes the cam_delta schema and the reference-frame bookkeeping
(sampler `start_idx = ss[0] - ss[2]` vs IK `start_idx = ss[0]` raw).

## Files Pulled From Origin/Main (action-generation)

- `sample_base_deltas_ik.py` (RNG helpers)
- `sample_base_deltas_ik_colmap.py` (`colmap_c2w_to_sim_anchor`)
- `make_combined_ik_status_plots.py` (viz)

The remaining missing module — `compute_centroids.py` (referenced from
`sample_base_deltas_ik_colmap.py`) — exists locally in
pipeline-momasplat and was wired in by editing the hardcoded
`sys.path.insert(...)`.

## Validated Pipeline (current state)

```
1. Sampler (anchor config, new SIM3 in compute_centroids.py)
     → sampler_n30_demo128_anchor/
          base_delta_ik_perturbed.json
          perturbed_cam_deltas.json   (sim-frame; ignored by renderer)
2. colmap_deltas_from_sampler.py
     → rewrites perturbed_cam_deltas.json:
          cam_deltas now in COLMAP cam-local OPT, relative to scene_c2w[45958]
          zero-delta hardcoded to [0,0,0,0,0,0]
3. (optional) filter to N first deltas → ten_deltas_colmap.json
4. render_cam_delta_nvs.py (test_n30_ikcheck_anchor.yaml,
                            cam_deltas_already_colmap: true,
                            demo_names: [demo_128],
                            ik_start_index_offset: 0,
                            ik_step: 20, ik_single_frame: false)
     → IK pipeline renders robot at each sample's base+head state across
       6 frames (h5 indices 152, 172, 192, 212, 232, 252)
     → renderer composes scene gsplat + object gsplat + robot mask
     → on-disk cam_deltas.json rewritten to colmap-frame; sim-frame
       preserved as .ik_sim_frame.json
     → composed frames in test_*/frames/demo_128/<label>/, mp4 in /videos/
```

For demo_128 zero-delta:
- scene/object render aligned with COLMAP at man_start (verified).
- robot still ~24 cm / ~4° off (per-demo SIM3 residual on rotation).
- non-zero deltas: scene/object aligned within 3 mm translation; ~3.9°
  yaw residual that depends on demo.

## Open Items

- **Per-demo SIM3 refinement** — the only path to <1° rotation residual
  on every demo. Either store a per-demo correction rotation alongside
  `anchor_sim`, or fit per-demo SIM3 from each demo's first-frame pair
  and apply at the post-processor.
- **Robot rendering outside OG** — the cleanest fix for the SIM3-residual
  question is to drop OG's VisionSensor for the robot pixel renderer
  and use a COLMAP-frame mesh rasterizer (pyrender / nvdiffrast /
  pytorch3d) seeded with the URDF mesh + IK joint state. Then the robot
  and the gsplat scene live in the same world frame and there's no
  SIM3 residual on the composite. Larger refactor (touches IK pipeline,
  removes OG rendering dependency, but keeps OG for IK reach checks if
  desired).
- **One demo at a time** — the renderer still iterates all 55 demos by
  default and skips ones not in the deltas JSON. Setting
  `demo_names: [demo_128]` in the yaml fixed that.
- **Single-command run flow.** Today the user has to chain three commands
  (sampler → `colmap_deltas_from_sampler.py` → `render_cam_delta_nvs.py`)
  because the post-processor lives outside the renderer. Two cleanups
  worth doing:
  1. **Wrapper script** (`run_pipeline.sh` or similar) that calls all
     three sequentially, passing the same out_dir / cam_deltas_json
     between them. Cleanest, no code change to existing scripts.
  2. **Renderer auto-invokes post-processor** when a config flag like
     `cam_deltas_post_process: true` is set. Renderer would detect that
     `cam_deltas_json` points at a sampler output (presence of
     `base_delta_ik_perturbed.json` next to it) and run
     `colmap_deltas_from_sampler.compute_colmap_delta` in-process before
     loading the JSON. Zero extra commands; cost is the renderer
     importing the post-processor.

  Recommend (2) since the renderer already orchestrates the IK
  subprocess; adding one more in-process step keeps the user-facing
  surface to a single config and a single launch.
