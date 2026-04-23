# Session Summary: Sampler ↔ IK-Pipeline cam_delta Discrepancy and SIM3 Residual Fix

## Goal
Diagnose why the renderer's composed scene+object+robot frames didn't
match the sampler's perceived object position — i.e., `centroid_world`
projected onto the rendered image wasn't landing where the sampler's
stored `projection_uv` said it should. Track the issue to its root and
commit a fix that makes the per-demo pipeline self-consistent.

## Context of Pre-Existing Code Paths

Three code paths interact:

1. **Sampler** (`3dmoma-action-generation/sample_base_deltas_ik_perturbed_cam_deltas.py`)
   Generates per-sample `(base_delta, cam_delta, head_joints, cam_pos_local, cam_quat_local, projection_uv)` tuples, all computed in the OG **sim** world. `cam_delta` is
   `_cam_delta_opt(pC0_sim, qC0_sim, pC_i_sim, qC_i_sim)` — a 6-element
   `[tx, ty, tz, rx, ry, rz]` in cam-local OPT basis relative to
   `(pC0_sim, qC0_sim)`, captured at base@anchor with H5 head.

2. **IK pipeline** (`ik_pipeline_rpc.py`)
   Runs each sample in OG: places robot at anchor, sets H5 joints at
   `gen_start_idx`, captures `pC_A, qC_A`, applies head override, moves base
   to anchor+delta, captures `pc_B, qc_B`, emits its own cam_delta in sim
   cam-local OPT basis. Renders the robot mask/rgb/depth per frame.

3. **Renderer** (`render_cam_delta_nvs.py`)
   Applies cam_delta via `apply_cam_delta(scene_c2w[frame], delta,
   delta_scale)` — treats the delta as cam-local OPT, multiplies
   translation by `delta_scale`, post-multiplies rotation onto scene_c2w
   rotation. Composes scene (gsplat) + object (gsplat) + robot (IK mesh).

## Root Cause

The cam_delta carries relative offsets in **cam-local OPT basis** of
its "before" state. Applying it via `apply_cam_delta(scene_c2w[F], ...)`
gives the expected cam pose **only if** the rotational state of
`scene_c2w[F]` equals the sim cam state at which the delta was captured.
Two things broke that assumption:

1. **Reference-frame mismatch (fixed earlier in-session).** The sampler
   was probing h5 frame 53 (`probe_frames_after_start: [50]`, start_idx =
   `ss[0] - ss[2] = 3`), but the IK pipeline's `gen_start_idx = 252`
   (`start_idx = ss[0] = 152, offset = 100`). We re-pointed both to h5
   frame 152 (= man_start, global 45958):
   - sampler: `probe_frames_after_start: [149]` → 3 + 149 = 152
   - IK: `ik_start_index_offset: 0` → 152 + 0 = 152

2. **Per-demo SIM3 residual (root cause).** Even at matching frames,
   `SIM3(pC_A_sim) ≠ scene_c2w[45958]` for demo_128 — measured drift of
   **~24 cm translation, 3.88° rotation**. The hardcoded SIM3 in
   `compute_centroids.py:55-61` was fit once on demo_21's first frame
   and does not hold globally per-demo. Composing `apply_cam_delta` on
   top of `scene_c2w[45958]` stacks this residual onto the rotational
   part of the delta and produces a cam pose that isn't what the sampler
   captured. Projected centroid lands at wrong uv.

## Diagnostic Work

- **[DIAG] log added to `ik_pipeline_rpc.py`** on the first frame of
  each pose: logs h1/h2 (target, actual, error), `pC_A, qC_A` (H5 head),
  `pC_pre, qC_pre` (post-override head, pre-base-move). Head controller
  tracking was confirmed perfect (error = 0.00000 rad across all poses).

- **SIM3 consistency check** in `render_at_sampler_cam.py`: for every
  sample, converted `cam_pos_local/cam_quat_local` (sim) into COLMAP via
  SIM3, projected `centroid_world`. Got uv within 2 px of the sampler's
  stored `projection_uv` for all 30 samples (reachable + rejected) —
  confirms SIM3 is **self-consistent** (round-trip) but not
  demo-invariant.

- **Option A (scene_c2w + IK cam_delta) test**: set sampler probe frame
  = IK gen_start_idx = man_start. Ran overlay script on composed frames.
  Centroid still landed ~24 cm / 3.9° off, confirming per-demo SIM3
  residual is the remaining source of error.

## Fix — Option B as Delta

Stop composing a sim-frame delta on top of `scene_c2w[F]` and instead
have the sampler emit deltas **already expressed in COLMAP frame**,
relative to `scene_c2w[man_start]`:

```
cam_colmap = SIM3(cam_sim)
delta_t_m   = (R_scene^T · (cam_pos_colmap - t_scene)) / delta_scale
R_delta_opt = R_scene^T · R_cw_colmap_OPT
delta_r_deg = Rotation.from_matrix(R_delta_opt).as_euler('xyz', degrees=True)
cam_delta   = [delta_t_m..., delta_r_deg...]
```

Renderer's existing `apply_cam_delta` line (`t_new = t_wc + R_wc @
(delta[:3] * scale)`) reconstructs `cam_colmap` exactly — no SIM3 at
render time, no per-demo residual accumulating. Translations stay
metric (meters) so the `* delta_scale` multiplier keeps working; the
6-element schema is unchanged.

The origin (`base_delta = [0,0,0,0]`) gets a non-zero correction delta
equal to `scene_c2w[ref]^-1 · SIM3(pC0_anchor_sim)`, where
`pC0_anchor_sim = R_yaw(anchor.yaw) · first_cam_pos_local +
anchor_pos` (sampler only stores first_cam_pos_local at base@origin, so
we apply the anchor rotation post-hoc).

## Files Created

### `colmap_deltas_from_sampler.py`
Standalone post-processor. Reads sampler's
`base_delta_ik_perturbed.json` + `perturbed_cam_deltas.json` +
`scene_poses_interpolated.npz`, rewrites `perturbed_cam_deltas.json`
in place (with `.sim_backup.json` copy) so that each `cam_delta` is
computed in COLMAP cam-local OPT frame relative to
`scene_c2w[man_start]`. Units stay metric.

### `render_at_sampler_cam.py`
SIM3-converts sampler's per-sample sim cam pose into COLMAP frame,
renders scene gsplat + object gsplat at that cam pose, overlays
`centroid_world` projection (red circle) and sampler's stored
`projection_uv` (green triangle). Serves as the ground-truth "sampler
Option B" viewer.

### `render_scene_with_centroid.py`
Renders scene-only gsplat at scene_c2w[man_start] perturbed by a
cam_delta, overlays projected centroid. Useful for inspecting Option A
behavior without object compositing.

### `overlay_centroid_on_composed.py`
Reads the renderer's pre-written composed JPGs at
`test_n30_ikcheck_anchor/frames/demo_128/<label>/000152.jpg`, reads
cam_deltas from the post-processed sampler JSON, overlays
`centroid_world` projection on each composed image.

### `visualize_sampler_frames.py`
OG-cam viewer: replays each sample's base_pose + head_joints on the
live OG RPC session (port 5556), captures `cam.get_obs()`, overlays
centroid projection. Needed `--base_json` / `--cam_json` /
`--out_dir` flags so it can be aimed at different sampler runs.

### `sampler_n30_demo128_anchor.yaml`
Sampler config for the anchor-aligned test: 30 base perturbations
around demo_128, probe frame = h5 frame 152, num_samples=30.

### `test_n30_ikcheck_anchor.yaml`
Renderer config for the Option B check: `ik_start_index_offset: 0`
(gen_start_idx = 152 = global 45958), `ik_single_frame: true`,
`cam_deltas_already_colmap: true` (so renderer preserves the
post-processor's colmap-frame deltas instead of overwriting with IK's
sim-frame values).

## Files Modified

### `render_cam_delta_nvs.py`
- Added POSE-LOG (first-frame + per-frame t_orig/t_pert/dt) for every
  delta, so composed-frame global frame indices are recoverable from
  the log without re-deriving `robot_offset`.
- Added `cam_deltas_already_colmap: bool` config flag. When true, the
  per-demo load at line 588+ only **filters** base_deltas to the
  IK-processed subset instead of overwriting cam_deltas.

### `processing_utils/ik_utils.py`
- Fixed step-flag routing: only `ik_pipeline_rpc_anchor.py` uses
  `--step`; `ik_pipeline.py` and `ik_pipeline_rpc.py` use
  `--debug_step`. Earlier heuristic `script.startswith("ik_pipeline_rpc")`
  wrongly applied `--step` to plain `ik_pipeline_rpc.py`.

### `3dmoma-action-generation/ik_pipeline_rpc.py` (uncommitted — in a
different repo)
- Added `[DIAG]` log on each pose's first frame: head joint
  (target, actual, error) + `pC_A, qC_A, pC_pre, qC_pre`. Made head
  tracking verifiable without re-instrumenting.

### `3dmoma-action-generation/sample_base_deltas_ik_v2.py`
- New `resolve_proj_bounds(cfg, W, H)` helper. Acceptance window for
  centroid projection is auto-derived from `head_retarget_mode`:
  - `"full"` / `"yaw"` / `"tilt"` → varied head → `u∈[800,1140],
    v∈[420,660]` (tight; retarget should center the centroid)
  - `"off"` → fixed head → `u∈[600,1200], v∈[200,880]`
  - Explicit `proj_reject_u_range`/`proj_reject_v_range` override.
  - Legacy `proj_reject_u_margin/*_top/*_bottom` still honored as
    final fallback.
- `is_projection_rejected(u, v, z, umin, umax, vmin, vmax)` replaced
  the margin-based signature.

### `3dmoma-action-generation/sample_base_deltas_ik_colmap.py` (pulled
from origin/main + one edit)
- Hardcoded `sys.path.insert(0, "/data/sateesh/3D-moma/pipeline_scripts")`
  replaced with `/home/ec2-user/pipeline-momasplat` so
  `compute_centroids` resolves on this machine.

### `3dmoma-action-generation/sample_base_deltas_ik_v2.py`
- Same pipeline_dir hardcoding at line 266 replaced with the
  pipeline-momasplat path.

### Files pulled from origin/main (were missing locally)
- `sample_base_deltas_ik.py` (RNG helpers: gaussian/uniform/mixture)
- `sample_base_deltas_ik_colmap.py` (`colmap_c2w_to_sim_anchor`, etc.)
- `make_combined_ik_status_plots.py` (viz helper)

## Key Constants (from `compute_centroids.py:55-61`)

Fixed SIM3 mapping sim → COLMAP, calibrated once on demo_21's first
frame:

```python
R_SIM_TO_COLMAP = [[ 0.25604732,  0.96658476,  0.02269505],
                   [ 0.29472547, -0.05537003, -0.95386098],
                   [-0.92080067,  0.25098735, -0.29913949]]
T_SIM_TO_COLMAP = [-2.74985498, 4.91813076, 7.84760498]
FLIP            = diag(1, -1, -1)     # USD → OPT cam-local basis
delta_scale     = 6.934               # sim-meters → COLMAP units
```

## Pipeline After Fix

```
1. Sampler (anchor config)
     → sampler_n30_demo128_anchor/
          base_delta_ik_perturbed.json  (samples[] + first_cam_pos_local etc.)
          perturbed_cam_deltas.json     (sim-frame cam_deltas; ignored)
2. colmap_deltas_from_sampler.py
     → rewrites perturbed_cam_deltas.json:
          cam_deltas now in COLMAP cam-local OPT, relative to scene_c2w[45958]
          zero-delta entry includes SIM3 residual correction
3. render_cam_delta_nvs.py (test_n30_ikcheck_anchor.yaml,
                            cam_deltas_already_colmap: true)
     → IK pipeline renders robot masks/depths per sample
     → renderer reads colmap-frame cam_deltas from input JSON
        (only filters by IK success, does NOT overwrite)
     → composed scene+object+robot frames in test_n30_ikcheck_anchor/
```

## Verification

`overlay_centroid_on_composed.py` run on the Option B composed frames
confirms projection agreement with the sampler's stored
`projection_uv` to within 1 px for retarget-active (non-zero) samples:

| delta | overlay uv | sampler projection_uv |
|---|---|---|
| `0.1854_0.1615_0_0.3084` | (955, 540) | (955.03, 540.65) |
| `0.063_0.2471_0_0.5915`  | (963, 569) | (962.44, 569.83) |
| `0.2948_-0.007_0_0.0985` | (958, 539) | (958.34, 540.18) |
| `0.2278_0.3548_0_0.7027` | (961, 539) | (960.50, 540.03) |

The zero-delta render projects centroid at (759, 1059) which is
physically correct — origin cam uses H5 head joints (no retarget), so
centroid is not at image center.

## Open Items / Followups

- The fix runs at the post-processor level. Cleanest follow-up is to
  move the COLMAP-frame delta computation into the sampler itself
  (`sample_base_deltas_ik_perturbed_cam_deltas.py`) so the JSON it
  writes is already renderer-ready and the post-processor step
  disappears.
- Per-demo SIM3 residual is still present in the underlying hardcoded
  calibration. If we ever stop going through the sampler's
  `cam_pos_local`, we'd need per-demo SIM3 fits. The sampler's
  `anchor_utils.pose_residual` check (currently stubbed out because
  the module was missing — now pulled) would warn when per-demo
  residual exceeds the threshold.
- `cam_deltas_already_colmap` is off by default (backwards-compat).
  Configs that want Option B must set it explicitly alongside the
  post-processor step.
- `head_retarget_mode`-driven projection bounds auto-selection is in
  `sample_base_deltas_ik_v2.resolve_proj_bounds`. Any future custom
  retarget mode name will need to be added to the varied-head branch
  or have explicit bounds in its yaml.
