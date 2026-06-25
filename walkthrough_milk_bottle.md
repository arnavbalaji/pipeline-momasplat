# Walkthrough — milk-bottle task (reconstruction + generation)

End-to-end run of the pipeline on one task, covering both halves: **reconstruction** (build
the scene and object in 3D) and **generation** (re-render the robot from new IK-valid
poses to produce augmented training rollouts). Per-script reference: [documentation.md](documentation.md).

We don't train on the raw demos directly. We reconstruct the scene and object once, then
re-render the task from new robot/camera poses — each re-render is a fresh rollout. Here we
make 4 augmented rollouts per manipulation demo.

This example uses a **12-demo** set (numbered sequentially, manipulation first):

- **man demos** (`demo_0–7`) → object views + EE/base trajectory → **object** splat + the rollouts we augment
- **nav demos** (`demo_8–11`) → wide camera coverage → static **scene** splat (`demo_11` is the primary `nav_demo` used by the scene/object configs)

Paths are placeholders — point them wherever your data lives:
`RAW=/path/to/milk_bottle_raw` (raw demos), `OUT=/path/to/milk_bottle_processed` (outputs).

Sample dataset (codebase-ready: raw demos + `metadata.json`/`meta.json`/`skip_demos.json` +
a validated **`start_clicks.json`** so you can skip GSAM — see the Step 1 shortcut):
[Google Drive](https://drive.google.com/open?id=1GNeGMr6pSq5vN5RTdZ2vPSdjoW9dlW6c).
Example configs for every step below: [example_configs/milk_bottle/](example_configs/milk_bottle/) (edit the `/path/to/...` placeholders).

## Environments

Render + IK env: [installation_instructions/conda_env.md](installation_instructions/conda_env.md)
(merged `gsplat_wg_og` = gsplat + OmniGibson). COLMAP env:
[installation_instructions/conda_env_colmap.md](installation_instructions/conda_env_colmap.md).
Segmentation (`gsam2`/`sam2`) and VGGT (`fastvggt`) have their own docs too.

| Stage | Env | Install |
|---|---|---|
| COLMAP (Step 2) | `colmap-env` | [conda_env_colmap.md](installation_instructions/conda_env_colmap.md) |
| Segmentation (Step 1) | `gsam2`, `sam2` | [conda_env_segmentation.md](installation_instructions/conda_env_segmentation.md) |
| VGGT (Step 3) | `fastvggt` | [conda_env_vggt.md](installation_instructions/conda_env_vggt.md) |
| Splat render (Steps 2–5) | `gsplat_wg_og` | [conda_env.md](installation_instructions/conda_env.md) |
| OmniGibson IK (Step 5) | `gsplat_wg_og` | [conda_env.md](installation_instructions/conda_env.md) |

---

# Reconstruction

## Step 0 — Data prep
Raw `demo_*.h5` → per-demo videos, frames, `merged.mp4`, and frame-index JSONs. For the
expected HDF5 schema see [data_format.md](data_format.md).
```bash
bash data/generate_initial_video_parallel.sh "$RAW" "$OUT"
```
Out: `videos/`, `merged.mp4`, `il_frames_padded/`, `start_end_frames.json`,
`global_start_end_frames.json`, `original_il_data/`, `processed_il_data/`. You also supply a
`metadata.json` marking the nav/man split — `{"man":[demo_0..7], "nav":[demo_8..11]}` — next to
the data (the Drive trial set includes one); it is an input, not produced by this step.

## Step 1 — Segmentation
This step produces a per-frame **mask of the milk bottle** in every demo. Two later steps need
these masks: Step 3 uses them to cut the bottle out and reconstruct it on its own, and Step 2
uses them to know which pixels are the moving bottle/robot so the static scene ignores them.

Masking runs in two stages (one command drives both):
1. **Detect** — find the bottle in the first frame of each demo, from the text prompt
   `class_name: "milk bottle"`. The detected box is saved to `start_clicks.json`.
2. **Track** — SAM2 follows that detection through the rest of the clip, writing one mask per frame.

```bash
python run_segmentation_parallel.py --config example_configs/milk_bottle/segmentation_milk.yaml
```
Outputs: per-frame object masks in `il_frames_padded/demo_*/masks_0/` and the scene's transient
masks in `{scene_colmap}/scene_masks/`. After detection there's a manual gate where you confirm
the first-frame box looks right before SAM2 tracks it through the clip.

### The detector
Detection is done by `grounded_sam2_local_multiclass.py` (included in this repo). It runs
GroundingDINO + SAM2 **locally** — no cloud service, no API key — and locates your Grounded-SAM-2
install automatically. Point the segmentation config at it:
```yaml
env:
  gsam_script: /path/to/pipeline-momasplat/grounded_sam2_local_multiclass.py
```
This needs the Grounded-SAM-2 repo cloned (its Python packages + model checkpoints); setup is in
[installation_instructions/conda_env_segmentation.md](installation_instructions/conda_env_segmentation.md).

### Shortcut: reuse the provided labels (skip detection)
Detection plus the manual gate is the fiddly part. To skip it entirely, the Drive bundle ships a
ready-made, verified `start_clicks.json` (the bottle's location in each demo). Drop it in and tell
the pipeline detection is already done:
```bash
cp start_clicks.json "$OUT"/il_frames_padded/start_clicks.json   # from the Drive bundle
# then in the segmentation config set:  params.skip: "gsam"
```
With `skip: "gsam"` the pipeline goes straight to SAM2 tracking using these labels — no
GroundingDINO and no manual clicking.

### Fixing a wrong GSAM mask

If GSAM mis-detects on some demos (wrong box → wrong SAM2 mask), correct just those demos:

1. **Re-click** the start points with `bbox_editor_app.py` (Flask app, live SAM2 preview;
   loads `start_clicks.json`, shows GSAM's box as reference, writes only the demos you edit):
   ```bash
   python bbox_editor_app.py --data_dir "$OUT"/il_frames_padded \
     --clicks_json "$OUT"/il_frames_padded/start_clicks.json \
     --output_clicks_json "$OUT"/il_frames_padded/start_clicks_edited.json \
     --sam2_ckpt /path/to/Grounded-SAM-2/checkpoints/sam2.1_hiera_large.pt --port 7860
   ```
2. **Re-propagate** just the corrected demos: make a clicks JSON with only those demos, then
   ```bash
   python notebooks/run_sam_video_parallel.py --root_dir "$OUT"/il_frames_padded \
     --clicks_json <subset>.json --num_objects 1 --gpu_ids 0 --overwrite   # point-prompt; others skipped
   ```
3. **Rebuild** masked_rgb + merged_demos: re-run segmentation with `params.skip: "gsam sam2"`
   **and** `params.overwrite_sam2: true` (re-merges from the fixed masks without re-propagating
   everything — without `overwrite_sam2` the postprocess skips existing files).
4. **Verify**: `python segmentation_utils/sam2_sanity_check.py --root_dir "$OUT"/il_frames_padded
   --num_objects 1 --global_start_end_json "$OUT"/global_start_end_frames.json
   --out_dir "$OUT"/sam2_sanity_check --colmap_path scene_colmap` → per-demo collage GIFs.

## Step 2 — Scene reconstruction
COLMAP over `merged.mp4` → wild-gaussians splat → interpolated camera poses. Nav demos give
the wide baseline COLMAP needs; scene masks keep the robot/bottle out of the static model.
```bash
# config: input_dir, nav_demo, method: wild-gaussians
python run_scene_gsplat_with_gsam.py --config example_configs/milk_bottle/scene_milk.yaml
```
Out: `scene_colmap/colmap/`, `scene_colmap/scene_poses_interpolated.npz`, and the training dir
`gsplat_scene/` (nerfbaselines writes `checkpoint-*` inside it).
Check: `render_scene_train_set.py --colmap_dir … --checkpoint … --out_dir … --orbit_frames 30 --skip_train`.

## Step 3 — Object reconstruction
Reconstruct the bottle as its own splat, Sim3-aligned into the scene frame, with a per-frame
object pose track. Manipulation frames see the bottle from many angles. Sub-stages via
`skip`: `filter | vggt | sim3 | gsplat` (cropping is gated by `center_crop`, not `skip`;
interpolation always runs after gsplat).
```bash
# config: object_index, iou_threshold, nav_demo (excluded), skip
python run_object_gsplat.py --config example_configs/milk_bottle/object_milk_idx0.yaml
```
Runs in two envs (set in the config): `env.conda_env` (`gsplat_wg_og`) for crop/gsplat/interp
and `env.filter_env` (`fastvggt`) for the filter; VGGT/Sim3 run in `fastvggt`. Honors
`skip_demos.json`.
Out: `object_gsplat_results_*/ckpts/ckpt_*.pt`, `filtered_obj_0_*/obj_poses_interpolated_smooth.npz`.
Check: `render_object_train_set.py --ckpt … --data_dir … --out_dir … --turntable --orbit_360 --white_bg`
(the orbit axis is auto-computed from the training cameras — there's no CLI override).

## Step 4 — Verify composite (optional)
Render scene + object along the original path to confirm the bottle's scale/placement before
the expensive generation step.
```bash
CUDA_HOME=/usr/local/cuda-12.4 PATH=/usr/local/cuda-12.4/bin:$PATH \
  conda run --no-capture-output -n gsplat_wg_og python test_composed_novel_view_synthesis.py \
    --config example_configs/milk_bottle/composed_nvs_milk.yaml --demo_names demo_0 demo_1
```

---

# Generation

`render_cam_delta_nvs.py` with the unified IK variant runs the whole loop per manipulation
demo:

1. **Sample** new robot base + camera deltas around the original pose (object fixed, robot
   views it from new spots), drawing until `num_samples` valid ones are accepted.
2. **IK-validate** each candidate in OmniGibson — is the same grasp reachable from that base,
   and is the object still in frame? Unreachable / out-of-frame samples are dropped (and redrawn).
3. **Render** scene + object + robot at each accepted pose.
4. **Rebase** the recorded EE poses and actions into the new base frame and **write an HDF5
   rollout** per accepted sample.

Only manipulation demos become rollouts (they carry the object pose chain); nav demos are
excluded from `demo_names`.

### Key config fields

```yaml
# from reconstruction:
scene_checkpoint / scene_colmap_dir / scene_poses
object_sources: [{object_ckpt, object_data_dir, object_poses}, ...]   # one entry per object model
start_stop_json: $OUT/global_start_end_frames.json
sim3_json:       $OUT/sim3.json      # REQUIRED (run aborts if missing)

# what to generate:
demo_names:  ["demo_1","demo_2","demo_3","demo_4","demo_5","demo_6"]   # manipulation demos (demo_0/7 dropped via skip_demos)
num_samples: 4                                        # augmented rollouts per demo
seed:        0
delta_scale: 6.934                                    # scene-specific; from sim3.json
depth_scale: 6.934

# sampler / rejection:
uniform_range: 0.6        # base (dx,dy) spread
yaw_clip_deg:  30.0
base_yaw_perturb_deg: 10.0
centroid_perturb_m:   0.1
min_cam_centroid_xy:  0.2
proj_reject_u_range / proj_reject_v_range   # keep object inside frame

# robot / IK:
render_robot:      true
ik_variant:        unified     # in-process OmniGibson (no RPC server)
ik_unified_config: <this file>  # set to the config's own path (unified IK re-reads it)
ik_conda_env:      gsplat_wg_og  # merged env includes OmniGibson, so IK runs here too
cam_offset_json:   $OUT/cam_offsets/cam_offset.json
ik_overwrite:      false

# output:
save_h5:     true
out_dir:     /path/to/local/milk_bottle_data_gen_phase0    # local scratch
efs_out_dir: /path/to/shared/milk_bottle_data_gen_phase0   # optional shared/NFS mirror; resume reads from here
```

### Run

```bash
CUDA_HOME=/usr/local/cuda-12.4 PATH=/usr/local/cuda-12.4/bin:$PATH \
  conda run --no-capture-output -n gsplat_wg_og python render_cam_delta_nvs.py \
    --config example_configs/milk_bottle/generation_config_milk_phase0.yaml \
    --save_h5 --source_h5_dir $OUT/original_il_data
```

### Output

Written to `out_dir`; on completion the whole run is copied to `efs_out_dir` and the local
`out_dir` is removed (so `efs_out_dir` is the final home, not just a mirror).

- `h5_saved/demo_<demo>_pose_<dx_dy_dz_yaw>.h5` — the augmented rollouts: rebased
  `obs/{left,right,tiago_head_image,…}`, `actions`, and `actions_original` (the latter only
  when the base yaw changed). **This is the training data.**
- `videos/<demo>/<demo>_<dx_dy_dz_yaw>*.mp4` — re-rendered scene+object+robot clips
- `cam_deltas/<demo>/cam_deltas.npy` + robot renderings (`rendered_robot/<demo>/…`) from the IK step

### Scaling up

Run more **phases** — same assets, different `seed` / `num_samples` / `object_sources`
variant — each into its own fresh `out_dir`, then pool all `h5_saved/`.

Notes: always `conda run --no-capture-output` (else output is buffered); never reuse an
`out_dir`; with `ik_overwrite: false` a rerun resumes from `efs_out_dir` instead of
re-rendering finished demos.
