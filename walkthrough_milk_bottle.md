# Walkthrough — milk-bottle task, 4 nav + 4 manipulation demos

A concrete, end-to-end run of the pipeline on a single task: the robot picking up a
**milk bottle** off a counter. The point of this doc is to show *what each stage does
and why*, using a small, realistic demo set so you can follow the data as it flows
through. For the full per-script reference (every flag, every variant) see
[documentation.md](documentation.md); this is the narrated happy path.

---

## The mental model

We never train a policy directly on the 8 raw teleop demos. Instead we **reconstruct the
scene and the object in 3D**, then **re-render** the robot doing the task from many new
camera/base positions. Each re-render is a brand-new, physically-consistent imitation-
learning rollout. So a handful of demos can become a much larger augmented set — in this
walkthrough we keep it small and generate **4 augmented rollouts per manipulation demo**
(4 man demos → up to 16 new rollouts).

To do that we split the recorded demos by what they're good for:

| Role | What the robot is doing | What we extract from it |
|---|---|---|
| **Navigation (nav) demos** | Driving around the room, table in view | Wide-baseline camera coverage of the **static scene** → COLMAP + scene Gaussian Splat |
| **Manipulation (man) demos** | Approaching and grasping the milk bottle | Many viewpoints of the **moving object** → object Gaussian Splat, plus the EE/base trajectory we'll re-render |

Both kinds of demos contribute frames to the one shared COLMAP reconstruction (more views
= a better scene), but the **scene** model leans on the nav demos for coverage and the
**object** model is built from the man demos where the bottle is actually handled.

### Our demo roster

We collected 8 teleop demos as raw HDF5 files. After data prep they are named:

```
demo_0, demo_1, demo_2, demo_3   ← nav   (robot drives around, bottle sits on the counter)
demo_4, demo_5, demo_6, demo_7   ← man   (robot drives up to the bottle and picks it up)
```

We'll carry these names through every step below.

Working dirs used in the commands (adjust to your machine):

```
RAW=/mnt/efs/milk_bottle_raw            # 8 raw demo_*.h5 files
OUT=/mnt/efs/milk_bottle_processed      # everything we generate
```

### Environments & installation

Conda lives at `/home/ec2-user/miniconda3`, CUDA at `/usr/local/cuda-12.4`. Each stage runs
in its own conda env. **Install the rendering + IK env from
[installation_instructions/conda_env.md](installation_instructions/conda_env.md)** — that
doc builds the merged `gsplat_wg_og` env (gsplat/WildGaussians **and** OmniGibson/IsaacSim
in one Python 3.10 env), which covers both the Gaussian-Splat rendering stages and the
OmniGibson IK stage. The COLMAP env has its own doc
([installation_instructions/conda_env_colmap.md](installation_instructions/conda_env_colmap.md));
the segmentation and VGGT envs are set up separately.

| Stage | Env | Used in | Install |
|---|---|---|---|
| COLMAP reconstruction | `colmap-env` | Step 2 | **[installation_instructions/conda_env_colmap.md](installation_instructions/conda_env_colmap.md)** |
| Segmentation (GSAM / SAM2) | `gsam2`, `sam2` | Step 1 | set up separately (Grounded-SAM + SAM2) |
| Object structure (VGGT) | `fastvggt` | Step 3 | set up separately (FastVGGT repo) |
| Scene / object splat render | `gsplat_wg` *(or merged `gsplat_wg_og`)* | Steps 2–5 | **[installation_instructions/conda_env.md](installation_instructions/conda_env.md)** |
| OmniGibson IK | `behavior` *(or merged `gsplat_wg_og`)* | Step 5 | **[installation_instructions/conda_env.md](installation_instructions/conda_env.md)** (bundles OmniGibson) |

> The merged `gsplat_wg_og` env can stand in for both `gsplat_wg` and `behavior`, so a
> single install from `conda_env.md` is enough to run Steps 2–5. When using it, export the
> `LD_LIBRARY_PATH` / `CUSPARSELT_LIB` vars shown in that doc's "Running scripts" section.

---

## Step 0 — Data prep: raw HDF5 → frames, videos, and a merged clip

**What we're doing.** Turn the 8 raw `demo_*.h5` teleop files into the on-disk layout the
rest of the pipeline expects: per-demo videos, extracted RGB frames, a single
concatenated `merged.mp4`, and the bookkeeping JSONs that say which global frame range
belongs to which demo.

**Why.** COLMAP and the splatting code work on image folders / a video, not on raw HDF5.
The `*_start_end_frames.json` files are the index that lets every later stage map
"`demo_5`, manipulation phase" back to the exact frames in `merged.mp4`.

```bash
conda activate gsplat_wg
bash data/generate_initial_video_parallel.sh "$RAW" "$OUT"
```

**Output (under `$OUT`).**
- `videos/demo_*.mp4`, `merged.mp4` — per-demo + concatenated clips
- `il_frames_padded/demo_*/` — extracted frames per demo
- `start_end_frames.json` (per-demo local indices) and
  `global_start_end_frames.json` (each demo's `[man_start, man_end, nav_end, end_exclusive]`
  inside `merged.mp4`)
- `original_il_data/` and `processed_il_data/` — the source HDF5 actions/obs we'll later
  rebase into augmented rollouts

**Mark which demos are nav vs man.** Record the split so the scene/object configs can read
it (`nav_demo:` in the scene/object YAMLs, and `metadata.json`'s `{"nav": [...], "man": [...]}`):

```
nav: [demo_0, demo_1, demo_2, demo_3]
man: [demo_4, demo_5, demo_6, demo_7]
```

---

## Step 1 — Segmentation: find the milk bottle (and the static background)

**What we're doing.** Produce two kinds of masks: (a) a **milk-bottle mask** in every
manipulation frame, and (b) **scene masks** that mark transient/dynamic pixels (the robot,
the moving bottle, hands) so the static-scene reconstruction can ignore them.

**Why.** The object splat must train on *only* the bottle, so we crop everything else out
using the object mask. The scene splat must train on *only* the static room, so we tell it
which pixels are transient. GSAM turns the text prompt `"milk bottle"` into an initial box;
SAM2 propagates that mask through the video.

```bash
# configs/segmentation_milk.yaml:
#   data.input_dir: /mnt/efs/milk_bottle_processed
#   data.class_name: "milk bottle"
#   data.num_objects: 1
python run_segmentation_parallel.py --config configs/segmentation_milk.yaml
```

**Output.** Per-demo object masks in `il_frames_padded/demo_*/masks_0/`, and scene masks
under `{scene_colmap}/scene_masks/`. (There is a manual click-verification gate so you can
fix any frame where GSAM grabbed the wrong object before SAM2 propagates it.)

---

## Step 2 — Scene reconstruction: build the static room

**What we're doing.** Run COLMAP over `merged.mp4` to recover camera poses + a sparse
point cloud, then train a **wild-gaussians** splat of the static scene, then densely
**interpolate** a smooth camera trajectory.

**Why.** This is the fixed stage on which we'll later place the object and robot. The four
nav demos give the wide camera baseline COLMAP needs to triangulate the room well; the
scene masks (Step 1) keep the moving robot/bottle from corrupting the static model.
wild-gaussians additionally suppresses transients itself, so scene masks are optional but
recommended here.

```bash
# configs/scene_milk.yaml:
#   data.input_dir: /mnt/efs/milk_bottle_processed
#   data.nav_demo: "demo_0"           # primary nav demo for the COLMAP epic-fields step
#   params.method: "wild-gaussians"
python run_scene_gsplat_with_gsam.py --config configs/scene_milk.yaml
```

**Output.** `scene_colmap/colmap/` (poses + sparse model + `frames/`), a scene checkpoint
(e.g. `gsplat_scene*/checkpoint-70000`), and `scene_poses_interpolated*.npz` (camera-to-world
poses keyed by image name).

**Sanity check.** Render the training views + an orbit video to confirm the room looks right:

```bash
CUDA_HOME=/usr/local/cuda-12.4 conda run -n gsplat_wg \
python render_scene_train_set.py \
  --colmap_dir $OUT/scene_colmap/colmap --checkpoint <scene_ckpt> \
  --images_dir $OUT/scene_colmap/frames --out_dir $OUT/scene_recon_check \
  --orbit_frames 30 --last_n 50 --skip_train
```

---

## Step 3 — Object reconstruction: build the milk bottle

**What we're doing.** Reconstruct the milk bottle as its own Gaussian Splat, expressed in
the **same coordinate frame as the scene**, with a smooth per-frame object pose track.

**Why.** During the manipulation demos the bottle is held and moved, so the manipulation
frames see it from many angles — ideal for building an object model. We isolate the bottle
with the Step-1 masks, optionally run VGGT for structure, then **Sim3-align** the object
reconstruction into the scene's frame so scene + object share one world. The interpolated
**object poses** are what let us composite the bottle at the right place/orientation in
every frame.

The sub-stages are gated by `skip` (`filter | crop | vggt | sim3 | gsplat | interpolation`):
- **filter** — keep manipulation frames whose bottle mask is clean enough (`iou_threshold`)
- **crop** — tight-crop to the masked bottle
- **vggt** — structure estimate from the cropped views
- **sim3** — align the object COLMAP into the scene frame
- **gsplat** — train the object splat
- **interpolation** — smooth object-pose track → `obj_poses_interpolated_smooth.npz`

```bash
# configs/object_milk_idx0.yaml:
#   paths.root_dir: /mnt/efs/milk_bottle_processed
#   params.object_index: 0
#   params.iou_threshold: 0.94
#   params.nav_demo: ["demo_0","demo_1","demo_2","demo_3"]   # excluded from object frames
#   params.skip: ""                                          # run all sub-stages
python run_object_gsplat.py --config configs/object_milk_idx0.yaml
```

**Output.** `object_gsplat_results_*/ckpts/ckpt_*.pt` (object splat),
`filtered_obj_0_*/` (cropped/aligned object data), and inside it
`obj_poses_interpolated_smooth.npz` (object pose per frame, in scene world).

**Sanity check.** Turntable-render the bottle in isolation:

```bash
CUDA_HOME=/usr/local/cuda-12.4 conda run -n gsplat_wg \
python render_object_train_set.py \
  --ckpt <obj_ckpt.pt> --data_dir <filtered_obj_0_dir> --out_dir $OUT/obj_recon_check \
  --orbit_frames 60 --orbit_360 --turntable --white_bg --fps 10
```

> If the bottle spins in place instead of orbiting (common when the training cameras are
> nearly fronto-parallel), pass `--orbit_axis camera_up`.

---

## Step 4 — (optional) Verify the composite before generating data

**What we're doing.** Render scene + object together along the original camera path to
confirm the bottle sits correctly in the room (right scale, right place, no floating).

**Why.** Cheap insurance. If the Sim3 alignment or object poses are off, you want to catch
it here before spending GPU hours generating thousands of rollouts.

```bash
CUDA_HOME=/usr/local/cuda-12.4 conda run -n gsplat_wg \
python test_composed_novel_view_synthesis.py \
  --config configs/composed_nvs_milk.yaml \
  --demo_names demo_4 demo_5
```

`compute_centroids.py` (the object centroid per demo) also runs as part of generation, but
you can run it standalone here if you want to eyeball the centroid overlays first.

---

## Step 5 — Data generation: sample new viewpoints, validate with IK, re-render rollouts

**What we're doing.** This is the payoff. For each **manipulation** demo, we generate
**4 augmented demos** (`num_samples: 4`):
1. **Sample** 4 new robot base positions / camera deltas around the original pose (the
   bottle stays put; the robot views it from new spots).
2. **IK-validate** each candidate in OmniGibson — can the Tiago actually reach the same
   grasp from that base pose? Unreachable / out-of-frame candidates are rejected.
3. **Re-render** scene + object + robot at every accepted viewpoint.
4. **Rebase** the recorded end-effector poses and actions into the new base frame and
   **write a new HDF5 rollout** per accepted sample.

**Why.** Each accepted sample is a fresh, valid demonstration of the same milk-bottle grasp
from a viewpoint we never physically recorded — exactly the augmentation a viewpoint-robust
policy needs. IK validation is what keeps the augmented data physically honest instead of
just pasting pixels.

Only manipulation demos are generated as rollouts — they're the ones with a valid object
pose chain. Here that's `demo_4 … demo_7` (set `demo_names` accordingly; nav demos are
excluded).

```bash
# configs/generation_config_milk_phase0.yaml — key fields:
#   scene_checkpoint / scene_colmap_dir / scene_poses   ← from Step 2
#   object_sources: [{object_ckpt, object_data_dir, object_poses}]  ← from Step 3
#   start_stop_json:  $OUT/global_start_end_frames.json
#   demo_names: ["demo_4","demo_5","demo_6","demo_7"]
#   num_samples: 4                  # 4 augmented demos per original manipulation demo
#   delta_scale / depth_scale       # scene-specific scale (see sim3.json)
#   render_robot: true              # run IK + composite the robot
#   ik_variant: unified             # in-process OmniGibson (no RPC server)
#   ik_conda_env: behavior
#   save_h5: true                   # write augmented rollouts
#   out_dir / efs_out_dir / ik_root_out_dir

CUDA_HOME=/usr/local/cuda-12.4 PATH=/usr/local/cuda-12.4/bin:$PATH \
  /home/ec2-user/miniconda3/bin/conda run --no-capture-output -n gsplat_wg \
  python render_cam_delta_nvs.py \
    --config configs/generation_config_milk_phase0.yaml \
    --save_h5 --source_h5_dir $OUT/original_il_data
```

**Output (under `out_dir` / mirrored to `efs_out_dir`).**
- `videos/demo_*/…delta_I.mp4` — re-rendered rollouts (scene + bottle + robot)
- `h5_saved/demo_*_pose_*.h5` — augmented IL rollouts with rebased
  `obs/{left,right,tiago_head_image,…}`, `actions`, `actions_original`
- `cam_deltas/…` and the robot renderings produced by the IK step

These augmented HDF5 files are the training data. Scale up by running more "phases"
(different seeds / sample budgets / object-source variants) into separate `out_dir`s and
pooling the `h5_saved/` outputs.

> **Always** wrap the generation command in `conda run --no-capture-output` so progress
> streams to the terminal — without it the output is buffered until the process exits.
> And never point a new run at an existing `out_dir`; use a fresh unique directory per
> render so you don't clobber previous results.

---

## Recap

```
8 raw demos
  ├─ 4 nav  (demo_0..3) ──► Step 2: COLMAP + scene splat ─┐
  └─ 4 man  (demo_4..7) ──► Step 1: milk-bottle masks      │
                            Step 3: object splat + poses ──┤
                                                           ▼
                            Step 5: sample → IK-validate → re-render → rebased H5 rollouts
                                                           │
                                  4 augmented rollouts per manipulation demo (16 here)
```

- **Nav demos build the world, man demos build the object and the trajectory.**
- **Reconstruct once, re-render many** — every IK-valid viewpoint is a new training rollout.
- Each stage has a cheap sanity render; use them before the expensive generation step.

---

## Running on your own (custom) data — expected input format

Everything above starts from **one input directory of raw teleop HDF5 demos**. To run the
pipeline on a new task, you only need to produce that directory in the format below; the
rest of the pipeline (Step 0 onward) is task-agnostic.

### Directory layout

```
my_task_raw/
  demo_0.h5
  demo_1.h5
  ...
  demo_N.h5
```

- One `.h5` per recorded demonstration. Files are globbed by name (`demo_*.h5`) and sorted
  naturally, so keep the `demo_<int>.h5` naming.
- A demo can contain **both a navigation phase and a manipulation phase** — the split is
  detected automatically from the action stream (see "Phase segmentation" below). You do
  not pre-cut demos.

### Per-demo HDF5 schema

Each `demo_*.h5` is a flat file with an `obs/` group. `T` = number of timesteps (every
dataset's first axis). The pipeline reads:

| Dataset | Shape | dtype | Required? | Used for |
|---|---|---|---|---|
| `actions` | `(T, 10)` | float64 | **required** | phase segmentation; rebased into augmented rollouts |
| `obs/tiago_head_image` | `(T, 1080, 1920, 3)` | uint8 | **required** | per-frame RGB → videos → COLMAP → splat training. Defines `T`. |
| `obs/left` | `(T, 8)` | float64 | **required** | left end-effector pose (xyz + quat), rebased on base move |
| `obs/right` | `(T, 8)` | float64 | **required** | right end-effector pose |
| `obs/base` | `(T, 3)` | float64 | required for IK | base `(x, y, yaw)` in world; needed by OmniGibson IK / rebase |
| `obs/head_joints` | `(T, 2)` | float64 | required for IK | head pan/tilt; head re-targeting during sampling |
| `obs/torso` | `(T,)` | float64 | required for IK | torso lift |
| `obs/left_arm_joints` / `obs/right_arm_joints` | `(T, 7)` | float64 | required for IK | arm joint states for IK seed |
| `obs/left_gripper_joint` / `obs/right_gripper_joint` | `(T, 2)` | float64 | optional | gripper state |
| `obs/base_velocity` | `(T, 3)` | float64 | optional | recorded; carried through |
| `obs/tiago_head_depth` | `(T, 540, 960, 1)` | int16 | optional | depth compositing if present |
| `dones` | `(T,)` | bool | optional | carried through |
| `rewards` | `(T,)` | int64 | optional | carried through |

> Minimum to get through reconstruction (Steps 0–4): `actions` + `obs/tiago_head_image`.
> To also generate robot-composited rollouts with IK (Step 5) you need the full
> proprioception set (`obs/base`, `obs/left`, `obs/right`, `obs/head_joints`, `obs/torso`,
> `obs/*_arm_joints`). Any extra datasets you store are sliced/copied through untouched.

### Action convention (the 10-D `actions` vector)

Phase segmentation (`data/get_IL_frames_parallel.py::find_manipulation_indices_fast`) reads
specific columns, so these must match:

- **cols 0–2** — navigation base motion. The last frame (≤ manip start) where any of these
  is non-zero becomes `nav_end`.
- **col 3** — base movement magnitude; the **first** frame where `|actions[:,3]| > 1e-3`
  becomes the manipulation start (`idx_start`).
- **last col (9)** — gripper / termination flag; the last frame from `idx_start` where it
  is `0` becomes `idx_end`.

If a demo has no detectable manipulation, it degrades to the last frame. You can override
the nav/man boundary explicitly by setting an `man_start_index` **attribute** on the file
(`f.attrs['man_start_index']`), which takes precedence over the heuristic.

### Classifying demos: nav vs man

Which demos serve as **navigation** (scene coverage) vs **manipulation** (object + rollouts)
is recorded in a `metadata.json` next to the processed data:

```json
{ "nav": ["demo_47", "demo_48", ...], "man": ["demo_0", "demo_1", ...] }
```

Scene configs also accept a `nav_demo:` key (single name or list). For an example, see
`/mnt/efs/man_merged_3viewpoints_processed/metadata.json` (13 nav, 118 man across 3
viewpoints).

### Merged / multi-viewpoint datasets

When you combine several capture sessions (e.g. one per camera viewpoint) into one input
dir, a `meta.json` records where each renamed demo came from:

```json
{ "demo_0": { "source_folder": "/abs/path/view1_processed", "original_demo": "demo_0" } }
```

This is how `man_merged_3viewpoints` is built (view1 = `demo_0–46` man / `demo_47–57` nav,
viewpoint2 = `demo_58–94`, viewpoint3 = `demo_95+`). **Important per-viewpoint rule:** the
object reconstruction (Step 3, VGGT) cannot fit a coherent model across heterogeneous
viewpoints — run **one object config per viewpoint** and list the resulting models under
`object_sources:` in the generation config.

### What the pipeline produces from your input

Running Step 0 (`data/generate_initial_video_parallel.sh my_task_raw OUT`) turns the above
into:

- `OUT/videos/demo_*.mp4`, `OUT/merged.mp4` — frames as video
- `OUT/il_frames_padded/demo_*/` — extracted frames
- `OUT/start_end_frames.json` — per-demo `[idx_start, idx_end, nav_end]` (local indices)
- `OUT/global_start_end_frames.json` — per-demo `[man_start, man_end, nav_end, demo_end]`
  (absolute frame offsets inside `merged.mp4`)
- `OUT/original_il_data/`, `OUT/processed_il_data/` — sliced/preprocessed demos

From there, follow Steps 1–5 exactly as in the milk-bottle walkthrough above, pointing the
scene/object/segmentation/generation configs at `OUT` and your `class_name`.

### Quick self-check before running

```bash
python - <<'PY'
import h5py, glob
need = {"actions","obs/tiago_head_image","obs/left","obs/right",
        "obs/base","obs/head_joints","obs/torso"}
for p in sorted(glob.glob("my_task_raw/*.h5")):
    with h5py.File(p,"r") as f:
        ks=set(); f.visititems(lambda n,o: ks.add(n) if isinstance(o,h5py.Dataset) else None)
        miss = need - ks
        T = f["obs/tiago_head_image"].shape[0] if "obs/tiago_head_image" in f else "?"
        print(p.split("/")[-1], "T=",T, "OK" if not miss else f"MISSING {sorted(miss)}")
PY
```
