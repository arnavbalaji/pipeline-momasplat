---
name: run-object-gsplat
description: Use when the user wants to reconstruct a single object as a Gaussian Splat from a preprocessed+segmented dataset — runs filter_frames → (optional crop) → VGGT/Colmap → Sim3 alignment to scene poses → simple_trainer (gsplat) → pose interpolation. Triggers include "run object gsplat", "train object splat", "run object reconstruction", "fit object on top of scene", or referencing `run_object_gsplat.py` / an `obj_config*.yaml`.
---

# run-object-gsplat

Drives [run_object_gsplat.py](../../../run_object_gsplat.py), which orchestrates the full per-object reconstruction pipeline on top of an already-preprocessed + segmented dataset. The script reads a single YAML config and executes 4–7 sequential stages (each in its own conda env, each with its own log file).

## Operating mode (proactivity)

Once the user has set the goal for a sweep (e.g. "rerun with ref frames", "fix the OOM"), execute the whole chain — patch + kill + regenerate + relaunch — without asking for permission at each step. The user has already approved the *what*; per-step confirmations slow them down. This applies even when destructive ops (`tmux kill-session`, regenerating a config that overwrites a stale one) are involved, *as long as the destructive op was implied by the goal*. Only stop to confirm if you'd be deleting outputs the user has signaled they want preserved (e.g. earlier sweeps under a different `run_suffix`).

Specifically for failure-recovery flows:
- **Read the actual logs** before declaring success or moving on. A stage that "completed" can have failed silently — VGGT's `❌ Reference frame ... not found` exits 0, masquerading as success and only blowing up at the next stage. Always grep the per-stage logs in `<output_root>/pipeline_logs/` and check that artifact dirs (`sparse_ba/`, `sparse_aligned/`, `images_rgba/`) are non-empty.
- **All in-flight runs share the same code path.** If you find a deterministic bug in one config, every queued config will hit it identically — kill the broken sessions and relaunch rather than waiting to "see if the next one fares better."
- **Bump `run_suffix`** to write fresh output dirs when you don't want to delete the broken-run outputs. The user's preference here is "don't delete folders, just add a suffix."
- **Apply the autonomy chain in pipeline-chaining feedback memory**: don't wait for user pings between steps; chain via until-loop polling or just push through.

## What this is NOT

- Not a preprocessing pipeline. `run_object_gsplat.py` requires masks, scene COLMAP, and merged demos to already exist. If those aren't there, run `preprocess-and-segment` (and the scene-COLMAP step) first.
- Not a multi-object batch driver. One run = one `object_index`. Re-invoke with a different index for additional objects.
- **Not a multi-viewpoint batch driver.** VGGT cannot fit a coherent reconstruction across heterogeneous camera viewpoints — fixed-camera demos within a single viewpoint share parallax structure that VGGT can solve, but mixing demos from different viewpoint folders (`view1` / `view2` / `view3` / `viewpoint3`) into one VGGT run produces broken geometry. **One run per (object_index × viewpoint).** A 3-viewpoint dataset with 1 object means 3 separate runs.

## Per-viewpoint runs (read this before authoring configs)

When `metadata.json` covers multiple viewpoints (see `organize_input_data`), launch one config per viewpoint. Each config:

1. **Has its own `demo_names_vggt` JSON.** Convention: `<root>/vggt_demo_names_viewpoint<N>.json`. Contents = list of demos belonging to that viewpoint **plus** the nav demo (script unions nav into the VGGT demo list automatically, but it's clearer to include it explicitly). Exclude any demo listed in `<root>/skip_demos.json`.
2. **Has its own `suffix`** to distinguish output dirs — without a suffix, all viewpoint runs would write to the same `<root>/filtered_obj_<idx>_all_<iou>/` and clobber each other. Convention: `suffix: "view<N>"` or `suffix: "viewpoint<N>"`.
3. **Shares the same `nav_demo`** across viewpoints — the nav demo is what anchors Sim3 alignment to the scene COLMAP, and reusing it keeps all viewpoint reconstructions in one consistent world frame.
4. **Shares the same `scene_colmap`, `intrinsics.json`, `metadata.json`, and `global_start_end_frames.json`** — those are dataset-wide artifacts.

Each viewpoint run produces its own gaussian splat + interpolated poses. Downstream consumers (e.g. `reconstruct_scene_object_robot.py`) merge them into one scene.

## Prerequisites (all must exist under `paths.root_dir`)

| Path | Produced by |
|------|-------------|
| `<root>/scene_colmap/colmap/sparse/{0,1}` | scene COLMAP step (separate from preprocess-and-segment) |
| `<root>/il_frames_padded/merged_demos_<idx>/` (or `<root>/il_frames_padded/demo_1/` if `single_demo: true`) with per-frame RGBs and `masks_<idx>/` | preprocess-and-segment |
| `<root>/il_frames_padded/.../images_rgba_<idx>/` | preprocess-and-segment (`pack_rgba`) |
| `<root>/global_start_end_frames.json` | preprocess-and-segment |
| `<root>/intrinsics.json` *(if referenced by config)* | preprocess-and-segment / camera calibration |
| `<root>/metadata.json` *(if `nav_demo` filtering is used; either flat `{"nav":[...], "man":[...]}` or rich `{"sources":[...], "demos":{"demo_X":{"task_type":...}}}` format works)* | `organize_input_data` (rich) or `merge_preprocessed_folders` (flat) |
| `<root>/skip_demos.json` *(optional; per-dataset bad-demo list)* | manual after click/segmentation review |

### `metadata.json` format

Both formats are consumed transparently by `filter_frames.py` (via `_load_metadata_normalized`) and `run_object_gsplat.py`:

- **Rich** (organize_input_data): `{"sources": [...], "demos": {"demo_0": {"viewpoint": "view1", "task_type": "man"}, "demo_14": {..., "task_type": "nav"}}}` — `task_type` field is what classifies nav vs man. Demos missing `task_type` default to `man`.
- **Flat** (merge_preprocessed_folders): `{"nav": ["demo_14"], "man": ["demo_0", ...]}`.

If you have a rich `metadata.json` at the merged-source level (e.g. from `organize_input_data`), symlinking it into `<root>/metadata.json` is sufficient — no manual conversion needed.

### `skip_demos.json` semantics

Format: `{"skip": ["demo_1", "demo_13", ...], "reason": "..."}`. This file is the source of truth for demos the user has flagged as bad post-preprocessing.

- **`run_segmentation_parallel.py`** reads it from the **repo root** (`/home/ec2-user/pipeline-momasplat/skip_demos.json`) and drops those demos from `start_clicks.json` / expected mask checks. Mirror the per-dataset file from `<root>/skip_demos.json` to the repo root before re-running segmentation.
- **`run_object_gsplat.py` does NOT read it.** When authoring the `paths.demo_names_vggt` JSON for this driver, exclude every demo listed in `<root>/skip_demos.json` by hand. Skipped demos that leak into `demo_names_vggt` will surface as broken filter/VGGT runs because their masks/clicks were never produced.
- The `nav_demo` param is also drawn from this universe — never name a skipped demo as nav.

Conda envs required on this host:
- `gsplat_wg` — filter, crop, copy, simple_trainer, interpolate
- `fastvggt` — VGGT custom colmap + Sim3 estimation

Wandb credentials must be available (see preprocess-and-segment SKILL for the auth precedence — env var, `~/.netrc`, or `/mnt/efs/.secrets/wandb_api_key`). The script calls `wandb.init` directly to mint a run id, then passes `WANDB_RUN_ID` / `WANDB_RESUME=allow` to the per-step subprocesses so every stage logs into the same run. Stages that log:
- **VGGT** (`02_vggt_colmap.log`): `pointcloud_before/after_BA`, `inliers_percentage`, `reproj_error`.
- **Sim3** (`05_estimate_sim3.log`): `sim3/scale`, `sim3/translation_norm`, `sim3/camera_center_err_{mean,median,max,rms}`, `sim3/n_camera_pairs`, `sim3/point_err_{mean,median,max,rms}`, `sim3/n_point_pairs`. With `--filter_pose_outliers`: `sim3/outlier_thresh`, `sim3/inliers`, `sim3/outliers`. Resume of the parent run is gated on `WANDB_RUN_ID` being in env, so standalone invocations of `estimate_sim3_from_cameras.py` skip wandb entirely.
- **Alignment viz** (`06b_viz_alignment.log`): `sim3/object_pcd_aligned` (`wandb.Object3D` of the aligned object PLY, outlier-percentile-filtered to 99 to drop VGGT 'at infinity' clusters) and `sim3/alignment_viz` (`wandb.Html` of the interactive plotly figure with scene COLMAP points + scene cameras + aligned object PCD + transformed object cameras). Same `WANDB_RUN_ID`-gated init as sim3. Also logs the HTML as a versioned `wandb.Artifact` (`alignment_viz_<runname>`) so the standalone file can be downloaded from the run's Artifacts tab.
- **Pre-align viz** (`06c_viz_pre_align.log`): `sim3/object_pcd_pre_align` (`wandb.Object3D` of the object's own VGGT sparse_ba points, in the pre-Sim3 / VGGT-local frame, 99-percentile outlier-filtered) + `sim3/object_pre_align_viz` (`wandb.Html` of the same data with object-frame camera frustums) + artifact `object_pre_align_viz_<runname>`. Always emitted alongside the post-align viz so each wandb run carries both pre/post side-by-side. Toggleable on the script via `--pre-align`.
- **GSplat trainer** (`07_gsplat_trainer.log`): per-step PSNR/LPIPS/SSIM, learning rates.

## Quick reference

| Item | Value |
|------|-------|
| Driver script | `run_object_gsplat.py` (repo root: `/home/ec2-user/pipeline-momasplat`) |
| Config generator | [utility_scripts/generate_obj_configs.py](../../../utility_scripts/generate_obj_configs.py) |
| Reference index resolver | [utility_scripts/resolve_reference_indices.py](../../../utility_scripts/resolve_reference_indices.py) |
| 50-frame test-subset builder | [utility_scripts/make_test_subset.py](../../../utility_scripts/make_test_subset.py) |
| Parallel-launch wrapper (pre-warms ckpt) | [utility_scripts/launch_obj_gsplat_parallel.sh](../../../utility_scripts/launch_obj_gsplat_parallel.sh) |
| Queue launcher (round-robins N configs over M GPUs) | [utility_scripts/launch_obj_gsplat_queue.sh](../../../utility_scripts/launch_obj_gsplat_queue.sh) |
| Per-viewpoint summarizer (wandb table) | [utility_scripts/summarize_viewpoint_runs.py](../../../utility_scripts/summarize_viewpoint_runs.py) |
| Cross-config sweep summarizer | [utility_scripts/summarize_sweep.py](../../../utility_scripts/summarize_sweep.py) |
| Base config | [configs/base_obj_config.yaml](../../../configs/base_obj_config.yaml) |
| Config template | [configs/obj_config_template.yaml](../../../configs/obj_config_template.yaml) |
| Example (idx 0) | [configs/object_gsplat_idx0.yaml](../../../configs/object_gsplat_idx0.yaml) |
| Example with vggt | [configs/object_gsplat_config_with_vggt.yaml](../../../configs/object_gsplat_config_with_vggt.yaml) |
| Reference real-world config | `/mnt/efs/man_merged_3viewpoints_processed/configs/obj_config_07.yaml` |
| Skip tokens (space-sep) | `filter`, `vggt`, `sim3`, `gsplat` |
| Working dir for `tmux send-keys` | `/home/ec2-user/pipeline-momasplat` |
| Default conda root | auto-detected: tries `/home/ec2-user/miniconda3`, `/data/sateesh/miniconda3`, `~/miniconda3`, `~/anaconda3` |
| Output root per run | `<root>/filtered_obj_<idx><suffix>_all_<iou>/` |
| Per-step logs | `<output_root>/pipeline_logs/01_filter_frames.log`, … `08_interpolate.log` |
| GSplat result dir | `<root>/<object_result_dir>_iou_<iou>_obj_<idx>_<suffix>/` |

## Information to collect from the user

Before launching, confirm:

1. **`root_dir`** (required, absolute) — preprocessed dataset root.
2. **`object_index`** (required, int) — which object class to reconstruct (matches `merged_demos_<idx>/`, `masks_<idx>/`).
3. **`iou_threshold`** (required, float; common values 0.7–0.9) — used by `filter_frames.py` and stamped into output dir name.
4. **`nav_demo`** (string or list) — name(s) of the navigation demo(s); used by both filter and Sim3 stages. Read from `metadata.json` if available.
5. **`global_json`** (default `global_start_end_frames.json`) — relative to `root_dir`.
6. **`skip`** (default `""`) — any of `filter vggt sim3 gsplat`. Use to resume a partial run.
7. **`use_ba`** (bool, default false) — toggles bundle adjustment in VGGT/Colmap. When true, the wandb name omits the `_no_ba` suffix.
8. **`max_steps`** (default 60000) — GSplat training iterations.
9. **`cuda_devices`** (single GPU id as string; `"-1"` means do not set `CUDA_VISIBLE_DEVICES`).
10. **`suffix`** (string, optional) — appended to output folder + wandb name.
11. **Optional crops** — `rect_crop`, `square_crop`, `center_crop` (booleans); rect/square also write `offsets.json` to skip on re-run.

Less common knobs (only mention if relevant): `min_conf_thresh`, `min_reproj_error`, `max_reproj_error` (default 40), `reference_frame_idx`, `sample`, `single_demo`, `use_all_frames`, `smooth_interp`, `outlier_k`, `outlier_perc`, `wandb_name`, `wandb_project`, `demo_names_vggt`, `intrinsics_json`, `nav_stride`.

**Nav frame economy** — `filter_frames.py:_filter_nav_frames_by_scene` always collapses the multi-demo `--nav_demos` list down to a **single demo** (highest median bbox area among demos with > 5 scene-COLMAP-registered frames), so the 8-demo nav list in `vggt_demo_names_*.json` is really a candidate pool, not 8 contributing demos. After that, `nav_stride` (default **3**) keeps every Nth frame of the chosen demo's filter output (so the typical contribution is ~40–50 nav frames, not 100+). Set `params.nav_stride: 1` in the YAML to keep all of the chosen demo's frames (legacy behavior).

**Total VGGT frame budget (`vggt_max_frames`, default 400)** — VGGT's `eval_custom_colmap.py` does `image_path_list[:400]` after natsort, which silently drops the highest-numbered frames (typically nav and view3) when the filter output exceeds 400. To prevent that, the filter now caps man-frame retention at `(vggt_max_frames - num_nav_frames)` and uniform-subsamples the man set down to fit. Total never exceeds the budget, so VGGT's own truncation is a no-op. Configurable via `params.vggt_max_frames` in the YAML; the generator reads it from `params.vggt_max_frames` in `--config`.

## Authoring configs — use the generator

**Default path: invoke `utility_scripts/generate_obj_configs.py`.** It reads `<root>/metadata.json` (rich or flat) and `<root>/skip_demos.json`, then in its **default mode** (per-viewpoint random-subset bootstrap) draws `num_subsets` random subsets of `subset_size` man demos *within each viewpoint*, emitting one YAML + one `vggt_demo_names_<view>_subset<i>.json` per (viewpoint × subset × IoU). Subsets are always drawn within a single viewpoint — mixed-viewpoint VGGT runs produce broken geometry per the empirical findings. Hand-rolling configs is reserved for one-off experiments.

```bash
python utility_scripts/generate_obj_configs.py \
    --root-dir <root> \
    --object-index 0 \
    --config configs/unified_config.yaml \
    --cuda-devices 0
```

The generator reads sweep parameters from `--config <unified.yaml>` (`params.iou_thresholds`, `params.num_subsets`, `params.subset_size`, `params.subset_seed`, `params.wandb_project_name`). CLI flags override config values; config overrides built-in defaults. CLI flags exposed: `--iou-thresholds`, `--num-subsets`, `--subset-size`, `--seed`, `--by-viewpoint` (legacy mode), `--cuda-devices`, `--max-steps`, `--max-reproj-error`, `--no-use-ba`, `--no-center-crop`, `--wandb-project`, `--force`.

**Wandb project resolution** (in order):
1. `--wandb-project <name>` on CLI.
2. `params.wandb_project_name` in `--config` + `_obj_gsplat` suffix (so obj-gsplat runs land in their own project, separate from the seg/scene runs that share the same unified config).
3. Fallback: `basename(root_dir)`.

What it produces (3 viewpoints × `num_subsets=3` × `iou_thresholds=[0.8, 0.9, 0.92]` = 27 configs):

```
<root>/configs/base_obj_config.yaml                                # copied from repo
<root>/configs/obj_config_obj0_view1_subset1_iou080.yaml
<root>/configs/obj_config_obj0_view1_subset1_iou090.yaml
<root>/configs/obj_config_obj0_view1_subset1_iou092.yaml
<root>/configs/obj_config_obj0_view1_subset2_iou{080,090,092}.yaml
... (×9 per viewpoint)
<root>/vggt_demo_names_view1_subset1.json                          # IoU-independent
<root>/vggt_demo_names_view1_subset2.json
... (one per view × subset)
```

The generator warns when a viewpoint has fewer than 3 man demos (VGGT degenerate-reconstruction risk) and clamps `subset_size` if a viewpoint has fewer demos than the requested size.

**IoU sweep convention**: always run **multiple** IoU thresholds per (viewpoint × subset × object) — the IoU is stamped into the output dir, so different thresholds don't clobber each other and let downstream evaluation pick the right one. Common values: `[0.7, 0.8]` (conservative dataset) or `[0.8, 0.9, 0.92]` (when chasing tighter masks).

**Legacy mode** (`--by-viewpoint`): one config per viewpoint with all that viewpoint's man demos (no subsetting), plus a combined `all_views` config per IoU. Use only when you specifically want a fixed-subset baseline; the random-subset default is preferred because it reveals reconstruction sensitivity to demo selection.

### Hand-rolled configs (reference)

The inheritance pattern: write a per-run YAML that extends `base_obj_config.yaml`. Production reference:

```yaml
# /mnt/efs/man_merged_3viewpoints_processed/configs/obj_config_07.yaml
base: base_obj_config.yaml

paths:
  root_dir: "/data/sateesh/3D-moma/man_merged_3viewpoints_processed"
  metadata_json: "metadata.json"
  colmap_path: "scene_colmap"
  intrinsics_json: "intrinsics.json"
  il_frames_subdir: "il_frames_padded"

params:
  object_index: 0
  iou_threshold: 0.7
  skip: ""
  use_ba: True
  suffix: ""
  center_crop: True
  nav_demo:  ["demo_58"]
  max_reproj_error: 50
  demo_names_vggt: vggt_demo_names_viewpoint2.json
```

Field semantics worth highlighting:

- `paths.il_frames_subdir` (e.g. `"il_frames_padded"`) — joined to `root_dir` to locate `merged_demos_<idx>/`. If omitted, the script looks for `merged_demos_<idx>/` directly under `root_dir`. Almost every preprocess-and-segment dataset puts merged demos under `il_frames_padded/`, so set this.
- `paths.metadata_json` — relative to `root_dir`. Required for the nav/man filter logic (combined with `nav_demo` + `global_json` in `params`); also feeds VGGT's `--demo_names_json` when `metadata_json` is present.
- `paths.intrinsics_json` — relative to `root_dir`. If set, file must exist (the script asserts).
- `paths.colmap_path` — subdir under `root_dir`. Resolved as `<root>/<colmap_path>/colmap/sparse/1` (or `…/0` as fallback).
- `params.nav_demo` — string or list (the reference config uses a 1-element list). Drives both filter (which demos contribute) and Sim3 (which demo's poses anchor the alignment).
- `params.center_crop: True` — the most common crop choice; passes `--center-crop` to `filter_frames.py` and `--use_center_crop` to `eval_custom_colmap.py`. Mutually exclusive in practice with `rect_crop` / `square_crop`.
- `params.demo_names_vggt: "vggt_demo_names_viewpoint<N>.json"` — file under `root_dir` listing the demos VGGT should use. **Note**: the script reads this both as `paths.demo_names_vggt` (validation) and as `params.demo_names_vggt` (passed to VGGT's `--demo_names_json`). The reference config puts it under `params:` only — set whichever the script needs for your run; in practice setting it under `params:` is sufficient for VGGT, and skipping the assertion in `validate_directories` if you're not putting it under `paths:`.
- `params.max_reproj_error: 50` — overrides VGGT's default of `40`.
- `env.cuda_devices` — single string like `"3"` (not a list). Multi-GPU not supported by this driver. `"-1"` = don't set `CUDA_VISIBLE_DEVICES`.

Tips:
- `base:` is resolved relative to the config file's own directory. So a config under `<root>/configs/` referring to `base: base_obj_config.yaml` requires that file to live in the same directory — copy/symlink `base_obj_config.yaml` next to your override, or use an absolute path.
- Confirm the resolved colmap path exists at `<root_dir>/<colmap_path>/colmap/sparse/{1,0}` — the script tries `1` first, falls back to `0`.

## Workflow (what the script does)

```dot
digraph run_object_gsplat {
  rankdir=TB;
  node [shape=box];

  validate [label="0. Validate dirs (root, scene_colmap,\nintrinsics_json, demo_names_vggt)"];
  filter   [label="1. filter_frames.py\n(env: filter_env or conda_env)\n→ <out>/images, masks/"];
  rect     [label="1b. rectangular_crop_with_mask.py\n(if rect_crop)"];
  square   [label="1c. crop_images_with_mask.py\n(if square_crop)"];
  vggt     [label="2. eval/eval_custom_colmap.py\n(env: fastvggt)\n→ sparse_ba/"];
  copyrgba [label="3. cp images_rgba_<idx> → images_rgba"];
  sim3     [label="4. estimate_sim3_from_cameras.py\n(env: fastvggt)\n+ cp aligned → sparse_aligned"];
  viz      [label="4b. sim3_utils/plot_sparse_model.py (post-align)\n(env: fastvggt)\n→ sim3_results/viz_alignment.html\n+ wandb.Object3D(aligned PLY, outlier-filtered)\n+ wandb.Html(viz) + wandb.Artifact"];
  vizpre   [label="4c. sim3_utils/plot_sparse_model.py --pre-align\n(env: fastvggt)\n→ sim3_results/viz_object_pre_align.html\n+ wandb.Object3D(VGGT-frame PCD)\n+ wandb.Html(viz) + wandb.Artifact"];
  trainer  [label="5. simple_trainer.py default\n(env: conda_env, --pose_opt)\n→ <object_result_dir>_..."];
  interp   [label="6. interpolate_*_poses.py\n→ obj_poses_interpolated.npz"];

  validate -> filter -> rect -> square -> vggt -> copyrgba -> sim3 -> viz -> vizpre -> trainer -> interp;
}
```

Skip semantics:
- `skip: "filter"` — re-uses existing `<out>/images`. Filter is also auto-skipped if `<out>/images` already exists.
- `skip: "vggt"` — re-uses `<out>/sparse_ba`. Auto-skipped if that dir exists even when not in `skip`.
- `skip: "sim3"` — does **not** re-run sim3. If `sparse_aligned/` exists it's used; otherwise `sparse_ba/` is copied to `sparse/` and the trainer runs on **unaligned** poses (a warning is printed).
- `skip: "gsplat"` — runs filter/vggt/sim3 only (no training, no interpolation). Useful to stage data before kicking off a long training job.
- Sim3 has a hard guard: it asserts `sparse_aligned/` does **not** already exist. Delete it manually to re-run.

## Launching

Two execution modes are supported, both first-class. Pick one based on the size of the sweep:

| Mode | When to use | Trigger phrases |
|---|---|---|
| **Local (tmux on this host)** | 1–N configs that fit on local GPUs; iterating on a single config; debugging | "run object gsplat", "launch on this host", "use local launchers" |
| **Remote (concurrent EC2)** | Wide sweeps (many subsets × viewpoints) where local GPU count is the bottleneck | "run object gsplat on EC2", "dispatch object gsplat remotely", "fan out object gsplat" |

Both modes run the same `run_object_gsplat.py` driver against the same YAMLs produced by `generate_obj_configs.py`. The remote mode adds: per-config EC2 instance, EFS↔NVMe rsync, sentinel-based completion tracking, and self-terminate.

### Mode A — Local (tmux on this host)

Always run inside a detached tmux session — the full pipeline (filter → vggt → sim3 → train → interp) typically runs for 1–8 hours depending on `max_steps` and demo count.

```bash
# 1. Verify config and prerequisites
ls <root_dir>/scene_colmap/colmap/sparse/         # must contain "0" or "1"
ls <root_dir>/il_frames_padded/merged_demos_<idx>/masks_<idx>/ | head
ls <root_dir>/il_frames_padded/merged_demos_<idx>/images_rgba_<idx>/ | head
nvidia-smi --query-gpu=index,memory.free --format=csv,noheader

# 2. Pick a session name keyed to dataset + object idx
SESSION=obj_gsplat_$(basename <root_dir>)_idx<idx>
tmux has-session -t "$SESSION" 2>/dev/null && echo "session exists — reuse or kill"

# 3. Launch
tmux new-session -d -s "$SESSION"
tmux send-keys -t "$SESSION" \
  "source ~/.bashrc && conda activate gsplat_wg && cd /home/ec2-user/pipeline-momasplat && \
   python run_object_gsplat.py --config configs/<your_config>.yaml; \
   echo '--- pipeline finished (exit '\$?')'; exec bash" Enter
```

Notes:
- The driver itself does the `conda run -n <env> ...` switching per stage, so the outer activation just needs Python + yaml + torch + wandb (any env with those works; `gsplat_wg` is fine).
- `cd /home/ec2-user/pipeline-momasplat` is mandatory — the YAML's `script_dirs` are absolute, but the driver itself is invoked with a relative `--config` path.
- `exec bash` keeps the pane alive after exit so you can inspect the wandb run id and the final log lines.

For multi-config sweeps on this host, use the existing tmux launchers under `utility_scripts/`:
- `launch_obj_gsplat_queue.sh` — round-robin N configs over M GPUs (sequential per GPU; never over-subscribes).
- `launch_obj_gsplat_parallel.sh` — one tmux session per config pinned to a distinct GPU (one config ≤ one GPU).

### Mode B — Remote (concurrent EC2 instances)

Each generated config runs on its own freshly-launched EC2 instance from the `obj-gsplat-template` launch template. Wall time ≈ time of one config (modulo `--max-concurrent` and vCPU quota).

**Prereqs (already provisioned in this account):**
- Launch template `obj-gsplat-template` (`lt-0183dacfe2757e7ff`), AMI `ami-05ed71c2e5e51361d`, instance type `g6e.xlarge`.
- IAM instance profile `obj-gsplat-runner` (scoped: `DescribeTags` + `TerminateInstances` filtered on `tag:ManagedBy=dispatch_obj_gsplat_ec2` + EFS client perms on `fs-01f9555447f7bce09`).
- AMI ships conda envs `gsplat_wg` + `fastvggt` and the VGGT ckpt at `/home/ec2-user/FastVGGT/ckpt/model_tracker_fixed_e20.pt`.
- EFS deploy key at `/mnt/efs/.ssh_keys/efs_deploy_key`.
- LT id stashed at `~/.config/obj_gsplat/launch_template_id` (the dispatcher reads this by default).

To re-create or update the launch template:
```bash
utility_scripts/create_obj_gsplat_launch_template.sh --iam-profile obj-gsplat-runner          # create
utility_scripts/create_obj_gsplat_launch_template.sh --iam-profile obj-gsplat-runner --update # bump default version
```

**Dispatch:**
```bash
python utility_scripts/dispatch_obj_gsplat_ec2.py \
  --configs-dir /mnt/efs/<dataset>_processed/configs \
  --max-concurrent 8
```

What happens per instance: user-data mounts EFS, clones the repo, runs `remote_bootstrap_obj_gsplat.sh`. The bootstrap reads its own `ConfigPath` tag, rsyncs inputs from EFS to local NVMe, runs `run_object_gsplat.py` against a config rewritten to point at the local root, rsyncs outputs (`filtered_obj_*` and `*_iou_*_obj_*`) back to EFS, drops `<configs-dir>/.done/<config_basename>.{ok,fail}`, and self-terminates by exact instance-id.

**Safety scoping:**
- The dispatcher never calls `terminate-instances`. Each instance terminates only itself.
- Output rsync skips any directory that existed before the run started; never uses `--delete`.
- To abort a still-running batch: `python utility_scripts/dispatch_obj_gsplat_ec2.py abort-batch --batch <uuid>` — strictly filtered on `tag:DispatchBatch=<uuid>` AND `tag:ManagedBy=dispatch_obj_gsplat_ec2`.

**Dry-run / verification:**
```bash
python utility_scripts/dispatch_obj_gsplat_ec2.py --configs-dir <dir> --dry-run
```
Then start with `--max-concurrent 1` for a smoke test before scaling up.

**Monitoring a remote batch:**
- Sentinel directory: `<configs-dir>/.done/` — `<cfg>.ok` or `<cfg>.fail` (with last 200 log lines).
- Per-batch manifest: `<configs-dir>/.done/.batch_<uuid>.json` (config → instance-id mapping).
- Live status: `aws ec2 describe-instances --filters Name=tag:DispatchBatch,Values=<uuid> --query 'Reservations[].Instances[].[InstanceId,State.Name,Tags[?Key==\`Name\`]|[0].Value]' --output table`.

## Monitoring

**This skill is responsible for monitoring its own runs.** A sweep of 27 configs at ~1 hr each is too long for the user to babysit. Whenever you launch (or are asked about an in-flight sweep), you should keep eyes on it without being asked.

What "consistent monitoring" means here:
- **Set up a `/loop` immediately after launching.** Default cadence: every 30 min while configs are running, every 10 min once you notice activity has stalled (filter stuck, VGGT not allocating GPU mem after expected delay, trainer step counter frozen).
- **Per check, audit four things**:
  1. `tmux ls` — confirm all expected sessions are still alive. A session that disappeared = queue ended (good = all configs done; bad = bash-level crash before the queue finished).
  2. `tmux capture-pane -t <session> -p -S -8` per session — see the most recent line; spot tracebacks, OOM, "Command failed!" before they propagate.
  3. `nvidia-smi --query-compute-apps=…` — confirm the GPU(s) you assigned are actually being driven (memory > 0 during VGGT/trainer stages); detect when a session is in a CPU-bound stage (filter/sim3) vs a GPU-bound stage (VGGT/trainer) vs idle (= problem).
  4. `pipeline_logs/*.log` mtime per active config — last-modified time freezing = the stage hung.
- **Catch silent failures.** Stages that "completed" can have failed silently (e.g. VGGT bare-`return` on missing reference frame). Per check, also count `sparse_ba/`, `sparse_aligned/`, gsplat result dirs vs queue progress; mismatch = silent failure to investigate.
- **Report state changes only**, not every tick. The user wants to know when a session finishes a config, when something fails, when the sweep is wrapping up — not "everything still running, no news."
- **Tear down the loop** once all queues report `--- queue finished on gpu N` and tmux sessions exit (or are at `exec bash`). One final summary post and stop.

Default loop pattern:

```
/loop 30m bash -c '
date
tmux ls 2>&1 | grep <prefix> || echo "all <prefix> sessions ended"
for s in $(tmux ls 2>/dev/null | grep -o "<prefix>_gpu[0-9]*"); do
  echo "=== $s ==="
  tmux capture-pane -t $s -p -S -6 | tail -6
done
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
ls -d <root>/object_gsplat_results_*_obj_<idx>_*<suffix> 2>/dev/null | wc -l
'
```

Or tail individual stage logs as they appear:

```bash
tail -f <root_dir>/filtered_obj_<idx><suffix>_all_<iou>/pipeline_logs/02_vggt_colmap.log
```

Stage-of-progress hints from the pane tail:
- `>>> Executing in [gsplat_wg] @ /data/sateesh/3D-moma/pipeline_scripts` running `filter_frames.py` → stage 1
- `>>> Executing in [fastvggt] @ /data/sateesh/3D-moma/FastVGGT` → stage 2 (VGGT) or 4 (sim3)
- `>>> Executing in [gsplat_wg] @ /data/sateesh/3D-moma/gsplat/examples` → stage 5 (trainer); long, watch for `step` lines
- `>>> Executing in [gsplat_wg] @ /data/sateesh/3D-moma/gsplat` running `interpolate_*` → stage 6

If a stage fails, the driver `sys.exit(1)`s with the message "Command failed! Check log file for details: …". Open that file rather than digging through the pane.

## Verification (after pipeline_finished)

```bash
OUT=<root_dir>/filtered_obj_<idx><suffix>_all_<iou>
ls $OUT/sparse_ba       $OUT/sparse_aligned     $OUT/sparse        # all 3 expected when skip=""
ls $OUT/images_rgba | wc -l                                          # ~ frame count
ls $OUT/obj_poses_interpolated*.npz
ls <root_dir>/<object_result_dir>_iou_<iou>_obj_<idx>_<suffix>/      # gsplat results
```

Reportable to the user:
- Final wandb run URL (printed by `wandb.init` early in the run; visible in `02_vggt_colmap.log`)
- `<output_root>` path and final size
- Trainer iterations completed (tail of `07_gsplat_trainer.log`)
- Whether interpolation produced the npz (success criterion for downstream consumers)

## Sweep summary (always produce this at end)

After a sweep completes — or when the user asks "how did it go?", "summary?", "which run was best?" — run [utility_scripts/summarize_sweep.py](../../../utility_scripts/summarize_sweep.py) over the dataset and report the cross-config table back. This is part of the skill's standard output, not optional.

```bash
/home/ec2-user/miniconda3/envs/fastvggt/bin/python utility_scripts/summarize_sweep.py \
    --root-dir <root> --object-index <idx> \
    --match-glob '*<run_suffix>*' \
    [--csv <root>/sweep_summary.csv] \
    [--wandb]
```

Aggregates one row per `filtered_obj_<idx>_*_all_*` dir, pulling:
- filter input frames (count of `images/`)
- VGGT registered cameras + mean reprojection error (from `sparse_ba/` via pycolmap)
- Sim3: scale, camera-center error mean/median, point-pair RMS/mean/count (parsed from `05_estimate_sim3.log`)
- Trainer: final PSNR/SSIM/LPIPS, gaussian count (parsed from `07_gsplat_trainer.log` last eval line)
- Wandb run id (from `02_vggt_colmap.log`) so each row links back to its run
- A `status` field: `completed`, `trainer-incomplete`, `sim3-completed`, `vggt-completed`, `filter-completed`, `unknown` — derived from artifact presence (`obj_poses_interpolated*.npz` ⇒ completed).

When called with `--wandb`, also logs a sortable wandb Table in project `<root_basename>_obj_gsplat_summaries` with run name `<dataset>_obj<idx>_<YYYY-MM-DD>_summary`. Top-line bests (highest n_registered, lowest cam_err_mean, lowest pcd_rms, highest psnr) land in `wandb.summary` for at-a-glance comparison across sweeps.

Use `--match-glob '*subset*_with_reference_frame_v2*'` (or whatever `run_suffix` was used) to scope the summary to a single sweep when the dataset has prior sweeps in earlier `run_suffix` namespaces.

Always quote the **two or three best rows** in the human-facing summary, with the metric that justifies the pick (e.g. "best by pcd_rms: view1_subset3_iou0.9 → 1.34"). The full table is for reference; the summary is for decisions.

## Resume support

Each stage has its own skip predicate, so re-running a partial pipeline is safe in most cases:

| Stage | Auto-skip condition | Manual override |
|------|---------------------|-----------------|
| filter | `<out>/images` exists | `skip: "filter"` to force-skip |
| rect crop | `<out>/offsets.json` exists | toggle `rect_crop` |
| square crop | `<out>/offsets.json` exists | toggle `square_crop` |
| VGGT | `<out>/sparse_ba` exists | `skip: "vggt"` |
| copy rgba | `<out>/images_rgba` exists | n/a |
| Sim3 | n/a (asserts `<out>/sparse_aligned` does **not** exist) | `skip: "sim3"` (or `rm -r sparse_aligned` to redo) |
| trainer | none — always re-runs (use `skip: "gsplat"` to gate) | `skip: "gsplat"` |
| interpolate | none — always re-runs (gated by gsplat skip) | `skip: "gsplat"` |

## Common issues

| Symptom | Cause / fix |
|---------|-------------|
| `Aligned directory already exists! Remove it to re-run Sim3 estimation.` | `<out>/sparse_aligned` from a prior run. Either `rm -rf` it or add `skip: "sim3"`. |
| `Root directory does not exist:` / `Global start/end frames JSON does not exist:` / `COLMAP sparse directory does not exist in:` | preprocessing is incomplete. Don't add `skip:` flags to paper over this — fix the upstream output. |
| `images_rgba_<idx>` copy step fails | preprocess-and-segment didn't pack rgba for this object; re-run pack_rgba in that pipeline. |
| GSplat OOMs on a single GPU | drop `data_factor` to 2 or pick a GPU with more memory; do **not** parallelize across GPUs (driver doesn't support it). |
| Wandb creates a fresh run id every stage | `wandb_env` propagation broke — confirm `WANDB_RUN_ID` shows up in `02_vggt_colmap.log`. Usually a stale `wandb.init` lockfile. |
| Trainer crashes on missing `sparse/` when `skip: "sim3"` is set | The fallback copy didn't fire because both `sparse_aligned` and `sparse_ba` are absent. Run sim3 (or vggt) first. |
| `nav_demo` provided but filter doesn't honor it | filter only reads `nav_demo` when **all three** of `metadata_json` (paths), `global_json` (params), and `nav_demo` (params) are set. Add the missing key. |

## Output structure

```
<root_dir>/
  filtered_obj_<idx><suffix>_all_<iou>/        # this run's working dir
    images/                                    # filtered RGB
    images_rgba/                               # copied from il_frames_padded
    offsets.json                               # if rect/square crop
    sparse_ba/                                 # VGGT + BA colmap model
    sparse_aligned/                            # after Sim3 alignment
    sparse/                                    # what trainer reads (copy of aligned, or ba fallback)
    sim3_results/                              # raw sim3 outputs
    obj_poses_interpolated.npz                 # or _smooth.npz
    pipeline_logs/
      01_filter_frames.log
      01b_rect_crop.log                        # if rect_crop
      01c_square_crop.log                      # if square_crop
      02_vggt_colmap.log
      05_estimate_sim3.log
      06_copy_aligned.log
      07_gsplat_trainer.log
      08_interpolate.log
  <object_result_dir>_iou_<iou>_obj_<idx>_<suffix>/   # simple_trainer output: ckpts, renderings, tensorboard
```

## Empirical findings (drawer-data benchmarking)

Findings from a per-viewpoint sweep on a 4-viewpoint dataset (object 0):

| Strategy | Frames in | Reg | Pts3D | Final BA cost |
|----------|-----------|-----|-------|---------------|
| Per-viewpoint isolated (view2 alone, ref data-params) | 38 | 28 | **116,235** | 0.22 px |
| Per-viewpoint isolated (view3 alone, ref demo_11) | 41 | 32 | 36,076 | 0.21 px |
| Mixed-viewpoint, uniform 1/12 of man (filter SKIPPED) | 400 | 296 | n/a | n/a |
| Mixed-viewpoint, IoU 0.9 filter, no nav | 391 | 124 | n/a | n/a |
| Mixed-viewpoint, IoU 0.92 + gap=50 + nav | 221 | 107 | 10,534 | 0.45 px |
| Mixed, IoU 0.92 + gap=50, alt ref frame (good anchor) | 163 | 105 | 9,703 | 0.36 px |
| Mixed, IoU 0.92 + gap=50, original ref (poor anchor) | 233 | 51 | 12,284 | 0.39 px |

Takeaways:
- **Per-viewpoint runs produce 5-10× denser models** (more 3D points) than mixed-viewpoint runs at comparable BA cost. Confirms the "one VGGT run per viewpoint" rule baked into the generator.
- **Reference frame choice matters substantially** — same input set, different ref → 105 vs 51 registered (2× swing). When a `data_params.json` reference is unavailable or unreliable, picking a frame from the densest viewpoint phase (e.g. mid-manipulation) significantly outperforms boundary frames. Use `resolve_reference_indices.py --missing-policy last100` to pick a deterministic mid-tail-of-man-phase fallback.
- **Uniform sampling outperforms IoU filter** for raw registration count. The IoU+gap filter optimizes for diversity but VGGT's track predictor benefits from frame-to-frame coherence that IoU filtering removes. For best registration: skip filter, uniform-sample 1/N to get ~400 frames (VGGT's hard cap).

## Bug fixes & lessons from production

These are landmines we hit; fixes are baked into the code now:

1. **VGGT 400-frame cap** — `eval_custom_colmap.py:522` truncates `image_path_list[:400]`. Filter outputs over 400 get silently chopped (sorted natsort, so the tail loses). For uniform-sample runs, target ~400 deliberately.

2. **`wandb.init` namespace shadow** — empty `wandb/` runtime dir in `cwd` shadows the installed wandb package as a Python namespace package, causing `AttributeError: module 'wandb' has no attribute 'init'`. Always set `WANDB_DIR=/tmp/wandb_<session>` outside the repo cwd before launching.

3. **`WANDB_PROJECT` not honored by VGGT** — `eval_custom_colmap.py:471` originally hardcoded `project="FastVGGT-logs"`. Now reads `os.environ.get("WANDB_PROJECT", "FastVGGT-logs")`, so `params.wandb_project` from the obj config flows through to VGGT runs.

4. **Reference frame dropped by filter / demo-filter** — three layers of protection now in place:
   - Test subsets pin viewpoint refs (must_include logic in `make_test_subset.py`).
   - `filter_frames.py --always-keep <ref>` splices the ref back into the kept set even if IoU/median filtering would drop it. `run_object_gsplat.py` auto-passes this when `params.reference_frame_idx` is set.
   - `eval_custom_colmap.py` finds the ref in the unfiltered image list pre-demo-filter, then re-adds it post-demo-filter if dropped.

5. **Filter copy step crashes on missing src** — `shutil.copy` raised `FileNotFoundError` when frames were deleted from source between filter's iteration and its copy step. Now wrapped in try/except, logs `Copy summary: copied=X, missing/skipped=Y`, continues.

6. **Filter is CPU/decode-bound, not I/O-bound** — `merged_demos_<idx>/{rgb,masks_X,masked_rgb_X}/` are dirs of cross-FS symlinks pointing back to local NVMe under `/home/ec2-user/pipeline_scratch/<dataset>/output/il_frames_padded/`. Reads are fast even via the EFS path. Speedup wins:
   - Parallel mask prefetch (16 → 48 workers; host has 96 cores).
   - **Parallel RGB prefetch** (added) — eliminates per-frame `cv2.imread` of full-res 1920×1080 PNGs in the iou>=0.9 tie-break path. ~5× total filter speedup. Memory: ~38 GB cache for ~6500 RGBs (fits in 745 GB host RAM).

7. **merge_demos_parallel.py global-numbering mismatch** — `merged_demos_<idx>/rgb/` uses a hybrid placement scheme that diverges from `global_start_end_frames.json` whenever demos are skipped between processed demos. Resolver scripts use symlink-target lookup (authoritative) rather than the math-based conversion. Note this is a deeper bug in segmentation that should eventually be fixed at the merge step.

8. **VGGT exits 0 on `❌ Reference frame not found`** — bare `return` in eval_custom_colmap doesn't propagate failure. Watch wrappers should match `======= END <name> (exit N) =======` (true exit code) rather than the always-zero `pipeline finished` literal. Common trigger: `params.reference_frame_idx` passed as a bare int (`1379`) instead of the 6-digit-padded filename (`001379.png`) — see fix #11.

8b. **`reference_frame_idx` int → filename format mismatch** — `params.reference_frame_idx: 1379` is the global frame as an int, but both `filter_frames.py --always-keep` and `eval_custom_colmap.py --reference_frame_idx` compare against `os.listdir(...)` results (e.g. `001379.png`). The driver now formats both as `f"{int(ref):06d}.png"` before passing to subprocesses. Symptom of the old bug: filter logs `WARN: --always-keep frame 1379 not in mask_dir; cannot add.`, then VGGT silently exits 0 (#8), then sim3 loudly crashes when it can't find `sparse_ba/`.

9. **`maximum_gap` config plumbing** — added to `run_object_gsplat.py` (was previously a CLI-only flag of `filter_frames.py`).

10. **Data already on local NVMe** — preprocess-and-segment auto-stages to `/home/ec2-user/pipeline_scratch/<dataset>/output/`. EFS path `/mnt/efs/<dataset>_processed/` symlinks back to it. Switching `paths.root_dir` in configs to the local path removes EFS metadata overhead and makes deletion semantics consistent (deletions on EFS only break local-target symlinks via the EFS path).

## Common workflow recipes

### Standard: per-viewpoint random-subset sweep (default)

```bash
# 1. Generate configs from the unified config (sweep params live there)
python utility_scripts/generate_obj_configs.py \
    --root-dir <root> --object-index 0 \
    --config configs/unified_config.yaml \
    --cuda-devices 0

# 2. Launch with the queue launcher — round-robins all configs across the
# given GPUs, each GPU runs its slice serially in its own tmux session
# (so configs > GPUs never over-subscribes).
bash utility_scripts/launch_obj_gsplat_queue.sh \
    --gpus 1,2,3 \
    --prefix <dataset>_obj0 \
    <root>/configs/obj_config_obj0_view*_subset*.yaml

# 3. Monitor
for g in 1 2 3; do tmux capture-pane -t <dataset>_obj0_gpu$g -p -S -60; done

# 4. After each viewpoint's IoU sweep finishes, log a summary table
python utility_scripts/summarize_viewpoint_runs.py \
    --root-dir <root> --object-index 0 --viewpoint view2
```

### Legacy: per-viewpoint single-config sweep
```bash
# 1. Resolve references
python utility_scripts/resolve_reference_indices.py \
    --root-dir <root> --object-index 0 --missing-policy last100

# 2. Generate configs in legacy mode (3 viewpoints × 2 IoUs + all_views = 8)
python utility_scripts/generate_obj_configs.py \
    --root-dir <root> --object-index 0 --iou-thresholds 0.7 0.8 \
    --by-viewpoint --skip "sim3 gsplat" --wandb-project <name> --test

# 3. Optional: build 50-frame test subsets for quick validation
python utility_scripts/make_test_subset.py --root-dir <root> --object-index 0 --n-frames 50

# 4. Launch in parallel (one config per GPU; assumes configs ≤ GPUs)
utility_scripts/launch_obj_gsplat_parallel.sh \
    v1_07=0=<root>/configs/obj_config_obj0_view1_iou070.yaml \
    v1_08=1=<root>/configs/obj_config_obj0_view1_iou080.yaml \
    v2_07=2=<root>/configs/obj_config_obj0_view2_iou070.yaml \
    v2_08=3=<root>/configs/obj_config_obj0_view2_iou080.yaml
```

### Choosing between launchers

- **`launch_obj_gsplat_queue.sh`** when configs > GPUs. Each GPU gets a serial work queue. Default for the random-subset sweep (27 configs / 4 GPUs ≈ 7 rounds).
- **`launch_obj_gsplat_parallel.sh`** when configs ≤ GPUs (one tmux per config, each pinned to a distinct GPU). Default for legacy per-viewpoint mode.

### Quick: VGGT-only re-run on existing filter output
```bash
# Edit existing config: skip: filter sim3 gsplat (filter already done)
# Then relaunch — it'll skip filter, just re-run VGGT
```

### Direct VGGT invocation (bypasses run_object_gsplat)
```bash
cd /home/ec2-user/Fastvggt
WANDB_PROJECT=sanity_check_drawer python eval/eval_custom_colmap.py \
    --data_path <root>/<filter_output>/images \
    --output_path <root>/<new_output_dir> \
    --use_ba --intrinsics_json <root>/intrinsics.json \
    --reference_frame_idx <ref>.png --use_center_crop \
    --max_reproj_error 50 --wandb_name <name>
```

Useful for ablations on existing filter outputs (different ref frame, different demo subsets via pre-staged image dirs).
