---
name: run-object-gsplat
description: Use when the user wants to reconstruct a single object as a Gaussian Splat from a preprocessed+segmented dataset — runs filter_frames → (optional crop) → VGGT/Colmap → Sim3 alignment to scene poses → simple_trainer (gsplat) → pose interpolation. Triggers include "run object gsplat", "train object splat", "run object reconstruction", "fit object on top of scene", or referencing `run_object_gsplat.py` / an `obj_config*.yaml`.
---

# run-object-gsplat

Drives [run_object_gsplat.py](../../../run_object_gsplat.py), which orchestrates the full per-object reconstruction pipeline on top of an already-preprocessed + segmented dataset. The script reads a single YAML config and executes 4–7 sequential stages (each in its own conda env, each with its own log file).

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
- `gsplat3` — filter, crop, copy, simple_trainer, interpolate
- `fastvggt` — VGGT custom colmap + Sim3 estimation

Wandb credentials must be available (see preprocess-and-segment SKILL for the auth precedence — env var, `~/.netrc`, or `/mnt/efs/.secrets/wandb_api_key`). The script calls `wandb.init` directly to mint a run id, then passes `WANDB_RUN_ID` / `WANDB_RESUME=allow` to the per-step subprocesses so every stage logs into the same run.

## Quick reference

| Item | Value |
|------|-------|
| Driver script | `run_object_gsplat.py` (repo root: `/home/ec2-user/pipeline-momasplat`) |
| Config generator | [utility_scripts/generate_obj_configs.py](../../../utility_scripts/generate_obj_configs.py) |
| Reference index resolver | [utility_scripts/resolve_reference_indices.py](../../../utility_scripts/resolve_reference_indices.py) |
| 50-frame test-subset builder | [utility_scripts/make_test_subset.py](../../../utility_scripts/make_test_subset.py) |
| Parallel-launch wrapper (pre-warms ckpt) | [utility_scripts/launch_obj_gsplat_parallel.sh](../../../utility_scripts/launch_obj_gsplat_parallel.sh) |
| Per-viewpoint summarizer (wandb table) | [utility_scripts/summarize_viewpoint_runs.py](../../../utility_scripts/summarize_viewpoint_runs.py) |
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

Less common knobs (only mention if relevant): `min_conf_thresh`, `min_reproj_error`, `max_reproj_error` (default 40), `reference_frame_idx`, `sample`, `single_demo`, `use_all_frames`, `smooth_interp`, `outlier_k`, `outlier_perc`, `wandb_name`, `wandb_project`, `demo_names_vggt`, `intrinsics_json`.

## Authoring configs — use the generator

**Default path: invoke `utility_scripts/generate_obj_configs.py`.** It reads `<root>/metadata.json` (rich or flat) and `<root>/skip_demos.json`, groups man demos by viewpoint, and emits one YAML config + one `vggt_demo_names_<viewpoint>.json` per (viewpoint × IoU). Hand-rolling configs is reserved for one-off experiments that don't fit the generator's shape.

```bash
python utility_scripts/generate_obj_configs.py \
    --root-dir /mnt/efs/<dataset>_processed \
    --object-index 0 \
    --iou-thresholds 0.7 0.8                # sweep both IoU thresholds — convention
```

What it produces (for a 3-viewpoint dataset with object 0 and `--iou-thresholds 0.7 0.8`):

```
<root>/configs/base_obj_config.yaml                        # copied from repo
<root>/configs/obj_config_obj0_view1_iou070.yaml
<root>/configs/obj_config_obj0_view1_iou080.yaml
<root>/configs/obj_config_obj0_view2_iou070.yaml
<root>/configs/obj_config_obj0_view2_iou080.yaml
<root>/configs/obj_config_obj0_view3_iou070.yaml
<root>/configs/obj_config_obj0_view3_iou080.yaml
<root>/vggt_demo_names_view1.json                          # IoU-independent
<root>/vggt_demo_names_view2.json
<root>/vggt_demo_names_view3.json
```

Notable flags: `--cuda-devices "<id>"`, `--max-steps`, `--max-reproj-error`, `--no-use-ba`, `--no-center-crop`, `--force` (overwrite). The generator warns when a viewpoint has fewer than 3 man demos (VGGT degenerate-reconstruction risk).

**IoU sweep convention**: always run **both** `iou_threshold: 0.7` and `iou_threshold: 0.8` per (viewpoint × object). The two thresholds produce different output dirs (the IoU is in the path) and trade off completeness vs. precision in mask filtering — comparing both reconstructions side-by-side reveals which threshold is right for that object/viewpoint. The generator emits both by default; downstream evaluation picks the winner.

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
  trainer  [label="5. simple_trainer.py default\n(env: conda_env, --pose_opt)\n→ <object_result_dir>_..."];
  interp   [label="6. interpolate_*_poses.py\n→ obj_poses_interpolated.npz"];

  validate -> filter -> rect -> square -> vggt -> copyrgba -> sim3 -> trainer -> interp;
}
```

Skip semantics:
- `skip: "filter"` — re-uses existing `<out>/images`. Filter is also auto-skipped if `<out>/images` already exists.
- `skip: "vggt"` — re-uses `<out>/sparse_ba`. Auto-skipped if that dir exists even when not in `skip`.
- `skip: "sim3"` — does **not** re-run sim3. If `sparse_aligned/` exists it's used; otherwise `sparse_ba/` is copied to `sparse/` and the trainer runs on **unaligned** poses (a warning is printed).
- `skip: "gsplat"` — runs filter/vggt/sim3 only (no training, no interpolation). Useful to stage data before kicking off a long training job.
- Sim3 has a hard guard: it asserts `sparse_aligned/` does **not** already exist. Delete it manually to re-run.

## Launching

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
  "source ~/.bashrc && conda activate gsplat3 && cd /home/ec2-user/pipeline-momasplat && \
   python run_object_gsplat.py --config configs/<your_config>.yaml; \
   echo '--- pipeline finished (exit '\$?')'; exec bash" Enter
```

Notes:
- The driver itself does the `conda run -n <env> ...` switching per stage, so the outer activation just needs Python + yaml + torch + wandb (any env with those works; `gsplat3` is fine).
- `cd /home/ec2-user/pipeline-momasplat` is mandatory — the YAML's `script_dirs` are absolute, but the driver itself is invoked with a relative `--config` path.
- `exec bash` keeps the pane alive after exit so you can inspect the wandb run id and the final log lines.

## Monitoring

```
/loop 15m tmux capture-pane -t obj_gsplat_<dataset>_idx<idx> -p -S -60
```

Or tail individual stage logs as they appear:

```bash
tail -f <root_dir>/filtered_obj_<idx><suffix>_all_<iou>/pipeline_logs/02_vggt_colmap.log
```

Stage-of-progress hints from the pane tail:
- `>>> Executing in [gsplat3] @ /data/sateesh/3D-moma/pipeline_scripts` running `filter_frames.py` → stage 1
- `>>> Executing in [fastvggt] @ /data/sateesh/3D-moma/FastVGGT` → stage 2 (VGGT) or 4 (sim3)
- `>>> Executing in [gsplat3] @ /data/sateesh/3D-moma/gsplat/examples` → stage 5 (trainer); long, watch for `step` lines
- `>>> Executing in [gsplat3] @ /data/sateesh/3D-moma/gsplat` running `interpolate_*` → stage 6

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

8. **VGGT exits 0 on `❌ Reference frame not found`** — bare `return` in eval_custom_colmap doesn't propagate failure. Watch wrappers should match `======= END <name> (exit N) =======` (true exit code) rather than the always-zero `pipeline finished` literal.

9. **`maximum_gap` config plumbing** — added to `run_object_gsplat.py` (was previously a CLI-only flag of `filter_frames.py`).

10. **Data already on local NVMe** — preprocess-and-segment auto-stages to `/home/ec2-user/pipeline_scratch/<dataset>/output/`. EFS path `/mnt/efs/<dataset>_processed/` symlinks back to it. Switching `paths.root_dir` in configs to the local path removes EFS metadata overhead and makes deletion semantics consistent (deletions on EFS only break local-target symlinks via the EFS path).

## Common workflow recipes

### Standard: per-viewpoint sweep
```bash
# 1. Resolve references
python utility_scripts/resolve_reference_indices.py \
    --root-dir <root> --object-index 0 --missing-policy last100

# 2. Generate configs (3 viewpoints × 2 IoUs = 6 + 2 all_views = 8)
python utility_scripts/generate_obj_configs.py \
    --root-dir <root> --object-index 0 --iou-thresholds 0.7 0.8 \
    --skip "sim3 gsplat" --wandb-project <name> --test

# 3. Optional: build 50-frame test subsets for quick validation
python utility_scripts/make_test_subset.py --root-dir <root> --object-index 0 --n-frames 50

# 4. Launch in parallel (pre-warms ckpt page cache, staggers init)
utility_scripts/launch_obj_gsplat_parallel.sh \
    v1_07=0=<root>/configs/obj_config_obj0_view1_iou070.yaml \
    v1_08=1=<root>/configs/obj_config_obj0_view1_iou080.yaml \
    v2_07=2=<root>/configs/obj_config_obj0_view2_iou070.yaml \
    v2_08=3=<root>/configs/obj_config_obj0_view2_iou080.yaml

# 5. After each viewpoint's IoU sweep finishes, log a summary table
python utility_scripts/summarize_viewpoint_runs.py \
    --root-dir <root> --object-index 0 --viewpoint view2
```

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
