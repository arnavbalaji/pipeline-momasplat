---
name: preprocess-and-segment
description: Use when user wants to preprocess raw H5 demos and run segmentation, or when user says "preprocess and segment", "run preprocessing", "prepare data for reconstruction", or references running the initial video pipeline + segmentation on a new dataset
---

# Preprocess and Segment

Run the full data preparation pipeline: generate videos, extract IL frames, create processed H5 datasets, then run segmentation. Segmentation can use either **GSAM auto-detection** or **manual interactive clicks** (`manual_clicks_app.py`) as the source of `start_clicks.json`; SAM2 then propagates masks across all frames.

## Prerequisites

- Raw `demo_*.h5` files in an input directory
- Conda env `wg` (preprocessing + run_segmentation driver)
- Conda env `gsam2` (only if using the GSAM auto path; also has Flask for the bbox editor tool)
- Conda env `sam2` (SAM2 video propagation; also where `manual_clicks_app.py` runs because it needs the SAM2 image predictor)
- `pip install wandb` in `wg`, `gsam2`, `sam2` (for the wandb integration; pipeline still runs without it)
- Free GPU(s) available

## EFS staging

When `<input_dir>` or `<output_dir>` is under `/mnt/efs/...`, the shell driver auto-stages to `${PIPELINE_LOCAL_SCRATCH:-/home/ec2-user/pipeline_scratch}/<input_basename>/` (local NVMe). Behavior:

- Input on EFS → one-way `rsync -a` to local; pipeline reads local copy.
- Output on EFS → pipeline writes locally; **rsync back to EFS is deferred by default** (see below).
- Output already exists on EFS → pre-seeded into local before processing so per-step skip logic works on re-runs.
- Neither on EFS → no staging.

The shell driver exports `ORIG_INPUT_DIR` / `ORIG_OUTPUT_ROOT` and persists them in `<output_root>/.wandb_env`. The segmentation script (`run_segmentation_parallel.py`) reads those vars on startup so it knows where the EFS counterpart lives.

### Rsync policy (defer-by-default)

The auto-rsync at script exit is **deferred by default**, because:
- Output sync of a 100-demo run can take 60-90 min; you'd pay it twice if both preprocessing and segmentation auto-rsynced.
- Downstream stages (segmentation, gsplat) read straight from `pipeline_scratch/`, so the EFS copy isn't needed for chaining.

Two ways to push to EFS:

```bash
# Option A: explicit one-shot sync (recommended)
bash data/sync_to_efs.sh /home/ec2-user/pipeline_scratch/<dataset>/output

# Option B: opt back into per-script auto-rsync (legacy behavior)
PIPELINE_DEFER_RSYNC=0 bash data/generate_initial_video_parallel.sh ...
PIPELINE_DEFER_RSYNC=0 python run_segmentation_parallel.py ...
```

`sync_to_efs.sh` reads `ORIG_OUTPUT_ROOT` from `<dir>/.wandb_env` so you don't pass the destination explicitly.

Wandb run config records both `input_dir`/`output_dir` (the actual paths used) and `original_input_dir`/`original_output_dir` (the EFS paths) when staging happens.

**Cleanup:** the staging dir is left in place after a run so you can re-invoke without re-copying. Delete `${PIPELINE_LOCAL_SCRATCH}/<dataset>/` manually when you're done with the dataset.

### Dataset sidecars

The shell driver auto-copies these JSON files from the source dataset dir (`<input_dir>`) into the `*_processed` output dir, so downstream stages don't need to reach back to the input:

| File | Purpose |
|---|---|
| `metadata.json` | per-demo viewpoint, source_demo, task_type (man/nav) |
| `data_params.json` | per-dataset params (e.g. `reference_index`) |
| `skip_demos.json` | demos to exclude from segmentation (also lives at repo root for project-wide override) |

The copy fires after staging is set up, so both local stage and EFS destination get the sidecar.

## Wandb auth

The pipeline picks up wandb credentials from the first source that resolves, in order:

1. `WANDB_API_KEY` env var (set in your shell or by an EC2 launch script)
2. `~/.netrc` populated by `wandb login` (run interactively once per host)
3. **EFS secret file at `/mnt/efs/.secrets/wandb_api_key`** (single line, mode 600). The shell driver reads this and exports `WANDB_API_KEY` for you.

Override the file path via `WANDB_API_KEY_FILE=/path/to/file`. Set `WANDB_DISABLED=true` or `WANDB_MODE=offline` to opt out entirely.

To stash the key on EFS for the first time (do this once per cluster, not per repo clone):

```bash
mkdir -p /mnt/efs/.secrets && chmod 700 /mnt/efs/.secrets
printf '%s\n' '<paste-key-here>' > /mnt/efs/.secrets/wandb_api_key
chmod 600 /mnt/efs/.secrets/wandb_api_key
```

**Never commit the key into this repo.** It survives in git history forever, even after a removal commit.

## Wandb integration

Each pipeline pass creates one wandb run; per-step media (sampled MP4 previews, start/end PNGs, segmentation overlays, sanity-check GIFs) and timing scalars are logged so every stage is reviewable in one place. Local files are still written.

- Project = basename of `<input_dir>`; run name = `YYYY-MM-DD_HHMM`.
- The preprocessing shell calls `python -m processing_utils.wandb_init <input_dir> <output_root>` at the top, which writes `<output_root>/.wandb_env`. Subsequent scripts in any conda env `source` that file (or read env vars) and rejoin the same run via `wandb_logging.resume_run()`.
- Opt out: `export WANDB_DISABLED=true` (no-op everywhere) or `export WANDB_MODE=offline` (captured locally under `./wandb/offline-run-*` for later `wandb sync`).

Logged keys per pass:
- `step2_il_frames/{demo}/{start,end}`, `step2_il_frames_table`
- `step_padded_rgb/{demo}` — 12-frame MP4
- `step4_merge/*` — merged-video scalars (file itself not uploaded)
- `step_dataset_preview/{demo}` — 224×224 collage PNG
- `step_gsam_clicks_table`
- `step_sam2_masks_combined/{demo}`, `step_masked_rgb_{i}/{demo}`, `step_masked_rgb_combined/{demo}`
- `step_sanity/{demo}` — sam2_sanity_check `demo.gif` (3-panel collage: scene_mask | combined_mask | masked_rgb_combined; covers the scene-mask channel by itself)
- `timing/preprocessing_total_{seconds,minutes}` — whole preprocessing stage as one number (per-step preprocessing timings were dropped — they cluttered the panel)
- `timing/<seg_step>_{seconds,minutes}` — per-step durations within segmentation (kept; segmentation has multiple substantial sub-steps)

## Quick Reference

| Item | Value |
|------|-------|
| Preprocess script | `pipeline_scripts/data/generate_initial_video_parallel.sh` |
| Segmentation script (default) | `pipeline_scripts/run_segmentation_parallel.py` |
| Segmentation script (single-GPU fallback) | `pipeline_scripts/run_segmentation.py` |
| Manual click annotation tool | `pipeline_scripts/manual_clicks_app.py` (Flask, embeds SAM2 image predictor) |
| Click validator / editor | `pipeline_scripts/bbox_editor_app.py` (Flask, edits existing GSAM bboxes) |
| Conda env (preprocess) | `wg` |
| Conda env (GSAM)       | `gsam2` |
| Conda env (SAM2 + manual_clicks_app) | `sam2` |
| Config dir | `pipeline_scripts/configs/` |
| Working dir | `/data/sateesh/3D-moma/` |

## Workflow

```dot
digraph preprocess_segment {
  rankdir=TB;
  node [shape=box];

  inputs [label="1. Collect inputs:\ninput_dir, output_dir, click_source\n(gsam|manual)"];
  gpu [label="2. Check GPUs (nvidia-smi)"];
  preprocess [label="3. Preprocess in tmux\n(env wg)"];
  monitor_pre [label="4. Monitor preprocessing"];
  source [shape=diamond, label="click_source?"];
  gsam_path [label="5a. (GSAM)\nrun_segmentation_parallel.py\nemits start_clicks.json"];
  manual_path [label="5b. (Manual)\nmanual_clicks_app.py\nuser annotates → start_clicks.json"];
  config [label="6. Write segmentation YAML\n(skip:gsam + use_box_prompt:false\nfor manual; defaults for GSAM)"];
  segment [label="7. Run run_segmentation_parallel.py\n(env wg) — SAM2 propagation"];
  monitor_seg [label="8. Monitor segmentation"];
  verify [label="9. Verify masks per demo"];
  report [label="10. Report results"];

  inputs -> gpu -> preprocess -> monitor_pre -> source;
  source -> gsam_path [label="gsam"];
  source -> manual_path [label="manual"];
  gsam_path -> config;
  manual_path -> config;
  config -> segment -> monitor_seg -> verify -> report;
}
```

## User Inputs

Before starting, prompt the user for:

1. **Input directory** (required) — raw `demo_*.h5` files
2. **Output directory** (required) — where processed outputs land (convention: `/data/sateesh/3D-moma/<name>_processed`)
3. **Click source** (required) — `gsam` (auto, needs a `class_name`) or `manual` (interactive `manual_clicks_app.py`)
4. **Object class name** (required for `gsam`; nice-to-have for `manual` so the YAML records intent)
5. **Number of objects** (optional, default 1)
6. **Workers** (optional, default auto) for preprocessing

## Step Details

### 1. Validate inputs

```bash
ls <input_dir>/demo_*.h5 | wc -l
nvidia-smi --query-gpu=index,memory.free --format=csv,noheader

# Capture all GPU IDs for the segmentation YAML — SAM2 parallelises one demo
# per GPU, so use the full list rather than picking a single index.
ALL_GPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd,)
echo "cuda_devices: \"$ALL_GPUS\""
```

### 2. Run preprocessing in tmux

```bash
mkdir -p <output_dir>
tmux new-session -d -s preprocess_<name>
tmux send-keys -t preprocess_<name> 'source ~/.bashrc && conda activate wg && cd /data/sateesh/3D-moma && bash pipeline_scripts/data/generate_initial_video_parallel.sh <input_dir> <output_dir> [workers] ' Enter
```

**Important**: Always use `new-session -d` + `send-keys`. Never pass the command as the session argument.

### 3. Monitor preprocessing

```
/loop 5m tmux capture-pane -t preprocess_<name> -p -S -30
```

The 5 sub-steps run sequentially with per-demo skip logic:
1. `get_IL_frames_parallel.py` — IL start/end frames (writes `start_end_frames.json`)
2. `preprocess_demos_parallel.py` — fused per-demo pass: reads each h5 once and writes the mp4, padded RGB frames (`il_frames_padded/<demo>/rgb`), and sliced h5 (`original_il_data/<demo>.h5`)
3. `get_colmap_start_frames.py` — global frame indices
4. `merge_videos.py` — concat per-demo videos into `merged.mp4`
5. `create_dataset.py` — resize to 224×224, BGR→RGB, group h5

### 4. Verify preprocessing outputs

```bash
ls <output_dir>/videos/
ls <output_dir>/il_frames_padded/
ls <output_dir>/processed_il_data/
cat <output_dir>/start_end_frames.json | python -m json.tool | head
```

### 5a. (GSAM path) Auto-detect clicks

Skip ahead to step 6 with no manual step — the segmentation pipeline will run GSAM internally and emit `start_clicks.json`.

If you want to **review or correct** GSAM bboxes before SAM2 runs, launch the editor *between* GSAM and SAM2 (use `skip: sam2` for the first run, run [bbox_editor_app.py](../../../bbox_editor_app.py), then re-run with `skip: gsam`):

```bash
conda run -n gsam2 python pipeline_scripts/bbox_editor_app.py \
    --data_dir <output_dir>/il_frames_padded \
    --port 7860
```

### 5b. (Manual path) Interactive clicks via SAM2 preview

Launch [manual_clicks_app.py](../../../manual_clicks_app.py) — embeds the SAM2 image predictor so each click immediately shows a preview mask:

```bash
GPU=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader \
      | sort -t',' -k2 -n -r | head -1 | cut -d, -f1)
tmux new-session -d -s manual_clicks
tmux send-keys -t manual_clicks "source ~/.bashrc && conda activate sam2 && \
    CUDA_VISIBLE_DEVICES=$GPU python pipeline_scripts/manual_clicks_app.py \
    --data_dir <output_dir>/il_frames_padded --port 7860" Enter
```

Tell the user to open `http://<host>:7860`. Per demo:
- Pick one of 5 uniformly-sampled frames in the top strip
- Click **+ Add Object**, label it
- With the object selected, **left-click** drops a positive (green) point; toggle to **− Negative** for excludes; **shift-click** flips for one click; **right-click** deletes a point; drag to move
- Mask preview appears in ~150 ms after each change
- Any number of points allowed — at least 1 positive per object is required

When all demos show ✓, click **Save & Quit** — writes `<output_dir>/il_frames_padded/start_clicks.json` in `[[x,y,label], ...]` format and shuts down the server. The output is a drop-in replacement for GSAM's `start_clicks.json` (consumed by SAM2 with `--use_box_prompt` disabled).

### 6. Create segmentation YAML

`pipeline_scripts/configs/segmentation_<name>.yaml`:

```yaml
base_config: "/data/sateesh/3D-moma/pipeline_scripts/configs/segmentation_conf.yaml"

env:
  cuda_devices: "<gpu_ids_comma_sep>"   # used by GSAM; SAM2 parallel uses gpu_ids list
  # Default: use ALL GPUs available on the host. Compute the list with:
  #   nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd,
  # e.g. "0,1,2,3" on a 4×GPU box. SAM2 propagation parallelises one demo per
  # GPU, so this is the biggest single speedup for a multi-demo run.

data:
  input_dir: "<output_dir>"
  class_name: "<object_class_name>"
  num_objects: <num_objects>

params:
  center_crop_colmap: false
  skip: ""                              # for manual path: "gsam"
  use_box_prompt: true                  # for manual path: false
```

Notes:
- For the **manual path** the verification gate is auto-skipped (because `'gsam' in skip`).
- `use_box_prompt: false` is required when `start_clicks.json` carries point clicks (manual path); otherwise SAM2 will try to interpret 2-/3-element point lists as bboxes.

### 7. Run segmentation in tmux

```bash
tmux new-session -d -s seg_<name>
tmux send-keys -t seg_<name> 'source ~/.bashrc && conda activate wg && cd /data/sateesh/3D-moma/pipeline_scripts && python run_segmentation_parallel.py --config configs/segmentation_<name>.yaml ' Enter
```

The parallel driver:
- Uses `run_sam_video_parallel.py` (multi-GPU SAM2 propagation, configurable `gpu_ids`)
- Uses `generate_masked_rgb_parallel.py` and `pack_rgba_parallel.py` (workers)
- Skips the verification prompt when `'gsam' in skip`

Use the serial `run_segmentation.py` only as a fallback (single GPU, serial pack_rgba).

### 8. Monitor segmentation

```
/loop 15m tmux capture-pane -t seg_<name> -p -S -30
```

Steps when `skip: ""`: GSAM → SAM2 video → masked_rgb → merge → pack_rgba → invert masks → sanity check.
Steps when `skip: "gsam"`: SAM2 video → masked_rgb → merge → pack_rgba → invert masks → sanity check.

### 9. Verify outputs

```bash
for d in <output_dir>/il_frames_padded/demo_*; do
  echo -n "$(basename $d) masks_0="; ls "$d/masks_0" 2>/dev/null | wc -l
  echo -n "  rgb=";                  ls "$d/rgb" 2>/dev/null | wc -l
done
ls <output_dir>/sam2_sanity_check/    # demo_*/demo.gif collages
```

### 10. Report to user

- Demos preprocessed / demos with masks (mask count == rgb count expected)
- Output directory path + `start_clicks.json` path
- Sanity-check GIF directory (`<output_dir>/sam2_sanity_check/demo_*/demo.gif`)
- Config path for re-runs
- Any failed or skipped demos

## Common Issues

| Issue | Fix |
|-------|-----|
| GSAM killed (log ends mid-demo, no error) | GPU OOM — switch GPU |
| `numpy.__version__` AttributeError | Wrong env — `conda activate wg` |
| SAM2 with manual clicks reading bboxes by accident | Set `params.use_box_prompt: false` |
| Verification prompt appears even though manual clicks were used | Add `skip: "gsam"` so the gate auto-skips |
| `start_clicks.json` partial / has only some demos | Open `manual_clicks_app.py` again — it auto-loads existing JSON so you can finish missing demos |
| `manual_clicks_app.py` import error for flask | `pip install flask flask-cors` in the `sam2` env |
| Preprocessing step fails midway | Safe to re-run; each sub-step skips completed demos |

## Resume Support

- **Preprocessing**: every sub-step skips per-demo if outputs exist.
- **GSAM path**: auto-skip if `start_clicks.json` exists; force redo with `overwrite_gsam: true` or by deleting the file.
- **Manual path**: `manual_clicks_app.py` reloads existing `start_clicks.json` on startup so re-launching is safe; supports legacy 2-/3-point and bbox formats.
- **SAM2**: parallel driver checks per-demo mask completeness (`sam2_outputs_exist`); set `overwrite_sam2: true` to force redo.

## skip_demos.json (post-segmentation triage)

`skip_demos.json` at the **repo root** lists demos to exclude from segmentation. Typical workflow:

1. Run preprocessing (inclusive — all demos).
2. Run segmentation; inspect `sam2_sanity_check/demo_*/demo.gif` and `step_sanity/{demo}` in wandb.
3. Add bad demos to `skip_demos.json`.
4. Re-run segmentation (with `overwrite_sam2: true` if you want to regenerate the merged outputs).

What honors the skip list:
- `manual_clicks_app.py` — hides skipped demos from the click UI.
- `run_segmentation_parallel.py`:
  - `expected_demos` (the click-completeness gate) excludes them.
  - `start_clicks.json` is filtered before SAM2 runs; original is backed up to `*.unfiltered.json`.
  - Skipped demo dirs are **moved aside** to `<gsam_data_dir>/_skipped/<demo>/` before merge_demos / postprocess so the SAM2-side scripts (which iterate `demo_*` blindly) don't see them. Restored on script exit.

What does **not** honor it (yet):
- Preprocessing — by design; all demos get preprocessed.
- The SAM2 propagation step itself if you re-run after adding to skip_demos.json **without** `overwrite_sam2: true` — its `sam2_outputs_exist` check sees prior outputs and skips, so the masks for skipped demos sit on disk but aren't aggregated downstream.

## Output Structure

```
<output_dir>/
  videos/                       # per-demo mp4
  il_frames_start_end/          # IL frame images
  il_frames_padded/             # padded RGB + masks
    demo_*/
      rgb/                      # XXXXXX.png
      masks_0/                  # XXXXXX.png masks
      masked_rgb_0/             # masked RGB previews
    merged_demos_0/             # concatenated per-object views
    merged_demos_combined/      # union mask across all objects
    start_clicks.json           # GSAM- or manual-produced clicks
    start_clicks_gsam_original.json   # backup if bbox_editor edited GSAM
  scene_colmap/scene_masks/     # inverted masks for wild-gaussians
  original_il_data/             # sliced per-demo h5
  processed_il_data/            # grouped processed h5 (224x224, RGB)
  processed_il_vis/             # sample viz images
  start_end_frames.json
  global_start_end_frames.json
  merged.mp4
  gsam_outputs/                 # only when GSAM path used
  sam2_sanity_check/demo_*/demo.gif
  scene_logs/segmentation/      # logs per sub-step
```

## Click JSON formats accepted by SAM2

`run_sam_video.py` (and parallel) accepts any of these per-object values:

| Shape | Meaning |
|-------|---------|
| `[x1, y1, x2, y2]` (flat 4-list) | Bounding box (GSAM legacy). Requires `use_box_prompt: true`. |
| `[[x, y], [x, y]]` (2 points)    | Both positive (legacy 2-pt). |
| `[[x, y], [x, y], [x, y]]` (3)   | First 2 positive, 3rd negative (legacy 3-pt). |
| `[[x, y, label], ...]` (N)       | Explicit per-point label (1=pos, 0=neg). New manual format. |

The new `[x, y, label]` format is what `manual_clicks_app.py` writes. The back-compat path in `run_sam_video.py` infers labels for 2-pt/3-pt legacy entries (positive, positive, negative).
