---
name: scene-gsplat
description: Use when the user wants to reconstruct the full scene as a Gaussian Splat from a preprocessed+segmented dataset — runs scene COLMAP (epic-fields demo), then nerfbaselines/wild-gaussians training + pose interpolation, then renders training/orbit/offset views to verify the reconstruction. Triggers include "run scene gsplat", "train scene splat", "run scene reconstruction", "evaluate scene splat", or referencing `run_scene_gsplat_with_gsam.py` / `render_scene_train_set.py` / `unified_config.yaml`.
---

# scene-gsplat

Drives [run_scene_gsplat_with_gsam.py](../../../run_scene_gsplat_with_gsam.py) (training pipeline) and [render_scene_train_set.py](../../../render_scene_train_set.py) (evaluation/verification renders) end-to-end. Given a preprocessed dataset folder, this skill:

1. Loads the user's unified config ([configs/unified_config.yaml](../../../configs/unified_config.yaml)) — single source of truth for both `run_segmentation_parallel.py` and `run_scene_gsplat_with_gsam.py`. All edits the user wants land here, not in per-dataset thin configs.
2. For two-stage runs, writes (or re-uses) a thin override config that `base_config:`s the unified config and only sets `params.skip` (e.g. `"gsplat interpolation"` for COLMAP-only, `"colmap"` for gsplat-only). One thin file per stage, both extending the same dataset-wide unified config.
3. Polls until `<root>/merged.mp4` exists, then launches **COLMAP only** (`skip: "gsplat interpolation"`).
4. Polls until `<root>/<colmap_dir>/scene_masks/` is populated, then launches the **gsplat training + interpolation** pass (`skip: "colmap"`). Before invoking `nerfbaselines train`, the driver writes `<colmap_path>/{train,test}_list.txt` filtered by `<root>/skip_demos.json` (controlled by `params.filter_skip_demos`, default true).
5. After training succeeds, computes the **gsplat-render-depth → metric-depth scale** via [compute_depth_scale_nav.py](../../../compute_depth_scale_nav.py) using nav demos with `obs/tiago_head_depth`, and writes the result back into `params.depth_scale` of [unified_config.yaml](../../../configs/unified_config.yaml). Downstream tools (`reconstruct_scene_object_robot.py`, `render_cam_delta_nvs.py`) consume this value.
6. Runs **`render_scene_train_set.py`** to render training-set views and orbit/offset novel-view GIFs from the final checkpoint — this is how you visually verify the splat is good.
7. Fits the **Sim3 (sim-world ↔ COLMAP) transform** via [fit_sim3_umeyama_fk.py](../../../fit_sim3_umeyama_fk.py): pairs FK-derived sim-world cam centers (from h5 `obs/base + head_joints + torso` + `cam_offset_json`) with COLMAP cam centers across all man demos, Umeyama with scale fixed at `depth_scale`. Output: `<root>/sim3.json`.
8. Authors **`generation_config_{task_name}.yaml`** by translating the dataset-level unified_config into the render_cam_delta_nvs.py-compatible flat schema. Object splats are queried (not run here); leave `object_sources: []` with a TODO comment if none exist yet. Everything else (scene_checkpoint, scene_colmap_dir, scene_poses, sim3_json, depth_scale, intrinsics, demos with COLMAP-registered frames, etc.) is derived from unified_config + the produced artifacts.

The two training stages are split deliberately so COLMAP can start as soon as preprocessing finishes `merge_videos.py`, even while segmentation is still running to produce `scene_masks`. The eval/Sim3/gen-config stages chain unconditionally after both training stages finish.

**Autonomy:** This whole pipeline (COLMAP → train → depth_scale → eval renders → Sim3 fit → gen-config) chains automatically. Don't ask "want me to launch training?" after COLMAP finishes — just launch. Don't ask "want me to launch eval renders?" after training — just run. Sim3 and gen-config emit straight after eval. Per [[feedback_autonomy_through_scene_gsplat]], the only user-go-ahead in the up-to-scene-gsplat stretch is the GSAM-verification prompt inside segmentation; everything after that flows.

**Obj-gsplat is NOT in this skill.** Object models are produced externally (separate `run-object-gsplat` or grid-search runs). The skill **queries** for them when authoring the generation config — typically as `<root>/object_gsplat_results_*` dirs paired with `<root>/filtered_obj_*/obj_poses_interpolated_smooth.npz`. If absent, the skill writes the generation config with an empty `object_sources: []` and a TODO comment so the user can fill in the model paths later when obj-gsplat completes.

## What this is NOT

- Not preprocessing/segmentation. `merged.mp4` and `scene_masks/` are produced by `preprocess-and-segment`. If those aren't materializing, fix that pipeline — don't paper over it here.
- Not a single-object splat. For one Gaussian Splat per object see `run-object-gsplat`. This skill reconstructs the **whole scene** with `wild-gaussians` masking out manipulated objects via `scene_masks`.
- Not a multi-viewpoint splitter. Scene COLMAP is intentionally cross-viewpoint — the nav demo + `merged.mp4` carry the parallax that anchors all viewpoints into one frame. Run **once per dataset**.

## Prerequisites (under `<root>` = `data.input_dir`)

| Path | Produced by | Required for stage |
|------|-------------|--------------------|
| `<root>/merged.mp4` | `preprocess-and-segment` step 4 (`merge_videos.py`) | COLMAP |
| `<root>/global_start_end_frames.json` | `preprocess-and-segment` step 3 | COLMAP |
| `<root>/metadata.json` | `organize_input_data` (rich) or `merge_preprocessed_folders` (flat) | config authoring (nav_demo) |
| `<root>/<colmap_dir>/scene_masks/` populated | `run_segmentation_parallel.py` step `invert_masks` | gsplat training |
| `<root>/<colmap_dir>/colmap/sparse/{0,1}` | this skill's COLMAP stage | gsplat training, interpolation, **eval** |
| `<root>/gsplat_scene<colmap_dir_suffix>/checkpoint-<N>` | this skill's gsplat stage | **eval** |
| `<root>/shared_frames_<merged|merged_cropped>/` | COLMAP stage (extracted from `merged.mp4`) | **eval** (`--images_dir`) |

Where `<colmap_dir>` is `scene_colmap` by default, `scene_colmap_cropped` when `center_crop_colmap: true`, and gets a `_homo<N>` / `_<suffix>` tail when those params are set.

Conda envs (host-dependent — verify with `conda info --envs` before launching):
- `colmap_env` — default `colmap-env`. Runs the epic-fields demo (COLMAP + homography filter).
- `nerf_env` — default `wg`; on hosts where `gsplat_wg` exists use that. Runs `nerfbaselines train --method wild-gaussians`.
- `interp_env` — default `fastvggt`. Runs `interpolate_frames_with_outlier_detection.py`.

## Quick reference

| Item | Value |
|------|-------|
| Training driver | `run_scene_gsplat_with_gsam.py` (repo root `/home/ec2-user/pipeline-momasplat`) |
| Eval / render driver | [render_scene_train_set.py](../../../render_scene_train_set.py) |
| Base config | [configs/scene_gsplat_conf.yaml](../../../configs/scene_gsplat_conf.yaml) |
| Thin config example | [configs/scene_gsplat_conf_thin_example.yaml](../../../configs/scene_gsplat_conf_thin_example.yaml) |
| epic-fields code dir | `/data/sateesh/3D-moma/epic-fields-code` |
| Skip tokens (space-sep) | `colmap`, `gsplat`, `interpolation` |
| Working dir | `/home/ec2-user/pipeline-momasplat` |
| Per-stage logs | `<root>/scene_logs/<colmap_dir>/{04_scene_colmap, 05_nerfbaselines_train, 06_interpolation, 07_eval_render, 08_depth_scale}.log` |
| Depth-scale driver | [compute_depth_scale_nav.py](../../../compute_depth_scale_nav.py) |
| Depth-scale output | `<root>/depth_scale.json` + `params.depth_scale` written back to `unified_config.yaml` |
| Timing summary | `<root>/scene_logs/<colmap_dir>/summary.txt` |
| Dumped merged config | `<root>/scene_logs/<colmap_dir>/run_config.yaml` |
| Default gsplat output dir | `<root>/gsplat_scene<colmap_dir_suffix>` |
| Default eval output dir | `<root>/scene_eval<colmap_dir_suffix>` |
| Eval-stage env | same as `nerf_env` (`gsplat_wg`/`wg`) — needs `nerfbaselines` + `wildgaussians` |

## Information to collect from the user

Required:
1. **`<root>` (folder name)** — preprocessed dataset directory (absolute path expected; if relative, anchor to `/home/ec2-user/pipeline_scratch/<name>/output/` or `/mnt/efs/<name>_processed/` based on what exists).

Confirm-and-default:
2. **`config_name`** (default `scene_gsplat_<basename(root)>`) — written to `<root>/configs/<config_name>.yaml`.
3. **`cuda_devices`** (default: query `nvidia-smi`, pick the freest GPU) — single id string like `"0"`. `"-1"` means inherit from parent env.
4. **`center_crop_colmap`** (default `false`) — set true if the dataset is wider than COLMAP needs (saves time + memory).
5. **`opt_cam`** (default `true` from base config) — pass `--opt_cam` to epic-fields demo to optimize intrinsics.
6. **`parallel`** (default `true`) — parallelize COLMAP feature extraction.
7. **`homo_overlap`** (optional float; default unset → 0.98 in epic-fields) — homography overlap filter; lower = more keyframes pruned. Adds `_homo<val>` to colmap dir suffix.

Less common (mention only if asked):
- `filter_skip_demos` (default `true`) — pre-write `<colmap_path>/{train,test}_list.txt` excluding any registered image whose frame index falls inside the padded range of a demo listed in `<root>/skip_demos.json`. nerfbaselines' colmap loader auto-honors these files. Test holdout is every-8th of the kept images (override via `test_holdout_every_n`). No-op when `skip_demos.json` is missing or has empty `skip` list.
- `test_holdout_every_n` (default `8`) — controls the train/test split density when `filter_skip_demos` writes the lists. `1` = no test holdout (every kept image goes to train).
- `colmap_dir_name` (default `scene_colmap`)
- `colmap_dir_suffix` — appended to colmap dir name to disambiguate sweeps
- `gsplat_output_dir` — explicit override
- `num_iterations` — wild-gaussians training iterations (default upstream)
- `checkpoint` — resume from a wild-gaussians checkpoint
- `longside` — override video long-side fed to COLMAP
- `remove_list` — demos to drop from the COLMAP feed
- `images_path` — override the shared frames dir

## Authoring the config

**Each task/dataset gets its own unified config: `configs/unified_config_<task>.yaml`** (e.g. `unified_config_airfryer.yaml`, `unified_config_drawer.yaml`). That file is the single source of truth driving both `run_segmentation_parallel.py` and `run_scene_gsplat_with_gsam.py` for that task. Edit `data.input_dir`, `data.nav_demos_for_colmap`, `params.opt_cam`, `params.center_crop_colmap`, `params.filter_skip_demos`, etc. there. **Do not edit `configs/unified_config.yaml`** — treat it as a legacy template or a per-task starting point; copying it to `unified_config_<task>.yaml` is the right move when starting a new dataset.

Per-task isolation matters because `selected_obj_gsplat`, `reference_frames`, `class_name`, `objects`, `nav_demos_for_colmap`, and `depth_scale` are all dataset-specific — clobbering them when switching tasks loses prior obj-gsplat selections and forces re-running grid searches. Keeping `unified_config_<task>.yaml` per task makes round-tripping between datasets a no-op.

`nav_demo` is auto-derived from `<input_dir>/metadata.json` (entries with `task_type == "nav"`) and filtered against `<input_dir>/skip_demos.json` by the driver — only override `data.nav_demo` if metadata.json is missing or wrong. Use `data.nav_demos_for_colmap` to feed only a COLMAP-specific subset to add_frames (the dataset-wide nav classification still flows through unchanged).

For stage-specific runs of scene-gsplat, write a small thin config under `<input_dir>/configs/` that `base_config:`s the task's unified config and only sets `params.skip`:

```yaml
# <input_dir>/configs/scene_<name>_colmap.yaml
base_config: "/home/ec2-user/pipeline-momasplat/configs/unified_config_<task>.yaml"
params:
  skip: "gsplat interpolation"
```

```yaml
# <input_dir>/configs/scene_<name>_gsplat.yaml
base_config: "/home/ec2-user/pipeline-momasplat/configs/unified_config_<task>.yaml"
params:
  skip: "colmap"
```

Two thin files per dataset, both inheriting everything else from the per-task unified config; only `params.skip` differs. Don't put `data.input_dir` / `nav_demo` / etc. in the thin configs — those are owned by the per-task unified config.

`base_config:` is resolved relative to the thin file's own directory, so the absolute path above lets the thin file live anywhere.

**Depth-scale persistence:** after `compute_depth_scale_nav.py` produces `<root>/depth_scale.json`, write the value into `params.depth_scale` of **`unified_config_<task>.yaml`** (not the global `unified_config.yaml`). Downstream tools (`reconstruct_scene_object_robot.py`, `render_cam_delta_nvs.py`) take a `--config` argument — point them at the per-task unified config too.

## Workflow

```dot
digraph scene_gsplat {
  rankdir=TB;
  node [shape=box];

  collect [label="0. Collect <root>, derive nav_demo from metadata.json"];
  config  [label="1. Write <root>/configs/<name>_{colmap,gsplat}.yaml"];
  wait1   [label="2. Poll: <root>/merged.mp4 exists?"];
  colmap  [label="3. Run COLMAP only\n(skip: 'gsplat interpolation')"];
  wait2   [label="4. Poll: <root>/<colmap_dir>/scene_masks/ populated?"];
  gsplat  [label="5. Run gsplat + interpolation\n(skip: 'colmap')"];
  depth   [label="6. compute_depth_scale_nav.py\n(write depth_scale to unified_config)"];
  eval    [label="7. render_scene_train_set.py\n(train + orbit + offset)"];
  verify  [label="8. Verify outputs"];

  collect -> config -> wait1 -> colmap -> wait2 -> gsplat -> depth -> eval -> verify;
}
```

### Pre-training mask preview (run BEFORE Stage 2)

Once COLMAP is done and `<colmap_dir>/colmap/train_list.txt` + `<colmap_dir>/scene_masks/` exist (the symlink case from segmentation also counts), generate side-by-side previews of every COLMAP-registered frame and its object-masked-out counterpart. Wild-gaussians silently trains on whatever mask it's given, so a bad mask file or a resolution mismatch will only show up as a degraded reconstruction many hours later — the preview catches it in seconds.

```bash
conda run -n gsplat_wg python utility_scripts/preview_scene_masks.py \
    --colmap_dir <root>/<colmap_dir> \
    --images_dir <root>/shared_frames_merged \
    --scene_masks <root>/<colmap_dir>/scene_masks \
    --out_dir <root>/<colmap_dir>/scene_mask_preview \
    --workers 16
```

Outputs: one `<frame>.png` per registered frame (left = original RGB, right = RGB with mask=0 regions blacked out), plus a `missing.txt` listing any frame whose RGB or mask was absent. Spot-check a handful of GIFs/PNGs across viewpoints — every object on the manipulation table should be cleanly blacked out. If a frame's "masked" side still shows the object, the mask isn't aligned with the RGB. If the masked-out region looks too tight (object visible at edges), the SAM2 mask is too loose for that demo — flag to user before training launches. Skip training and re-run segmentation for affected demos.

For very large datasets, pass `--sample 200` (or similar) to render a uniform-stride subset for a quick visual scan instead of all ~700+ frames.

### Polling rule

**Wakeups don't fire on this host. Poll inline with a bash `until` loop, don't ask the user to ping you.** Each check should also assert "the upstream tmux pane is still alive" so you fail loud rather than waiting forever on a dead preprocess job.

```bash
# Wait for merged.mp4 — preprocessing must reach merge_videos.py first.
ROOT=<root>
until [[ -s "$ROOT/merged.mp4" ]]; do
  if ! tmux has-session -t preprocess_<name> 2>/dev/null; then
    echo "preprocess tmux gone but merged.mp4 missing — aborting"; exit 1
  fi
  sleep 60
done

# Wait for scene_masks/ to be populated (segmentation must reach invert_masks).
COLMAP_DIR=scene_colmap   # or scene_colmap_cropped if center_crop_colmap
until [[ -d "$ROOT/$COLMAP_DIR/scene_masks" ]] && \
      [[ $(ls "$ROOT/$COLMAP_DIR/scene_masks" 2>/dev/null | wc -l) -gt 0 ]]; do
  if ! tmux has-session -t seg_<name> 2>/dev/null; then
    echo "seg tmux gone but scene_masks missing — aborting"; exit 1
  fi
  sleep 60
done
```

If preprocessing/segmentation isn't running yet, ask the user before launching anything yourself — staging the upstream pipeline is `preprocess-and-segment`'s job.

## Launching

Run inside a detached tmux session — COLMAP alone is 30–90 min on a 100-demo dataset, and the wild-gaussians training is 1–4 h.

### Stage 1: COLMAP only

```bash
SESSION=scene_colmap_$(basename <root>)
tmux new-session -d -s "$SESSION"
tmux send-keys -t "$SESSION" \
  "source ~/.bashrc && conda activate gsplat_wg && cd /home/ec2-user/pipeline-momasplat && \
   python run_scene_gsplat_with_gsam.py \
     --config <root>/configs/<name>.yaml \
     # NOTE: skip is overridden via env at launch — driver reads cfg['params']['skip']. \
     # Easiest path: write two thin configs (one per stage) OR temporarily edit skip in-place. \
   ; echo '--- colmap stage exit '\$?; exec bash" Enter
```

The driver reads `params.skip` from the merged YAML — there's no CLI flag to override it. Use the two thin configs (`<name>_colmap.yaml` and `<name>_gsplat.yaml`) that both `base_config:` the unified config; only `params.skip` differs between them. The example invocation above passes `--config <root>/configs/<name>_colmap.yaml`; Stage 2 swaps to `<name>_gsplat.yaml`.

The outer conda env only needs Python + yaml; the driver does `conda run -n <env>` per stage internally.

### Stage 2: gsplat + interpolation

After scene_masks is populated, launch the second config the same way:

```bash
SESSION=scene_gsplat_$(basename <root>)
tmux new-session -d -s "$SESSION"
tmux send-keys -t "$SESSION" \
  "source ~/.bashrc && conda activate gsplat_wg && cd /home/ec2-user/pipeline-momasplat && \
   python run_scene_gsplat_with_gsam.py --config <root>/configs/<name>_gsplat.yaml; \
   echo '--- gsplat stage exit '\$?; exec bash" Enter
```

### Stage 3: Depth-scale estimation

Before reporting the run done, compute the **gsplat-render-depth → metric scale** so downstream compositing (`reconstruct_scene_object_robot.py`, `render_cam_delta_nvs.py`) can correctly merge gsplat depth with robot/h5 metric depth.

Auto-discovers nav demos from `<root>/metadata.json` (`task_type == "nav"`), reads each one's source h5 via `demos[demo].source/source_demo`, maps local h5 frame `i` → global merged frame `true_start[demo] + i` (where `true_start = prev_demo.span_hi + 1`), and computes the median ratio of rendered depth ÷ tiago metric depth (in **metres**) across all common registered frames. The resulting `depth_scale` matches the meters-convention used by `reconstruct_scene_object_robot.py` (default 14):

```
metric_depth_m = rendered_depth / depth_scale
```

```bash
SESSION=depth_scale_$(basename $ROOT)
GSPLAT_DIR=$ROOT/gsplat_scene$SUFFIX     # same convention as eval below
CKPT=$(ls -d $GSPLAT_DIR/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1)
OUT_JSON=$ROOT/depth_scale.json
tmux new-session -d -s "$SESSION"
tmux send-keys -t "$SESSION" \
  "source ~/.bashrc && conda activate gsplat_wg && cd /home/ec2-user/pipeline-momasplat && \
   CUDA_VISIBLE_DEVICES=<free_gpu> python compute_depth_scale_nav.py \
     --root $ROOT --checkpoint $CKPT --output_json $OUT_JSON \
     2>&1 | tee $ROOT/scene_logs/$COLMAP_DIR/08_depth_scale.log; \
   echo '--- depth-scale exit '\$?; exec bash" Enter
```

Notes on flags / behavior:
- Skip-listed nav demos (those in `<root>/skip_demos.json`) automatically yield 0 registered overlap and contribute nothing — that's expected.
- The script asserts h5 stores depth as **int16 mm** (current preprocessing convention). If a future dataset stores `float32 m`, drop the `metric_mm / 1000.0` conversion line and the `< 9.0` mask threshold reverts to `< 9000` semantics. Don't silently ship — fix the script and update this skill.
- Render speed is ~6–10 fps on a single GPU; 800–1000 common frames typically finish in 2–3 minutes.
- The "looks-wrong-by-1000×" debugging loop has been hit before: if the reported `depth_scale` comes out near `0.0125` instead of `~12.5`, the metres conversion was skipped — verify the script's `metric_mm / 1000.0` line is intact. Don't store the mm-convention number; downstream tools default to meters.

After it finishes, **persist the value into `params.depth_scale` of unified_config.yaml** so future tooling picks it up automatically. The JSON also keeps per-demo medians + checkpoint provenance for re-derivation.

```bash
DS=$(jq -r '.depth_scale' $OUT_JSON)
# Hand-edit configs/unified_config.yaml to set: params.depth_scale: <DS>
# (or use sed/yq if you prefer scripted updates — but verify the diff)
```

### Stage 4: Evaluation (render_scene_train_set.py)

Once gsplat training reports success — verify via `tmux capture-pane`, exit code, and the existence of `<root>/gsplat_scene<colmap_dir_suffix>/checkpoint-<N>` — run the eval renders. This is what proves the splat actually trained well; don't report the run "done" without it.

The eval script takes a colmap dir, a nerfbaselines checkpoint, the source images, and an output dir. It produces three deliverables:

| Output | What it tells you |
|--------|-------------------|
| `train_renders/` | Per-training-image renders. Compare side-by-side with originals — if blurry or full of floaters, training is bad. |
| `orbit_gifs/<stem>_orbit.mp4` | Look-at orbit sweeping ±`orbit_angle°` around `orbit_axis` at `orbit_radius` units forward. Reveals depth/parallax errors. |
| `offset_gifs/<stem>_offset.mp4` | Pure lateral camera translation sweep. Reveals near-view geometry quality (close objects vs background). |
| `collages/<stem>_collage.mp4` | Orbit \| offset side-by-side per camera (unless `--no_collage`). |

Pick the **latest checkpoint dir** under `<root>/gsplat_scene<colmap_dir_suffix>/`:

```bash
ROOT=<root>; SUFFIX=<colmap_dir_suffix>   # "" if no center-crop / homo / suffix
GSPLAT_DIR=$ROOT/gsplat_scene$SUFFIX
CKPT=$(ls -d $GSPLAT_DIR/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1)
[[ -z "$CKPT" ]] && { echo "no checkpoint under $GSPLAT_DIR — gsplat stage failed?"; exit 1; }

COLMAP_DIR=scene_colmap$SUFFIX     # e.g. scene_colmap, scene_colmap_cropped, scene_colmap_homo95
STEM=merged$( [[ "$SUFFIX" == *_cropped* ]] && echo _cropped )
IMAGES_DIR=$ROOT/shared_frames_$STEM

EVAL_OUT=$ROOT/scene_eval$SUFFIX
mkdir -p $EVAL_OUT
```

Launch in the same tmux session shape used for the training stages:

```bash
SESSION=scene_eval_$(basename $ROOT)
tmux new-session -d -s "$SESSION"
tmux send-keys -t "$SESSION" \
  "source ~/.bashrc && conda activate gsplat_wg && cd /home/ec2-user/pipeline-momasplat && \
   CUDA_VISIBLE_DEVICES=<gpu_id> python render_scene_train_set.py \
     --colmap_dir $ROOT/$COLMAP_DIR/colmap \
     --checkpoint $CKPT \
     --images_dir $IMAGES_DIR \
     --out_dir $EVAL_OUT \
     --orbit_frames 30 --orbit_angle 30 --orbit_axis world_y --orbit_radius 3.0 \
     --offset_frames 30 --offset_horiz 2.0 --offset_vert 2.0 \
     --last_n 50 --sampling_rate 1 --save_frames \
     2>&1 | tee $ROOT/scene_logs/$COLMAP_DIR/07_eval_render.log; \
   echo '--- eval stage exit '\${PIPESTATUS[0]}; exec bash" Enter
```

Notes on flags:
- `--colmap_dir` is the dir **containing `sparse/`** — i.e. `<root>/<colmap_dir>/colmap`, not the parent. The script auto-probes `sparse/1` first (BA model), then `sparse/0`, then `sparse/`.
- `--last_n 50` keeps the orbit/offset render time bounded — full-train orbit on a 100-demo dataset is overkill for a sanity check. Bump or set `-1` (all cameras) if the user wants thorough.
- `--skip_train` is a useful fast path if you only want orbit/offset GIFs (eval-only sanity check). Default flow renders train_renders too because that's the highest-signal artifact.
- `--orbit_axis` defaults to `world_y` here (matches `documentation.md:643` reference invocation). For datasets where the camera looks down-from-overhead, try `camera_right` or `world_z` to avoid degenerate sweeps.
- `--save_frames` writes per-frame PNGs alongside each MP4 — useful for stitching custom eval comparisons later.

Per-stage skip support: each output dir is created lazily, so re-running with `--skip_train` after a successful train pass just refreshes the orbit/offset GIFs without redoing the heavy `train_renders/`. There's no per-camera resume — partial GIFs from a killed run get overwritten on the next launch.

### Stage 5: Sim3 transformation fit (fit_sim3_umeyama_fk.py)

Fits the global `(R, T)` between **sim-world** (FK-derived from h5 base + head joints) and **COLMAP** cam centers, with scale fixed at the just-computed `depth_scale`. Output `<root>/sim3.json` is consumed by `render_cam_delta_nvs.py` and other downstream tools.

**Important quirks:**
- The script expects `--scene_poses` to be an npz with `camtoworld` + `frame_indices`. The interpolation step (`scene_poses_interpolated.npz`) may be too sparse (e.g., only colmap_end of each demo). When that's the case, build a **dense pose npz from the COLMAP sparse model directly** — every registered image gets a cam pose entry. This is the canonical input for the fit; `scene_poses_interpolated.npz` is for downstream interpolation only.
- The script reads h5 `obs/base + obs/head_joints + obs/torso` per demo. **Nav demos lack these fields and are silently skipped.** Only man demos contribute pairs.
- Within a man demo, base typically stays static (manipulation is fixed-base), so a demo's per-frame contributions cluster at one cam position. The fit relies primarily on **cross-demo anchor diversity** (different demos at different viewpoint locations).
- Default `--frame_stride 5` filters which in-window frames are checked; for sparse pose inputs only those whose offset from `il_start` is a multiple of `frame_stride` get picked up. **Use `--frame_stride 1`** so every demo contributes its anchor frame.
- The script's anchor lookup tries `man_start` first; the codebase falls back to the nearest registered frame in `[man_start, man_end]` when sparse inputs don't include the exact `man_start`.

```bash
# Extract a dense COLMAP-poses npz first (one-shot helper; lives in utility_scripts/ or inline):
conda run -n fastvggt python -c "
import pycolmap, numpy as np
m = pycolmap.Reconstruction('<root>/<colmap_dir>/colmap/sparse/0')
fi, c2ws, names = [], [], []
for img in m.images.values():
    stem = img.name.replace('.png','')
    try: f = int(stem)
    except: continue
    R = img.cam_from_world.rotation.matrix(); t = img.cam_from_world.translation
    c2w = np.eye(4); c2w[:3,:3] = R.T; c2w[:3,3] = -R.T @ t
    fi.append(f); c2ws.append(c2w); names.append(img.name)
ord_ = np.argsort(fi)
np.savez('<root>/<colmap_dir>/scene_poses_colmap_dense.npz',
         camtoworld=np.array([c2ws[i] for i in ord_]),
         frame_indices=np.array([fi[i] for i in ord_]),
         image_names=np.array([names[i] for i in ord_]))
"

# Then fit:
conda run -n gsplat_wg python fit_sim3_umeyama_fk.py \
  --scene_poses    <root>/<colmap_dir>/scene_poses_colmap_dense.npz \
  --start_stop_json <root>/global_start_end_frames.json \
  --h5_demo_dir    <h5_dir>                             # often <root>'s sibling /mnt/efs/<name>/ \
  --cam_offset_json /home/ec2-user/3dmoma-action-generation/cam_offsets/cam_offset_26th_feb.json \
  --delta_scale    <depth_scale from depth_scale.json> \
  --frame_stride   1 \
  --out_json       <root>/sim3.json
```

Expected output: `[iter N] pairs=K demos=K rms=~2 mm` after 2–3 iterations converging. RMS of 1–5 mm is healthy; RMS > 20 mm hints the cam_offset_json is wrong for this rig or the depth_scale is off.

**Save the fit to EFS:** `cp <root>/sim3.json /mnt/efs/<dataset>_processed/sim3.json` so downstream tools that read the EFS canonical path pick it up.

### Stage 6: Generation config authoring

Produce `configs/generation_config_<task_name>.yaml` by translating the unified config into the flat schema `render_cam_delta_nvs.py` expects. **Don't run obj-gsplat from this skill** — query for any existing model outputs and embed them as `object_sources`. If none exist, write the file with an empty list + TODO comment.

Steps:

1. **Discover obj-gsplat models** under `<root>`:
   ```bash
   ls -d <root>/object_gsplat_results_*_obj_<idx>_* 2>/dev/null
   ```
   For each, the corresponding filter-output dir is `<root>/filtered_obj_<idx>_*_all_<iou>/`. Inside that, the interp poses are at `obj_poses_interpolated_smooth.npz`. The final checkpoint is `ckpts/ckpt_<max_iter>_rank0.pt` (typically `39999` or `59999`).

2. **Pick the demo list** = the **union of demos across all object models' `sparse_ba/demo_names.json`** (the demos VGGT actually registered for at least one obj-gsplat model — i.e., demos with a valid object pose chain). Strip nav demos (those won't have manipulation rollouts). NOT the demos with scene-COLMAP coverage — many scene-registered demos won't have object-pose registration.

3. **Derive the path block** from unified_config:
   - `scene_checkpoint`: `<input_dir>/gsplat_scene<suffix>/checkpoint-<final_iter>`
   - `scene_colmap_dir`: `<input_dir>/scene_colmap<suffix>/colmap`
   - `scene_images_dir`: `<scene_colmap_dir>/masked_train_images` (if not built yet, leave the path and add a TODO to derive from `shared_frames_merged` + `scene_masks`)
   - `scene_poses`: `<input_dir>/scene_colmap<suffix>/scene_poses_interpolated.npz`
   - `h5_demo_dir` / `source_h5_dir`: the raw-h5 dir (parent of `input_dir`'s processed_il_data, typically `/mnt/efs/<dataset>/`)
   - `start_stop_json`: `<input_dir>/global_start_end_frames.json`
   - `ik_start_end_json`: `<input_dir>/start_end_frames.json`
   - `intrinsics_json`: `<input_dir>/intrinsics.json` (copy to EFS canonical if needed)
   - `il_frames_dir`: `<input_dir>/il_frames_padded`
   - `sim3_json`: `<input_dir>/sim3.json` (or EFS counterpart)
   - `delta_scale` / `depth_scale`: from `unified_config.params.depth_scale`

4. **Renderer/sampler/IK knobs:** inherit defaults from an existing template (e.g., `generation_config_drawer.yaml`); flag `proj_reject_u_range` / `proj_reject_v_range` / `min_cam_centroid_xy` for workspace-specific tuning.

5. **`cam_offset_json`:** `cam_offset_26th_feb.json` is the default rig calibration; use `cam_offset_mar_12_tuned.json` only if the rig was re-calibrated after Mar 12.

6. **Output dirs:** convention is `<scratch>/<dataset>_data_gen_out` (local) + `/mnt/efs/<dataset>_data_gen_out` (EFS). Make `ik_root_out_dir` = `efs_out_dir`.

Done — the resulting `generation_config_<task_name>.yaml` lives at `configs/`. If `object_sources` is empty, the user can fill it later when obj-gsplat completes externally without re-running scene-gsplat.

## Monitoring

```
/loop 15m tmux capture-pane -t scene_gsplat_<name> -p -S -60
```

Per-stage log tails:

```bash
tail -f <root>/scene_logs/<colmap_dir>/04_scene_colmap.log         # COLMAP
tail -f <root>/scene_logs/<colmap_dir>/05_nerfbaselines_train.log  # wild-gaussians
tail -f <root>/scene_logs/<colmap_dir>/06_interpolation.log        # pose interp
tail -f <root>/scene_logs/<colmap_dir>/07_eval_render.log          # eval renders
tail -f <root>/scene_logs/<colmap_dir>/08_depth_scale.log          # depth-scale estimation
```

Stage hints from the pane tail:
- `>>> Executing in [colmap-env] @ /data/sateesh/3D-moma/epic-fields-code` → COLMAP running.
- `>>> Executing in [wg] @ <root>` → nerfbaselines train (the long one; watch for `Iteration` lines).
- `>>> Executing in [fastvggt] @ <root>` running `interpolate_frames_*` → interpolation.

## Verification

After all three stages exit cleanly:

```bash
ROOT=<root>; COLMAP_DIR=scene_colmap   # or scene_colmap_cropped[_homoNN][_<suffix>]

# COLMAP outputs
ls $ROOT/$COLMAP_DIR/colmap/sparse/      # expect "0" or "1" subdir
ls $ROOT/$COLMAP_DIR/colmap/images | wc -l

# gsplat outputs
ls $ROOT/gsplat_scene*/                   # nerfbaselines training output (checkpoints, renders)
ls -d $ROOT/gsplat_scene*/checkpoint-*    # final checkpoint dirs

# interpolated poses
ls $ROOT/$COLMAP_DIR/scene_poses_interpolated.npz

# eval renders
ls $ROOT/scene_eval*/train_renders | wc -l    # ~ frame count
ls $ROOT/scene_eval*/orbit_gifs/*.mp4         # one per sampled training camera
ls $ROOT/scene_eval*/offset_gifs/*.mp4
ls $ROOT/scene_eval*/collages/*.mp4           # unless --no_collage was passed

# depth-scale
cat $ROOT/depth_scale.json                    # depth_scale + per-demo medians
grep -E "^  depth_scale:" /home/ec2-user/pipeline-momasplat/configs/unified_config.yaml

# end-to-end timing
cat $ROOT/scene_logs/$COLMAP_DIR/summary.txt
```

Reportable to the user:
- COLMAP registered frames (tail of `04_scene_colmap.log`)
- wandb run URL (printed by the wild-gaussians driver, visible in `05_nerfbaselines_train.log`)
- Final iteration count + final loss (tail of `05_nerfbaselines_train.log`)
- Whether `scene_poses_interpolated.npz` was produced
- Eval output dir + counts of train_renders / orbit_gifs / offset_gifs (one or two MP4 paths to spot-check)
- Depth-scale (`depth_scale.json` median + per-demo medians) and confirmation that `params.depth_scale` was written into `unified_config.yaml`
- Total wall time (`summary.txt` last line)

## Resume support

The driver auto-skips per stage if outputs already exist:

| Stage | Auto-skip condition | Manual override |
|------|---------------------|-----------------|
| center_crop | `<root>/merged_cropped.mp4` exists | `skip: "colmap"` to skip the parent |
| COLMAP | `<root>/<colmap_dir>/colmap/` non-empty | `skip: "colmap"` |
| gsplat training | none — always re-runs | `skip: "gsplat"` |
| interpolation | none — always re-runs | `skip: "interpolation"` |

So the chained workflow is safe to re-run end-to-end after a transient failure: COLMAP will short-circuit if it already finished, gsplat will pick up from scratch (or from `params.checkpoint` if you pin one).

## Common issues

| Symptom | Cause / fix |
|---------|-------------|
| `scene_masks not found at <colmap_dir>/scene_masks` | Polling logic fired the gsplat stage too early, or segmentation's `invert_masks` step failed. Re-check `<root>/scene_logs/segmentation/03c_invert_masks.log`. |
| COLMAP step skipped unexpectedly | `<root>/<colmap_dir>/colmap/` exists from a prior run. Either accept the existing model, or `rm -rf` it (confirm with the user — it's destructive). |
| `nav_demo` is None and COLMAP picks a man demo as anchor | `metadata.json` missing or empty `nav` set. Ask the user which demo is the navigation pass and pass it explicitly. |
| nerfbaselines OOM | drop `data_factor` or pick a GPU with more memory. Don't naïvely add more GPUs — the driver doesn't shard across them. |
| Interpolation crashes on `colmap/sparse/1` not found | COLMAP only produced `sparse/0`. The interpolation script reads `colmap_subdir` from `data.colmap_subdir` (default `colmap`); the model selection within is downstream and can sometimes need a manual hint. |
| `merged.mp4` missing 60+ minutes after preprocess started | preprocessing is stuck before step 4. Check `<root>/scene_logs/preprocessing/04_merge_videos.log`. Don't extend the polling loop indefinitely — bail and tell the user. |
| eval `FileNotFoundError: No COLMAP sparse model found under …` | Wrong `--colmap_dir` — pass `<root>/<colmap_dir>/colmap` (the dir containing `sparse/`), not the `<colmap_dir>` itself or the gsplat output dir. |
| eval renders look black/empty | Checkpoint is from a too-early iteration (passed wrong `--checkpoint`), or `--images_dir` doesn't match the COLMAP model's image set (cropped vs. uncropped — `shared_frames_merged_cropped/` for `center_crop_colmap: true`). |
| eval orbit GIF degenerate (camera flips / no parallax) | `--orbit_axis` is parallel to the camera forward. Switch to a different axis from `world_y / world_z / world_x / camera_up / camera_right`; the script falls back to camera-right when forward ≈ rotation axis but the result is rarely useful. |
| eval crashes inside `wildgaussians.datasets.colmap` | Module not on path → wrong env. The eval driver needs `gsplat_wg`/`wg` (same env as `nerfbaselines_train`), NOT `gsplat3` or `fastvggt`. |
| `depth_scale` ~0.0125 (1000× too small, downstream renders crash or look black) | `compute_depth_scale_nav.py` skipped the `metric_mm / 1000.0` conversion, leaving the ratio in the mm convention while downstream tools assume metres. Re-run with the metres conversion intact. The reasonable range is ~5–20 (`reconstruct_scene_object_robot.py` defaults to 14). |
| All nav demos report "0 registered overlap" | The `true_start[demo] = prev_demo.span_hi + 1` mapping doesn't match this dataset's merge convention. Sanity-check by printing `gse[demo][3] - true_start[demo] + 1` against the nav h5's frame count — they should match exactly. If not, the merge pipeline changed and the script needs an updated frame-mapping. |
| `tiago_head_depth` missing from h5 (script logs `[SKIP] demo_NN`) | The source dataset wasn't recorded with the depth camera — common for older/teleop-only collections. Skip those demos; if NONE have depth, the depth-scale stage is impossible and you must hand-set `params.depth_scale` from a prior dataset (or default to 14). |

## Output structure

```
<root>/
  configs/
    <name>_colmap.yaml         # skip: "gsplat interpolation"
    <name>_gsplat.yaml         # skip: "colmap"
  merged.mp4                   # produced by preprocess-and-segment
  global_start_end_frames.json
  metadata.json
  shared_frames_merged/        # COLMAP-extracted RGBs (or shared_frames_merged_cropped/)
  <colmap_dir>/
    colmap/
      sparse/{0,1}/            # COLMAP sparse model
      images/
      database.db
    scene_masks/               # produced by segmentation invert_masks (NOT this skill)
    scene_poses_interpolated.npz
  gsplat_scene<colmap_dir_suffix>/   # nerfbaselines training output
    checkpoint-<N>/                  # nerfbaselines checkpoint dirs (eval picks latest)
    output.zip                       # nerfbaselines packaged result
  scene_eval<colmap_dir_suffix>/     # render_scene_train_set.py outputs
    train_renders/                   # one PNG per training image
    orbit_gifs/                      # <stem>_orbit.mp4 (and _orbit_frames/ if --save_frames)
    offset_gifs/                     # <stem>_offset.mp4
    collages/                        # <stem>_collage.mp4 (unless --no_collage)
  depth_scale.json                   # depth_scale (median, mean, std) + per-demo medians + checkpoint provenance
  scene_logs/
    <colmap_dir>/
      04_scene_colmap.log
      05_nerfbaselines_train.log
      06_interpolation.log
      07_eval_render.log
      08_depth_scale.log
      run_config.yaml
      summary.txt
```

The `depth_scale` value also lands at `params.depth_scale` in `configs/unified_config.yaml` (manual write — keep diffs reviewable).
