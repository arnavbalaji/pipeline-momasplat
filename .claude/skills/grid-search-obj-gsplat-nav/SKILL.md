---
name: grid-search-obj-gsplat-nav
description: Use when the user wants to find the best demo subsets for object-VGGT reconstruction per viewpoint, including a fixed navigation demo, using (1) a K=1 nav-comparison sweep to pick the best nav demo, (2) auto-seed = all demos with single-demo pct_above_1.1 >= 1.0%, then (3) a greedy K-growth grid search producing N disjoint models per viewpoint (N is a user-set parameter, default 4). Triggers include "grid search with nav", "find best demos with navigation", "obj-gsplat grid search nav", "pick nav demo and grow", "build 4 models per viewpoint", or pointing at a preprocessed dataset and asking which demos to combine.
---

# grid-search-obj-gsplat-nav

Builds on the [run-object-gsplat](../run-object-gsplat/SKILL.md) and [grid-search-obj-gsplat](../grid-search-obj-gsplat/SKILL.md) skills. Differs in that **every VGGT run includes a fixed navigation demo**, and the seed for the K-search is selected automatically from a single-demo goodness pass — not hand-picked.

## What it does (4-stage workflow)

For one viewpoint (default `view1`):

### Stage 0 — Pre-flight checks

Required artifacts under `<root>/`:
- `il_frames_padded/merged_demos_0/{rgb,masks_0,masked_rgb_0,images_rgba_0}/`
- `scene_colmap/colmap/sparse/0/` (or `0` symlinked from `scene_colmap_homo0.96/colmap/sparse/0`)
- `intrinsics.json`
- `global_start_end_frames.json`
- `metadata.json` (rich format with `task_type` field)
- `skip_demos.json` (per-dataset)

Plumb intrinsics from a sibling dataset if missing (only when cameras are unchanged):
```bash
ln -sf <sibling>/output/intrinsics.json <root>/intrinsics.json
```

### Stage 1 — Single-demo goodness sweep × all nav candidates

For each nav demo `N` in the viewpoint's nav set (e.g. `nav_view1` or `nav_may_15`), and for each man demo `M`:

1. Build one shared filter run with `man_demos = [all man demos]` + `nav_demo = [N]`, with `skip_median_filter: true`, `nav_min_area_ratio: 0`, `nav_last_n: 100`, `nav_stride: 2`, `post_filter_stride: 1`. One filter pass produces ~2000 man frames + ~10–60 nav frames.
2. Hardlink that shared filter output into 24 per-demo dirs `filtered_obj_0_<view>_d<M>_nav<N>_all_0.94/` (one per `M`).
3. Run **VGGT no-BA** for each pair `(M, N)` with `demo_names_vggt: [demo_M, demo_N]`, `use_ba: false`, `abs_conf_thresh: 1.1`. Each run writes `goodness.json` with `n_above_1_1`, `pct_above_1_1`, `hist_edges`, `hist_counts`.
4. **For each candidate nav demo**, count how many man demos hit `pct_above_1_1 ≥ 1.0%`. The nav demo with the **highest count** wins.

This stage is parallelisable across GPUs. Use the queue launcher with per-GPU script files (NOT a single mega-`&&`-chained command — that overflows tmux send-keys). See [Common pitfalls](#common-pitfalls) below.

### Stage 2 — Choose seed (the differ from the no-nav variant)

The seed for the K-growth step is **automatic, not hand-picked**:

- **Default**: take all man demos with `pct_above_1_1 ≥ 1.0%` under the winning nav demo (from Stage 1). Sort by pct desc. Use this whole set as the seed (i.e. the K-search starts from this fixed base and only adds more disjoint demos).
- **If the resulting seed already exceeds the frame budget** (400 frames default), trim from the bottom (lowest pct first) until it fits.
- **Override**: user can pass `--seed demo_X demo_Y …` to skip this step.

### Stage 3 — K-greedy grid search

Same as the no-nav variant but every run includes the winning nav demo:

- One shared "all24+nav" filter run produces ~2000 + N_nav frames.
- For each model in `--num-models` (default 4):
  - Start with `seed` (from Stage 2) + nav.
  - K=current_size+1: for every remaining man demo `C` not yet in any model's `added` and not in seed and `cur_frames + FRAME_COUNTS[C] ≤ budget`, run VGGT no-BA with `demo_names_vggt = [seed + added + C, nav]`.
  - Pick best by `pct_above_1_1`; if best ≥ `--min-pct` (default 0.8), accept and grow.
  - Else stop the model.
- 4 disjoint added sets across models.

### Stage 4 — Per-model BA + sim3 alignment

When each model finalises:

- Auto-launch BA on a separate GPU (default `BA_GPU=0`).
- BA config: `skip: filter gsplat` (sim3 NOT skipped), `use_ba: true`, `nav_demo: ['<winning_nav>']` (required for sim3), `abs_conf_thresh: 1.05`.
- sim3 step (`estimate_sim3_from_cameras.py`) uses the winning nav demo's frames to align object COLMAP cameras to scene COLMAP.

### Stage 5 — Final-stage gsplat training + interpolated poses (per model)

After Stage 4 (BA + sim3) completes per model, launch the full pipeline (gsplat + interpolate) on the finalized subset:

- New output dir with a distinct suffix (e.g. `_<model>_abs11_40k`), hardlinked `images/` + `images_cropped/` from the shared filter.
- Config: `skip: filter` (run vggt → sim3 → gsplat → interpolate), `use_ba: true`, `nav_demo: ['<winner>']`, `abs_conf_thresh: 1.1` (looser than 1.05; matches the K-search goodness metric), `max_steps: 40000`, `data_factor: 1`.
- Produces `obj_poses_interpolated.npz` (consumed downstream by reconstruct_scene_object_robot) and `<object_result_dir>_iou_<iou>_obj_0__<suffix>/` containing the trained gsplat (ckpts/, ply/, videos/).
- Parallelise across GPUs if multiple models; serial-queue if same GPU.

### Stage 6 — Aggregate registered_models.json

After Stage 5 for all models, write `<root>/registered_models.json` listing each model with:

- `label`, `subset_man`, `nav`, `iou`
- `ba_dir` (path), `sparse_ba_exists`, `sparse_aligned_exists`
- `interpolated_npz` (paths)
- `gsplat_result_dirs` (paths)
- `sim3` ({scale, cam_err_mean, cam_err_median, pcd_rms})
- `gsplat_final` ({psnr, ssim, lpips, num_gs}) — parsed from last eval line in `pipeline_logs/07_gsplat_trainer.log`
- `reg_cams`, `num_3d_pts` (from `pycolmap.Reconstruction(sparse_ba)`)
- `status` = "complete" if `obj_poses_interpolated*.npz` exists, else "training" / "pending"

This JSON is the consumable handoff to downstream stages.

### Stage 7 — Filter to "accepted" + write to unified config

1. **Apply acceptance thresholds** (from Stage 0 inputs):
   - sim3 PCD RMS ≤ threshold (default 5.0)
   - sim3 cam center err mean ≤ threshold (default 0.15)
   - gsplat final PSNR ≥ threshold (default 24.0)
   - `reg_cams ≥` threshold (default 50)
   - Any model that fails one or more: drop from accepted list, but **keep its files** unless the user says rm.
2. **Surface a table** showing pass/fail per model with reasons (e.g. `M3: FAIL (pcd_rms=16.80 > 5.0)`).
3. **Append accepted models** to the unified config under `data.selected_obj_gsplat.obj_<object_index>.<view_label>` where `view_label` is `view<N>` for the first model, `view<N>_modelB`, `view<N>_modelC`, … for subsequent disjoint models of the same viewpoint (or `view<N>_d<N>_only` for single-demo runs). Each entry includes:

```yaml
view1:                                     # or view1_modelB, etc.
  run_suffix: <gridnav_..._iou094 or similar>
  config_tag: <human-readable label, e.g. M0_iou094_4demo>
  demos: [<man_demos>]
  nav_demo: <nav>
  iou_threshold: <iou>
  nav_stride: <stride>
  filter_dir: <abs path to filtered_obj_0_...>
  config_path: <abs path to obj_config_...yaml>
  gsplat_model_dir: <abs path to object_gsplat_results_...>
  metrics:
    n_registered: <int>          # = reg_cams from pycolmap
    n_3d_pts: <int>
    cam_err_mean: <float>
    cam_err_median: <float>
    pt_err_mean: <float>         # = sim3 PCD RMS
    pt_err_median: <float>       # = sim3 PCD median (use same field if median unavailable)
    psnr: <float>
    ssim: <float>
    lpips: <float>
    num_gs: <int>
```

4. **Important**: append by writing a YAML block at the end of `params:` (the unified config's selected_obj_gsplat lives under `params:` in current format; check the file before deciding where to insert). Use Python yaml.safe_load + dump to do this safely; or append a hand-formatted block if a yaml round-trip is too disruptive. Don't rewrite the whole file.

### Stage 8 — Optional: copy accepted models to EFS

When the user asks (e.g. "copy registered models to <efs_dir>"):
- Copy `registered_models.json` to `<efs_dir>/`.
- For each accepted model, rsync the BA dir (excluding bulk `images/`, `images_cropped/`, `images_rgba/`) and the gsplat result dir to `<efs_dir>/obj_gsplat_models/`.
- Always wrap the copy in its own tmux session + Monitor (per [[feedback_every_launch_needs_monitor]]).

## Code

Three orchestrator/helper scripts live at repo root:

- `grid_search_goodness_no_ba_nav.py` — v3-style orchestrator (hardcoded v3 paths)
- `grid_search_goodness_no_ba_nav_v4.py` — v4 clone (hardcoded v4 paths)
- `eval_custom_colmap.py` (in Fastvggt) — emits `goodness.json` with `n_above_1_1`, `pct_above_1_1`, `hist_edges`, `hist_counts`, and supports `--abs_conf_thresh` + `--max_frames`.

To productionise, the orchestrator should be parameterised on `--root-dir` rather than hardcoded paths; right now copy + sed for new datasets.

## Quick reference

| Step | Script / action | Notes |
|------|-----------------|-------|
| K=1 sweep filter | `run_object_gsplat.py --config <filter_only.yaml>` with `nav_demo: ['<N>']`, `skip: vggt sim3 gsplat` | One per candidate nav `N` |
| K=1 sweep VGGT | `launch_obj_gsplat_queue.sh` over per-`(M, N)` configs | Skip filter via `skip: filter sim3 gsplat`; hardlinked images |
| Aggregate | Read `goodness.json` per run; count `pct ≥ 1.0` per nav | Winner = max count |
| Build seed | Pick all demos with `pct ≥ 1.0` under winning nav | Trim if over budget |
| Grid orchestrator | `grid_search_goodness_no_ba_nav_v4.py --seed <auto> --nav-demo <winner> --num-models 4 …` | Resumable via history JSON |
| Per-model BA + sim3 | Auto via `launch_ba_run` in orchestrator | Writes `nav_demo: ['<N>']` and `skip: filter gsplat` to the YAML |

## Inputs to collect from the user

**Ask these UP FRONT before doing any other work.** Don't infer the config path from the dataset name — the user keeps the unified config in `/home/ec2-user/pipeline-momasplat/configs/` and the path is sometimes non-obvious (e.g. `unified_config_v4.yaml`, `unified_config_faucet.yaml`).

1. **Dataset root** (required) — e.g. `/home/ec2-user/pipeline_scratch/<dataset>/output/`.
2. **Unified config path** (required) — e.g. `/home/ec2-user/pipeline-momasplat/configs/unified_config_<dataset>.yaml`. After acceptable models are produced (Stage 7 below), this skill writes their `selected_obj_gsplat.obj_<idx>.<viewN_label>` entries into that file. Ask for this at the start; don't guess.
3. **Viewpoints** (required, can be `all` or a list e.g. `view1 view2 view3`). The full workflow runs **independently per viewpoint**: each gets its own Stage 1 nav-selection sweep, Stage 2 seed pick, Stage 3 grid search, and Stage 4 per-model BA + sim3.
4. **Models per viewpoint** (parameter, default `4`) — number of disjoint K-greedy models to produce for each viewpoint.
5. **Acceptance thresholds** (defaults; offer to override at start):
   - **Registered cameras ≥ 50% of input frames** (computed as `reg_cams / vggt_input_frame_count`; the latter parsed from `pipeline_logs/02_vggt_colmap.log` line `Final frame count passed to VGGT:`)
   - **sim3 scale > 0.1** (rules out degenerate alignments where Huber refinement collapses scale toward zero — e.g. v4 M3 hit 1e-5)
   - **sim3 PCD RMS < 4.0** (proxy for 3D alignment quality; PCD RMS scales with sim3 scale, so use this together with the scale floor — both must hold)
6. **Nav candidates** (default = all nav demos in `metadata.json` whose `viewpoint` field matches `nav_<view>` or the dataset-wide nav set like `nav_may_15`).
4. **Object index** (default `0`).
5. **IoU threshold** (default `0.94`).
6. **Frame budget** (default `400`).
7. **min_pct floor** (default `0.8`) — K-growth stops when no candidate ≥ this.
8. **num-models** (default `4`).
9. **abs_conf_thresh** (default `1.1` for goodness measurement, `1.05` for BA).
10. **BA GPU** (default `0`). Search GPUs (default `[1, 2]` to avoid bbox_editor on `0` and scene-gsplat on `3`).

## Output structure

```
<root>/
  filtered_obj_0_<view>_all24_nav<N>_shared_all_0.94/         # Stage 1: shared filter
    images/  images_cropped/  pipeline_logs/
  filtered_obj_0_<view>_d<M>_nav<N>_all_0.94/                  # Stage 1: per-(M,N) VGGT
    images/ (hardlinks)  goodness.json  sparse_no_ba/
  vggt_demo_names_<view>_d<M>_nav<N>.json
  configs/obj_config_v<view>_d<M>_nav<N>.yaml
  grid_search_history_<view>_nav<N>.json                       # Stage 3: K-search history
  filtered_obj_0_gridnav_m<m>_s<s>_<C>_all_0.94/               # Stage 3: per-candidate
    goodness.json  sparse_no_ba/
  filtered_obj_0_gridnav_model<m>_ba_all_0.94/                 # Stage 4: per-model BA + sim3
    sparse_ba/  sparse_aligned/  sim3_results/  goodness.json
```

## Common pitfalls

1. **`launch_obj_gsplat_queue.sh` can produce mega-`&&` commands that overflow tmux send-keys** → write per-GPU runner `.sh` files and `tmux send-keys "bash <script>; …"` instead.
2. **GPU 0 may host long-running UI servers** (e.g. `bbox_editor_app`) — leave it for BA/single jobs; route search candidates to GPUs `[1, 2]` (or `[1, 2, 3]` when scene-gsplat isn't running).
3. **scene_colmap path mismatch**: if dataset uses `scene_colmap_homo0.96/`, symlink `scene_colmap/colmap/sparse/0 → scene_colmap_homo0.96/colmap/sparse/0` so the BA validator passes.
4. **`nav_demo: []` in BA YAML** prevents sim3 from running. Always set `nav_demo: ['<winner>']` when BA has `skip: filter gsplat`.
5. **`use_ba` key presence vs truthiness**: in `run_object_gsplat.py:300`, BA was being added whenever the YAML had `use_ba: false` because `"use_ba" in m` was True. Patched to `m.get("use_ba")`. Verify this when copying configs.
6. **VGGT 400-frame cap** in `eval_custom_colmap.py:536` is now configurable via `--max_frames` (uniform-subsamples instead of head-truncating). Set `params.vggt_max_frames` accordingly; `9999` disables.
7. **Stale goodness.json caching**: `run_one()` returns cached results if `goodness.json` exists in the output dir. When changing seed/candidate logic, delete the affected `gridnav_m<m>_s<s>_*` dirs first (with confirmation per [[feedback_destructive_ops_strict]]).
8. **Destructive ops require explicit confirmation** — list paths/sessions before any `rm`, `mv`, `kill`, or overwrite; pivots do NOT imply consent ([[feedback_destructive_ops_strict]]).

## Empirical findings (v3 + v4)

- **Picking nav by max-pct-≥-1 count beats picking by largest object area**: on v3, demo_79 (59 registered, smaller object) yielded more usable nav frames than demo_81 (16 registered, larger object). On v4, demo_77 produced 11 demos at pct≥1.0 vs demo_78's 1.
- **Greedy K-search with nav** typically stops at K=4–5 within a 400-frame budget when nav adds ~30–50 frames. Models become 4–5 man demos + 1 nav.
- **Top-by-single-demo-goodness does not maximise combined-VGGT goodness**: e.g. v3 K=4 best was top3+demo_8 (single-demo pct only 0.15%, but combined 1.48%). The greedy search routinely picks complementary demos over highest-single-demo ones.
- **BA with sim3 aligned**: on v4 Model 0 ({5,9,16,20}+nav77 @ 398 frames), 28 common scene-object frames → sim3 scale=9.03, camera center error mean 0.062 / median 0.048, 15,570 point pairs RMS=1.43.
- **abs_conf_thresh sweep**: looser thresholds (1.02–1.05) keep more BA points; the 1.5 cap in `eval_custom_colmap.py` no longer fires when `--abs_conf_thresh` is set.

## Operating mode (proactivity)

Once a sweep is in flight:
- Monitor via `tail -F /tmp/grid_search_<sess>.log | grep --line-buffered '=== model|best=|FAILED|< min'` armed as a persistent Monitor task.
- Surface model finalisations + best-pick rows back to the user; don't narrate every candidate.
- Do **not** kill in-flight runs, rename output dirs, or wipe history without listing the affected paths/sessions and getting explicit confirmation (see [[feedback_destructive_ops_strict]]).
- BA failures (OOM, missing `nav_demo`) are common — diagnose from `pipeline_logs/02_vggt_colmap.log` and `05_estimate_sim3.log`, propose a fix, and ask before retrying.
