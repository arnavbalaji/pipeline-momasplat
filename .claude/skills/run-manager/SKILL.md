---
name: run-manager
description: Use when the user wants to run the full reconstruction → generation → IL pipeline end-to-end (or a contiguous slice of it) on a new dataset, and wants the stages dispatched in the most parallel-efficient order with artifact-based gating between them. Triggers include "run the full pipeline", "manage the run", "kick off end-to-end on dataset X", "stitch together preprocess + scene + obj + gen", or referencing a desired final artifact (policy, composed scene+object splat, generated rollouts) without specifying which sub-skills to invoke.
---

# run-manager

Top-level orchestrator that sequences the six pipeline skills with maximum parallelism, gated on **artifact existence** rather than wall-clock or user pings. Acts as a planner+dispatcher: figures out which stages are ready, launches them via the corresponding child skill, polls for their done-markers, and unblocks downstream stages the instant they appear.

## Child skills it drives

1. `organize_input_data` — raw viewpoint folders → numbered `demo_*.h5` + `metadata.json`
2. `preprocess-and-segment` — videos, IL frames, processed h5, SAM2 masks
3. `scene-gsplat` — scene COLMAP, then wild-gaussians training, then `depth_scale` + eval renders
4. `grid-search-obj-gsplat` — discover good demo subsets per (object, viewpoint)
5. `run-object-gsplat` — final per-object splat fit
6. `preprocess-gen-data` — post-generation: organize + cam-frame + EEF viz for IL training

External (not skills, but orchestrated): scene+object composition / data generation, IL training.

## Dependency graph

Hard edges (consumer needs producer's artifact):

```
organize_input_data
        │  demo_*.h5 + metadata.json
        ▼
preprocess (videos, processed h5)
        │
        ├── merged.mp4 ──────────────► scene-gsplat:COLMAP
        │
        └── processed h5 ───► segmentation
                                 │
                                 ├── scene_masks/ ──┐
                                 │                  ▼
                                 │           scene-gsplat:train ──► depth_scale
                                 │
                                 └── object masks ──┐
                                                    ▼
                                          (scene COLMAP poses also needed below)
                                                    │
                                          grid-search-obj-gsplat (optional)
                                                    │ chosen subset
                                                    ▼
                                          run-object-gsplat
                                                    │
                  scene splat + obj splats + depth_scale
                                                    ▼
                                          compose + data generation
                                                    │ h5_saved/
                                                    ▼
                                          preprocess-gen-data
                                                    │ processed_il_data_cam
                                                    ▼
                                            IL policy training
```

Three non-obvious facts the manager must exploit:

- **`merged.mp4` lands long before SAM2 finishes.** Scene COLMAP only needs `merged.mp4`; do not wait for masks.
- **Object reconstruction needs scene *COLMAP poses* (`sparse_aligned/`), not the trained scene splat.** Obj-gsplat unblocks at "scene COLMAP done," not "scene training done."
- **`depth_scale` is a *post-training* artifact** of scene-gsplat, consumed by composition tools — not by obj-gsplat. Obj jobs and scene-train run fully concurrently.

Soft edge: `grid-search-obj-gsplat → run-object-gsplat` is only required when the demo subset is unknown. If the user already specifies a subset, skip the grid search.

## Stage gates (what to poll for)

Each stage's downstream consumers should be unblocked by the appearance of one specific artifact, not by "the previous skill returned." Use until-loop polling — wakeups are unreliable on this host (see feedback memory).

| Producer stage | Done-marker artifact | Unblocks |
|---|---|---|
| organize_input_data | `<dataset>/demo_0.h5` + `<dataset>/metadata.json` | preprocess |
| preprocess (video stage) | `<root>/merged.mp4` | scene COLMAP |
| preprocess (h5 stage) | `<root>/processed_il_data/` populated | segmentation |
| segmentation (scene) | `<colmap_dir>/scene_masks/` populated | scene-gsplat:train |
| segmentation (objects) | per-object mask dirs populated | obj-gsplat (after COLMAP) |
| scene-gsplat:COLMAP | `<colmap_dir>/sparse_aligned/` non-empty | scene-train, all obj jobs |
| scene-gsplat:train | nerfbaselines checkpoint dir | depth_scale calibration |
| depth_scale calibration | `params.depth_scale` written in `configs/unified_config.yaml` | composition |
| run-object-gsplat | per-object `images_rgba/`, `sparse_ba/`, final splat ckpt | composition |
| data generation | `<gen_run>/h5_saved/` populated | preprocess-gen-data |
| preprocess-gen-data | `<gen_run>/processed_il_data_cam/` | IL training |

`run-object-gsplat`'s skill SKILL.md warns that some stages exit 0 on silent failure (e.g. VGGT `❌ Reference frame ... not found`). The manager **must grep per-stage logs in `<output_root>/pipeline_logs/` and verify artifact dirs are non-empty** before declaring a stage done — same rule as the run-object-gsplat skill.

## Optimal execution plan

```
T0  organize_input_data                                         [serial, CPU]

T1  preprocess-and-segment (launch once; internal stages overlap)
       └─ produces merged.mp4, then scene_masks/, then obj masks

T2  AS SOON AS merged.mp4 EXISTS:
       launch scene-gsplat (COLMAP-only thin config: skip="gsplat interpolation")
       in parallel with the still-running segmentation

T3  AS SOON AS scene COLMAP done AND object masks ready:
       fan out per (object, viewpoint):
          if subset unknown → grid-search-obj-gsplat → run-object-gsplat
          else              → run-object-gsplat directly
       (assign across available GPUs; respect grid-search's own GPU budget)

T4  AS SOON AS scene_masks/ ready AND scene COLMAP done:
       launch scene-gsplat (train-only thin config: skip="colmap")
       — runs concurrently with the obj jobs of T3 on different GPUs

T5  WHEN scene-gsplat:train done:
       compute depth_scale → write back to configs/unified_config.yaml
       run render_scene_train_set.py for QA renders

T6  WHEN all obj splats done AND depth_scale written:
       composition + data generation                             [external]

T7  WHEN data-gen produces h5_saved/:
       preprocess-gen-data (detached tmux — long)

T8  IL training                                                  [external]
```

Critical path: `organize → preprocess(videos) → merged.mp4 → scene COLMAP → max(scene-train, obj-gsplat) → compose → data-gen → preprocess-gen-data → IL train`.

## GPU scheduling

Stages that contend for GPUs (single-host case):

- segmentation (SAM2 propagation)
- scene-gsplat:COLMAP (mostly CPU but uses GPU for feature extraction)
- scene-gsplat:train (1 GPU, long)
- per-object grid-search (1 GPU per concurrent config)
- per-object run-object-gsplat (1 GPU per concurrent config)

The manager should:

- Read `nvidia-smi` to learn GPU count.
- Reserve 1 GPU for scene-train once it kicks off; pack obj jobs on the rest.
- Don't oversubscribe a GPU with two gsplat trainers — they'll OOM.
- If only 1 GPU is free, **prioritize scene COLMAP first** (it gates the most downstream work), then scene-train, then obj jobs serialized.

## Autonomy: the ONLY stage that needs user go-ahead is segmentation

When the user authorizes a dataset run, that authorization extends all the way through scene-gsplat (COLMAP → train → depth_scale → eval renders). Chain every stage in this stretch automatically the moment its artifact gate appears — do NOT pause and ask "want me to launch X?" after each one. Per [[feedback_autonomy_through_scene_gsplat]]:

- ✅ organize_input_data → fires automatically
- ✅ preprocess (videos + h5 + merge_videos + create_dataset) → fires when organize done
- ⏸ **segmentation** → ONE pause here: at the GSAM-verification prompt (`Have you verified the segmentation masks? [yes/no]:`). User must validate via bbox_editor / manual_clicks_app, then you send `yes` and continue. This is the only checkpoint in the up-to-scene-gsplat stretch.
- ✅ scene-gsplat:COLMAP → fires when `merged.mp4` exists (don't wait for seg)
- ✅ scene-gsplat:train → fires when COLMAP done + `scene_masks/` populated
- ✅ depth_scale calibration → fires when scene-gsplat:train checkpoint lands
- ✅ scene-gsplat eval renders → fires when training succeeds
- ❓ obj-gsplat / grid search → resumes the usual decision-points (subset selection, viewpoint sweeps, GPU tradeoffs)
- ❓ composition / data-gen / IL training → also resumes confirmation flow

Combine with [[feedback_pipeline_chaining]] (until-loop polling for gate artifacts; wakeups don't fire on this host) and [[feedback_proactive_execution]] (chain through patch+kill+regenerate+relaunch once the goal is set). The pattern is: launch → poll for next gate → launch next → repeat, all in the same flow without "checking in" between.

## Babysitting

After each launch, set up the same `/loop` watchdog described in `feedback_obj_gsplat_monitor.md` (tmux + GPU + log tail) for any long-running stage. Report only state transitions; don't poll the user.

At sweep end (or when the user asks for status), run `summarize_sweep.py` per `feedback_obj_gsplat_summary.md` for the obj branch.

## Inputs the manager needs from the user

Ask once, up front (single clean question per `feedback_single_option_asks.md`):

1. **Dataset root** — must contain raw viewpoint folders (or already-organized `demo_*.h5`).
2. **Goal** — full pipeline through IL training, or stop after some stage (compose / data-gen / scene-only / obj-only)?
3. **Objects + viewpoints** to reconstruct, and whether demo subsets are known or need grid search.
4. **GPU budget** if the host has any non-default constraint.

Don't surface schema placeholders or all six skills' option spaces; pick canonical defaults internally and confirm only what's load-bearing.

## What this skill is NOT

- Not a replacement for the child skills' internal logic — always invoke them via Skill, don't reimplement their stage runners.
- Not a scheduler for cross-host distribution — single-host orchestrator only.
- Not for re-running a single failed stage — use the corresponding child skill directly.

## Failure handling

- Treat any stage's "exit 0" as suspect until artifact gates pass (per run-object-gsplat skill's rule).
- On a deterministic failure, kill all in-flight runs sharing the same code path (per run-object-gsplat skill) — they'll hit the identical bug.
- Bump `run_suffix` rather than deleting prior outputs (per `feedback_destructive_ops.md`); the scene-gsplat skill is the lone exception where wiping internal state without confirming is allowed.
- `skip_demos.json` is per-dataset, in the processed dir — never at repo root (per `feedback_skip_demos_per_dataset.md`).
