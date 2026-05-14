---
name: grid-search-obj-gsplat
description: Use when the user wants a structured per-viewpoint search over which demos to feed VGGT for a single object, growing subset size on success and replanning on failure. Triggers include "grid search obj gsplat", "find a good demo subset", "sweep demos for view N", "which demos make a clean reconstruction", or referencing `grid_search_obj_gsplat.py` / a `gridsearch_<view>_*` run_suffix. Not for the random-subset bootstrap (that's the run-object-gsplat skill's default mode).
---

# grid-search-obj-gsplat

Drives [utility_scripts/grid_search_obj_gsplat.py](../../../utility_scripts/grid_search_obj_gsplat.py) — a stateful orchestrator that incrementally searches for the best **demo subset** to hand VGGT for a single object/viewpoint pair, with adaptive size growth and pass/fail signal-driven replanning.

This is a different workflow from the random-subset path described in [run-object-gsplat](../run-object-gsplat/SKILL.md). Use that skill when you already know the demos you want; use **this** skill when you don't and want to discover them.

## Why this exists

The random-subset bootstrap (`generate_obj_configs.py` default mode) draws size-K samples uniformly. That's wasteful — it doesn't reuse signal across rounds, and it tells you nothing about *which* demos contribute. The grid search:

- Tests singletons first, ranks by registration count
- Grows to size 3 with the proven seeds
- Adaptively grows (1 → 3 → 6 → 10 → 16 → 20) **only when the prior round produces ≥1 passer**
- Anchors round-N+1 subsets on the demos that consistently passed in round N
- Blacklists demos that consistently *reduce* registration in failing configs (with a "demos in passing subsets are exempt" carve-out)
- Skips the trainer (`skip: gsplat`) until you pick a winner — every config runs filter+VGGT+Sim3 only (~10–15 min vs the 1–8 hr full pipeline)

## When NOT to use this

- Single demo or hand-picked subset — use [run-object-gsplat](../run-object-gsplat/SKILL.md) directly with `--explicit-demos`.
- Mixed viewpoints — the grid search is per-viewpoint by construction (mixed-viewpoint VGGT runs produce broken geometry per the run-object-gsplat skill's empirical findings).
- Random sweep across IoU thresholds — the grid uses a single IoU (`unified_config.params.iou_thresholds[0]`); per-IoU sweeps are still the random-subset path.

## Quick reference

| Item | Value |
|------|-------|
| Driver | [utility_scripts/grid_search_obj_gsplat.py](../../../utility_scripts/grid_search_obj_gsplat.py) |
| Generator (`--explicit-demos` mode) | [utility_scripts/generate_obj_configs.py](../../../utility_scripts/generate_obj_configs.py) |
| Local per-instance launcher | [utility_scripts/launch_obj_gsplat_parallel.sh](../../../utility_scripts/launch_obj_gsplat_parallel.sh) |
| Remote EC2 dispatcher (--remote mode) | [utility_scripts/remote_dispatch_filtered.py](../../../utility_scripts/remote_dispatch_filtered.py) |
| Isolation test for remote | [utility_scripts/isolation_test_remote.sh](../../../utility_scripts/isolation_test_remote.sh) |
| State directory | `<root>/grid_search_state/<run_suffix>/state.json` |
| Output dirs | `<root>/filtered_obj_<idx>_<view>_<tag>_<run_suffix>_all_<iou>/` |
| Default schedule | `[3, 6, 8, 9, 10, 16, 20]` |
| Default beam widths (3 GPUs, local) | `[6, 6, 3, 3, 3, 3]` (2/GPU rounds 0-1; 1/GPU rounds 2+) |
| Default beam widths (4 GPUs, local) | `[8, 8, 4, 4, 4, 4]` |
| Default beam widths (--remote) | `[max-concurrent] * len(SCHEDULE)` (typically 16) |
| Pass criteria | `reg > 70 AND cam_err_mean < 0.5 AND pt_err_mean < 5.0` |
| Cron polling cadence | 5–7 min for local; hourly for remote (each `advance --remote` blocks 20-30 min) |

## Operating mode

**Stateful, idempotent.** Each `advance` call:
- If the current round's tmux sessions are all artifact-complete (sparse_aligned/ + sim3 metrics parsed): finalize the round, update blacklist, kill tmux, plan + launch the next round.
- Otherwise: print "still in progress", exit.
- If `schedule_idx >= len(SCHEDULE)`: print GRID SEARCH COMPLETE.

**`round_idx` increments every round; `schedule_idx` only advances on a pass.** Failures stay at the same size and replan with different demos. The "must-pass-to-grow" rule is the central invariant — drilled in by the user during the first sweep on 2026-05-07.

**Operating constants live in the script** (top of `grid_search_obj_gsplat.py`):
- `SCHEDULE` — list of subset sizes
- `PASS_REG`, `PASS_PT_ERR`, `PASS_CAM_ERR` — pass thresholds
- `BAD_REG_ROUND0`, `BAD_RATIO_LATER` — blacklist thresholds
- `FASTVGGT_PY` — path to fastvggt env's python (used for pycolmap subprocess)

To override per-sweep, edit the constants and rerun (state is preserved). To override pass thresholds permanently, edit and commit.

## Information to collect before launching

1. `--root-dir` (required) — preprocessed dataset root
2. `--object-index` (default 0) — object class
3. `--view` (default view1) — viewpoint to sweep
4. `--config` — path to unified_config.yaml (passed through to generator)
5. `--run-suffix` — namespace for this sweep; isolates state
6. `--gpus` — comma-separated GPU IDs (3 or 4 GPUs ideal)
7. `--wandb-project` — distinct project so grid runs don't pollute the main one
8. `--anchors` (optional) — comma-separated demos to pin in every round 2+ subset (overrides auto-derivation from prior-round passers). Use sparingly — auto-derivation tends to be smarter once round 1 passers exist.

The unified config's `params.iou_thresholds[0]`, `params.nav_stride`, `params.vggt_max_frames`, and `params.reference_frames[<view>]` all flow through to each emitted config.

## Workflow

```dot
digraph grid {
  rankdir=TB;
  node [shape=box];

  init [label="0. init_state(view, run_suffix, gpus)"];
  plan [label="1. plan_round(state)\n(round0 → spaced singletons;\nround N≥2 → anchor+novel;\nround 1 → seed expansion)"];
  emit [label="2. emit_config per subset\n(generate_obj_configs.py --explicit-demos)"];
  launch [label="3. launch via launch_obj_gsplat_parallel.sh\n(N tmux sessions, 1-2/GPU)"];
  poll [label="4. poll filesystem (sparse_aligned/, sim3 log)"];
  harvest [label="5. harvest metrics, decide pass/fail per config"];
  blacklist [label="6. update blacklist\n(reg <30 standalone; with/without rule;\nexempt demos in passing subsets)"];
  decide [label="7. ≥1 passer?\nyes: schedule_idx++ (or COMPLETE if last)\nno: stay at size, replan"];

  init -> plan -> emit -> launch -> poll -> harvest -> blacklist -> decide;
  decide -> plan [label="next round"];
}
```

## State file schema

`<root>/grid_search_state/<run_suffix>/state.json` (v2):

```json
{
  "version": 2,
  "view": "view1",
  "run_suffix": "gridsearch_view1_v1",
  "schedule": [1, 3, 6, 10, 16, 20],
  "beam_widths": [6, 6, 3, 3, 3, 3],
  "round_idx": 7,
  "schedule_idx": 5,
  "blacklist": [],
  "anchors_override": null,
  "rounds": [
    {
      "round_idx": 0,
      "schedule_idx": 0,
      "subset_size": 1,
      "beam_width": 6,
      "configs": [
        {
          "name": "view1_r0_demo_0",
          "tag": "r0_demo_0",
          "demos": ["demo_0"],
          "config_path": "...",
          "output_root": "...",
          "session": "grid_<run_suffix>_r0_demo_0",
          "gpu": "0",
          "parent_name": null,
          "status": "completed",
          "passed": false,
          "metrics": {"reg": 51, "cam_err_mean": 0.22, "pt_err_mean": 0.95, ...}
        }
      ],
      "launched_at": "...",
      "finalized": "..."
    }
  ]
}
```

## Subcommands

```bash
# Plan + launch next round (or finalize current round if it's done):
python utility_scripts/grid_search_obj_gsplat.py advance \
    --root-dir <root> --object-index 0 --view view1 \
    --config configs/unified_config.yaml \
    --run-suffix gridsearch_view1_v1 \
    --wandb-project drawer_obj_gsplat_grid \
    --gpus 0,2,3

# Read-only status (re-evaluates metrics; doesn't save):
python utility_scripts/grid_search_obj_gsplat.py status \
    --root-dir <root> --run-suffix gridsearch_view1_v1

# Final ranking after sweep completes:
python utility_scripts/grid_search_obj_gsplat.py summary \
    --root-dir <root> --run-suffix gridsearch_view1_v1
```

## Anchor + novel-fill planner (round 2+)

For round k ≥ 2, the planner uses an "anchor + novel" strategy:

1. **Anchors** — demos that appear in ≥ half of the most recent finalized round's *passing* subsets. Empirically these become the proven core that propagates across rounds.
2. **Novel pool** — demos in `view_demos` that have NEVER been in any subset (truly unexplored). Round k partitions this pool across beam members with a phase offset.
3. **Fallback pool** — demos in `view_demos` that have been tested but aren't anchors. Used to top up when novel pool is exhausted, ranked by how often the demo appeared in passing subsets.
4. **Slide-replace dedupe** — if a beam member's subset duplicates an earlier one, slide-replace novel slots first, then fallback.

Round 0 uses spaced singletons across the demo pool. Round 1 uses greedy seed expansion from round 0's top-K by registration. Round 2+ switches to the anchor strategy as soon as any prior round has ≥1 passer.

## Blacklist semantics

Demos can be blacklisted from future rounds based on two rules:

- **Round 0 rule**: standalone `reg < 30` → blacklist.
- **Multi-round rule** (round ≥ 1): if a demo appears in ≥ 2 completed configs **and** `mean(reg | demo present) < 0.8 × mean(reg | demo absent)`, blacklist.
- **Exemption**: any demo that has appeared in ≥ 1 *passing* subset is exempt from blacklisting — the goal is finding low-pt_err subsets, not maximizing raw reg. This carve-out matters because demos like demo_13 had standalone reg=32 (would have been blacklisted) but produced the best pt_err in size-3 passers.

The blacklist applies forward (won't be drawn into new subsets); already-launched configs are not affected.

## Pass criteria

```python
PASS_REG     = 70    # registered camera count threshold
PASS_CAM_ERR = 0.5   # Sim3 camera-center mean error
PASS_PT_ERR  = 5.0   # Sim3 3D-point mean residual
```

A config passes iff all three thresholds clear. Loosening was iterative across the first sweep:
- `PASS_REG` started at 80, lowered to 70 (user feedback: "wiggle room ~70 ok")
- `PASS_PT_ERR` started at 4.0, lowered to 5.0 (user accepted r3 s0's pt=4.40 as borderline ok)
- `PASS_CAM_ERR` stayed strict at 0.5

These are sweep-tunable. Lowering pt_err means stricter geometry; lowering reg means more tolerance for sparse models.

## Schedule densification — why and how

The default `[1, 3, 6, 10, 16, 20]` was reached after empirical findings on the drawer dataset:

- Initially `[1, 3, 6, 12, 20]` — but **6 → 12 was too aggressive a jump** (size 6 had 0 passers; jumping to 12 also failed).
- Densified to `[1, 3, 6, 10, 16, 20]` — adds size 10 between 6 and 12, size 16 between 10 and 20. Each step ~50% growth. **Pass to grow** rule means failures stay at the same size and replan, so the schedule represents *targeted* sizes, not forced rungs.

Other useful schedules:
- Faster: `[1, 3, 6, 12, 20]` — original; works if you have data showing larger jumps don't break geometry
- Finer: `[1, 3, 4, 5, 6, 8, 10, 14, 18, 22]` — when you want the optimum precisely (more rounds, more wall-clock)

To customize, edit `SCHEDULE` (and beam_widths_for if you change length) at the top of `grid_search_obj_gsplat.py`. State migrates automatically on next `advance`.

## Lessons baked in

These are landmines the first sweep hit; fixes are in code now:

1. **VGGT non-determinism** — same input config produces different metrics across runs (cam_err can swing ~0.6× between runs at the same config). Don't read too much into a single FAIL — the same subset *can* pass on retry.

2. **`nav_stride` is the single biggest knob** — switching from 3 (default) to 2 was what produced the first passer on the drawer sweep. The rule of thumb: VGGT needs nav-frame parallax to set metric scale; less nav stride = more parallax = better-conditioned Sim3 fit. Try `nav_stride: 1` for stubborn sweeps if VGGT memory permits.

3. **Sim3 anchors on a single nav demo** — the filter picks ONE nav demo (highest median bbox area among demos with > 5 scene-COLMAP-registered frames) and that demo's frames anchor the entire alignment. Other nav demos in `nav_demo` list are CANDIDATES, not contributors. Implication: nav demo quality matters more than nav demo count.

4. **GPU 0 + scene-gsplat workers** — when nerfbaselines/scene-gsplat is running on GPU 0, allocating an obj-gsplat config to GPU 0 OOMs at VGGT load even if 25 GB free. Either wait for scene work to finish, or use `--gpus 1,2,3` excluding GPU 0.

5. **lingering tmux sessions from `exec bash` keepalive** — the launcher leaves sessions alive after pipeline exits so users can inspect. The orchestrator now reaps these on finalize, but stale sessions from prior sweeps may need manual `tmux kill-session`.

6. **Schedule-final-pass needs explicit COMPLETE** — when a round at `schedule[-1]` passes, advance must set `schedule_idx = len(SCHEDULE)` (out of bounds) to trigger the COMPLETE branch. Otherwise it loops at max size forever, "swap one demo per beam member" until told to stop. Bug fixed 2026-05-07.

7. **No singletons in SCHEDULE** — single-demo rounds never produced useful signal (PASS_REG > 70 unreachable for any single demo on the drawer dataset; best standalone was reg=57). Removed size 1 from SCHEDULE 2026-05-08; the schedule now starts at size 3. Round 0 with 0 passers still auto-advances size 3 → size 6 (size 3 is also inherently noisy); retry-on-failure semantics apply only at size 6+.

8. **Drift cliff: size N → N+2 often fails; N → N+1 often passes.** When extending a passing model, prefer single-demo growth. Concrete: drawer view2 Model A passed at size 8 (s4 reg=238 cam=0.15 pt=2.91); size 10 broke uniformly across 7 candidates (cam>0.96, pt>8.5) even with outlier rejection. Model C passed 1/8 at size 8; size 9 passed 4/8 with same anchor structure. Lesson: insert size-N+1 between schedule entries when rebuilding from a known-good size-N anchor set. SCHEDULE now includes 9 between 8 and 10.

9. **`filter_pose_outliers` wiring** — the yaml params `filter_pose_outliers / pose_outlier_zscore / pose_outlier_min_inliers` flow into `estimate_sim3_from_cameras.py` via `run_object_gsplat.py:375-380`. This wiring was added 2026-05-08; before that the flags were silently dropped, so configs with `filter_pose_outliers: true` ran without rejection. **Critical for `--remote` mode**: the dispatcher ships the repo via `git archive HEAD`, so uncommitted local changes are NOT visible on EC2. Commit pipeline-glue changes before launching `--remote` rounds.

10. **Local sim3 rerun for fast iteration** — sim3 itself takes ~5 s. If only sim3 params change (e.g. flipping outlier rejection on, switching nav_demo, tuning z-score), don't re-run VGGT remotely. Loop `estimate_sim3_from_cameras.py` directly on the existing `sparse_ba/` output. Saves ~25 min per config vs an EC2 round-trip. Pattern:
    ```bash
    rm -rf $d/sparse_aligned $d/sim3_results
    python estimate_sim3_from_cameras.py --model_scene $SCENE --model_object $d/sparse_ba \
      --out_dir $d/sim3_results --nav_demo demo_70 demo_71 ... --start_end_frame_json $GLOBAL \
      --filter_pose_outliers --pose_outlier_zscore 1.5 --pose_outlier_min_inliers 6
    ```

11. **Anchor-mode for complementary models** — to build an alternative model disjoint or nearly-disjoint from an existing one, pass `--anchors demoX,demoY,demoZ` (3 demos from the proven core, e.g. `{32,33,50}` for drawer view2) along with `--exclude-demos <demos owned by other model>`. Combined with `--start-schedule-idx 2`, the planner builds size-6 subsets = 3 anchors + 3 novel from the unused pool. Worked for drawer Model C v2 after the fully-disjoint Model C v1 sweep failed all rounds. The anchor demos are the alignment scaffold; the novel demos add coverage.

12. **`--start-schedule-idx N` skips smaller sizes** — with SCHEDULE = `[3, 6, 8, 9, 10, 16, 20]`, `--start-schedule-idx 1` starts at size 6, `--start-schedule-idx 2` starts at size 8, etc. `plan_round` handles round 0 at any sched_idx: if `--anchors` is set, defers to the anchor + novel-fill path; otherwise samples `target_size` subsets via phase-offset across `view_demos`. Use this when small-size rounds aren't informative (you already know which demos are good — e.g. for disjoint sweeps building on a known anchor set).

## Remote dispatch mode (`--remote`)

For wide sweeps (16+ configs/round) where local GPU count is the bottleneck, the orchestrator supports a phase-split remote dispatch:

- **Phase 1 (local)**: emit configs with `skip="vggt sim3 gsplat"` and run filter only on this host's GPUs (filter is mostly CPU-bound; OK to stack 4× per GPU). Filter outputs are ~100 MB each.
- **Phase 2 (remote)**: shell out to `remote_dispatch_filtered.py` which launches one EC2 instance per config (from `obj-gsplat-template`, `lt-0183dacfe2757e7ff`, AMI `ami-05ed71c2e5e51361d`, instance type `g6e.xlarge`), pushes the filter dir + repo + scaffolding via SSH, runs `run_object_gsplat.py` with `skip="filter gsplat"` (VGGT + Sim3 + viz), rsyncs outputs back, terminates.

**Important: data layout assumption.** EC2 instances do NOT mount the dataset's il_frames_padded — that lives on local NVMe (typically 350+ GB). Filter is therefore done locally where the raw images are; only the small filter output (~100 MB) ships to EC2. EFS is used only for the SSH pubkey staging (`/mnt/efs/.ssh_keys/grid_search_authorized_keys`) and the wandb api key (`/mnt/efs/.secrets/wandb_api_key`).

**Invocation**:
```bash
python utility_scripts/grid_search_obj_gsplat.py advance \\
    --root-dir <root> --object-index 0 --view view2 \\
    --config configs/unified_config.yaml \\
    --run-suffix gridsearch_view2_remote_v1 \\
    --wandb-project drawer_obj_gsplat_grid_remote \\
    --gpus 0,1,2,3 \\
    --remote --max-concurrent 16
```

Each `advance --remote` BLOCKS ~20-30 min for one round (it shells out to the dispatcher synchronously). Run it via `nohup ... > /tmp/<run>_advance.log 2>&1 &` and a cron loop with a `pgrep` guard to avoid double-launch.

**Remote-dispatch lessons (2026-05-07):**

- **`subprocess.run(timeout=N)` raises `TimeoutExpired` on hang** — early code in `wait_for_ssh` had `timeout=15` per ssh attempt. EC2 instances need ~110-180 s to boot + run user-data; SSH was unreachable until then, so the inner subprocess.run timed out. The exception propagated out of wait_for_ssh and killed dispatch_one for ALL 16 instances after just one failed ping. Fix: catch `TimeoutExpired` (and any other transient ssh exception) inside `wait_for_ssh` and continue polling until the outer 600 s budget elapses.
- **`cuda_devices` must be overridden to `"0"` for remote configs** — the orchestrator's local `gpu_packing_remote` round-robins local GPU IDs `0,1,2,3` for filter-phase tmux pinning. Those IDs leak into the YAML's `env.cuda_devices`. EC2 g6e.xlarge instances have only ONE GPU (index 0), so `CUDA_VISIBLE_DEVICES=3` → "No CUDA GPUs are available" → torch crash. Fix: dispatcher's per-config rewrite forces `env.cuda_devices = "0"`. Without this fix, only the 4 GPU-0-pinned configs would succeed; the 12 others would crash at VGGT model load.
- **Dispatcher only rsyncs back on success** — failed configs leave their work on the EC2 instance, which terminates without sending output back. The orchestrator's `harvest_metrics` then sees no `sparse_aligned/` AND no local `vggt_log` — the artifact-presence rules fall through to `status="running"`, which sticks forever. Fix: `_run_remote_round` post-harvest sweep marks any `status=="running"` config without `sparse_aligned/` as `status="failed"`. Without this, the next round's seed expansion pulls from a starved pool.
- **`skip` token must be REPLACED, not unioned** — early dispatcher code did `skip_tokens = set(existing_skip.split()) | {"filter", "gsplat"}`. When the orchestrator passed a phase-1 config with `skip="vggt sim3 gsplat"`, the union became `"filter gsplat sim3 vggt"` — every stage skipped. Fix: dispatcher sets `params["skip"] = "filter gsplat"` unconditionally.
- **Pre-existing AWS infra** (already provisioned): launch template `obj-gsplat-template` (`lt-0183dacfe2757e7ff`); IAM instance profile `obj-gsplat-runner`; EFS deploy key at `/mnt/efs/.ssh_keys/efs_deploy_key`; security group `sg-0c40c7ff5e7e50477` allows SSH ingress on 22 from `0.0.0.0/0`. **Note**: the LT's keypair (`ec2`) does NOT have its private key on this host, so the dispatcher must inject `~/.ssh/id_ed25519.pub` into the instance's `authorized_keys` via custom user-data (overrides the LT's default user-data).
- **Run timing**: EC2 boot + user-data ~120-180 s; rsync push ~30 s; VGGT inference ~45 s/91-frames; full per-instance round trip ~5-10 min. With 16 in parallel via ThreadPoolExecutor, full round ≈ 25-30 min wall.

## Common workflow recipe

```bash
# 1. Initialize + launch round 0
python utility_scripts/grid_search_obj_gsplat.py advance \
    --root-dir /data/sateesh/3D-moma/<dataset> \
    --object-index 0 --view view1 \
    --config configs/unified_config.yaml \
    --run-suffix gridsearch_view1_v1 \
    --wandb-project <dataset>_obj_gsplat_grid \
    --gpus 0,2,3

# 2. Set up a /loop to auto-advance every 5-7 min
/loop 5m Tick obj-gsplat grid search at gridsearch_view1_v1.
  cd /home/ec2-user/pipeline-momasplat && python utility_scripts/grid_search_obj_gsplat.py advance \
    --root-dir /data/sateesh/3D-moma/<dataset> --object-index 0 --view view1 \
    --config configs/unified_config.yaml --run-suffix gridsearch_view1_v1 \
    --wandb-project <dataset>_obj_gsplat_grid --gpus 0,2,3
  Reporting rule: silent on no-change; report state changes only.
  On COMPLETE: also call summary; stop the loop.

# 3. After GRID SEARCH COMPLETE, inspect the winner via summary, then run the
# full pipeline (filter+vggt+sim3+trainer+interp) on that subset's config:
WINNER_CFG=<root>/configs/<winning-config>.yaml
python -c "import yaml; c=yaml.safe_load(open('$WINNER_CFG')); c['params']['skip']='filter sim3'; open('$WINNER_CFG','w').write(yaml.safe_dump(c, sort_keys=False))"
# (skip filter+sim3 since both done; trainer + interp run; ~1-8 hr)
tmux new-session -d -s final_gsplat_<view>_<winner_tag>
tmux send-keys -t final_gsplat_<view>_<winner_tag> \
  "source ~/.bashrc && conda activate gsplat_wg && export WANDB_API_KEY=\$(cat /mnt/efs/.secrets/wandb_api_key) && cd /home/ec2-user/pipeline-momasplat && python run_object_gsplat.py --config $WINNER_CFG; exec bash" Enter
```

## Reporting cadence (when running under /loop)

The cron prompt should:

1. Run `advance` (idempotent — no-ops if round still running)
2. `tmux ls | grep grid_<run_suffix>` for liveness
3. `nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader` for sanity
4. Optionally tail panes with `tmux capture-pane -t <session> -p -S -3` for traceback detection
5. **Stay silent on no-change ticks** (`still in progress` with no other signal). Only report on:
   - Round transitions (rN finalized → rN+1 launched)
   - New pass/fail flips visible in status
   - Blacklist additions
   - Failures (tracebacks, OOM, exit ≠0 in pane tails)
   - GRID SEARCH COMPLETE → also run `summary` and stop the loop

## Common issues

| Symptom | Cause / fix |
|---|---|
| `no novel demos available, fallback empty` | All `view_demos` already in some prior subset AND blacklist removed everything else. Add demos to view via metadata, or relax blacklist by retroactively clearing `state["blacklist"]`. |
| Loop spins at max size after the final-size round passes | The COMPLETE bug from the first sweep — fixed in code now. If you see this: `schedule_idx` should be set to `len(SCHEDULE)` when the last size passes. |
| OOM at size 16+ on shared GPUs | VGGT's global-attention memory scales ~quadratically with frame count. Either dedicate GPUs (no co-tenants), or drop `vggt_max_frames` to 300, or scale up to A100/H100. |
| Same beam member produced 2 identical subsets | Slide-replace dedupe ran out of fallback demos. Add demos or switch to a smaller beam width. |
| `passed: True` but cam_err > 0.5 | Bug — re-check thresholds; the orchestrator should treat all 3 conditions as AND. |

## Empirical findings (drawer dataset, view1, 2026-05-07)

First sweep on `man_drawer_merged_processed`, view1, object 0:

| Round | Size | Passers | Notes |
|---|---:|---:|---|
| 0 | 1 | 0/6 | All standalone reg < 60 |
| 1 | 3 | 4/6 | Best: `{0,6,13}` reg=109 pt=0.82 |
| 2 | 6 | 0/3 | All pt~8.5 (Sim3 scale collapsed to 0.4-2.0; cause: nav_stride=3 + small nav baseline) |
| 3 | 12 | 0/3 | Same pathology |
| 4 | 12 | 0/3 | iou=0.8 alone didn't fix it |
| 5 | 12 | 1/3 | **First passer** — added `nav_stride=2` AND blacklist exemption restored r1 winners |
| 6 | 16 | 1/3 | r6 s2 reg=131 pt=1.20 |
| 7 | 20 | 1/3 | r7 s0 reg=261 pt=1.10 — final winner |

**Single biggest fix: `nav_stride: 3 → 2`** (rounds 5+). Without it, no size ≥ 6 passed.
**Second biggest: blacklist exemption** for demos in passing subsets (rounds 4 → 5 the demos `13, 19, 25, 31` had been wrongly blacklisted; r5 reintroduced them).

For datasets with similar fixed-camera + nav structure, expect the same shape — singletons fail, small subsets pass, jumping past size 6 fails *unless* nav_stride is tightened.

## Empirical findings (drawer dataset, view2, 2026-05-08)

view2 produced three complementary models. Only one nav demo (demo_70, scene-COLMAP frames 23226-23765) had any overlap with the manipulation demos in this view, so all three models share that nav anchor. Strategy: anchor on `{32, 33, 50}` (the proven core that lets Sim3 hold), build complementary sets with disjoint manipulation demos.

| Model | Run suffix | Demos | iou | reg | cam | pt |
|---|---|---|---:|---:|---:|---:|
| A (size 8) | `view2_modelA_extend_v1` r0 s4 | `{32,33,37,39,41,44,49,50}` | 0.8 | 238 | 0.152 | 2.914 |
| B (size 6) | `gridsearch_view2_remote_v1` r2 s13 | `{32,33,45,48,50,60}` | 0.92 | 269 | 0.477 | 2.700 |
| **C (size 9)** | `view2_modelC_v2` r2 s1 | `{32,33,36,38,40,42,43,47,50}` | 0.92 | 286 | 0.184 | 3.235 |

Process:
1. **A**: full grid search starting from singletons; passing 6-set found at r2 s9 (`{32,33,37,39,41,50}`, pt=2.35); extended to size 8 with `--anchors` and `--start-schedule-idx 3`. Size-10 extension failed entirely (drift cliff).
2. **B**: parallel disjoint sweep on the demos A didn't use. Hit a different drift cliff at size 8 — all 0/8 passed. Final: size-6 subset.
3. **C**: full disjoint sweep (no overlap with A or B) failed every round (0/8 at size 3, 0/8 at size 6) — disjoint demos {34..61} alone don't have enough demo_70 nav overlap. Restart `view2_modelC_v2` with `--anchors demo_32,demo_33,demo_50` + `--exclude-demos <A∪B-specific>` + `--start-schedule-idx 2`: size 6 → 3/8, size 8 → 1/8, size 9 → 4/8. SCHEDULE was extended to include 9 specifically because size 8 → size 10 broke; size 8 → size 9 passed.

Key insight: when "disjoint" sweeps fail uniformly, anchoring on 3 proven demos from existing models is dramatically more reliable than going fully disjoint. The cost is shared demos between models, but the alignment scaffold is what you're paying for.
