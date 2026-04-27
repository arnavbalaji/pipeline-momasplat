---
name: preprocess-gen-data
description: Use when preprocessing a completed data-generation run for IL training — symlinks/renames the generated h5 files, builds the processed dataset, transforms it to the camera frame, and renders EEF projection viz, executed inside a detached tmux session so the long pipeline survives terminal disconnects.
---

# preprocess-gen-data

Runs the post-generation preprocessing pipeline on a data-generation run directory, inside a detached tmux session.

## Input

- `data_dir` (required, absolute path) — a data-generation run directory. Must contain `h5_saved/`.

Example: `/mnt/efs/27th_feb_exp3_processed/data_generation_run_0_mar_20_v2_60`

## Derived output paths

- `{data_dir}/generated_il_data` — symlinked + renamed h5 files (intermediate)
- `{data_dir}/processed_il_data` — base-frame processed dataset
- `{data_dir}/processed_il_data_cam` — camera-frame processed dataset (final, used for IL training)
- `{data_dir}/processed_il_data_cam/eef_viz/{shard_basename}/demo_X.mp4` — EEF projection sanity-check videos (50 evenly-spaced demos per shard)

## Steps

1. **Verify input.** Check `{data_dir}/h5_saved` exists. If not, stop and report.
2. **Choose tmux session name.** `preprocess-gen-data-$(basename {data_dir})`.
3. **Check for collisions.** If `tmux has-session -t {session}` succeeds, ask the user before reusing or killing it. Do not silently overwrite.
4. **Launch detached session** running all four stages chained with `&&` so each stage runs only if the previous succeeded:

   ```bash
   tmux new-session -d -s "{session}" \
     "source /home/ec2-user/miniconda3/etc/profile.d/conda.sh && \
      conda activate imitation && \
      cd /home/ec2-user/pipeline-momasplat && \
      python3 utility_scripts/rename_h5_files.py \
        --augmented_dir {data_dir}/h5_saved \
        --out_dir {data_dir}/generated_il_data && \
      python3 create_dataset.py \
        --data_path {data_dir}/generated_il_data \
        --save_path {data_dir}/processed_il_data \
        --group_size 300 \
        --viz && \
      python3 /home/ec2-user/action-transformation/transform_il_data_to_camera_frame.py \
        --input  {data_dir}/processed_il_data \
        --output {data_dir}/processed_il_data_cam && \
      for f in {data_dir}/processed_il_data_cam/*.h5; do \
        base=\$(basename \"\$f\" .h5); \
        python3 /home/ec2-user/action-transformation/visualize_eef_projection.py \
          --input \"\$f\" \
          --output {data_dir}/processed_il_data_cam/eef_viz/\$base/ \
          || break; \
      done; \
      echo '--- pipeline finished (exit '$?')'; exec bash"
   ```

   The `imitation` conda env is required — `create_dataset.py`, transform, and viz scripts all import `cv2` / `scipy`, which are not in `base`.

   The trailing `exec bash` keeps the pane alive after completion so logs remain inspectable.

5. **Report to the user:** the session name and `tmux attach -t {session}` to view progress.
6. **Actively monitor until completion.** After launching, start a background watcher that fires a notification whenever a session prints the `--- pipeline finished` marker. Use `Bash` with `run_in_background=true`, then `Monitor` it so each completion arrives as a notification — no polling, no blocking on the user.

   Watcher script (substitute the launched session names; `sleep 60` is the poll interval inside the watcher itself, not the agent):

   ```bash
   remaining="{session1} {session2}"
   while [ -n "$remaining" ]; do
     new_remaining=""
     for s in $remaining; do
       if ! tmux has-session -t "$s" 2>/dev/null; then
         echo "[$(date +%H:%M:%S)] $s: SESSION GONE (killed or crashed before completion marker)"
         continue
       fi
       pane=$(tmux capture-pane -t "$s" -p -S -10 2>/dev/null || echo "")
       if echo "$pane" | grep -q "pipeline finished"; then
         exit_line=$(echo "$pane" | grep "pipeline finished" | tail -1)
         echo "[$(date +%H:%M:%S)] $s: $exit_line"
       else
         new_remaining="$new_remaining $s"
       fi
     done
     remaining="$new_remaining"
     [ -n "$remaining" ] && sleep 60
   done
   echo "[done] all sessions finished"
   ```

   Use `persistent: true` on the `Monitor` call — stage 2 alone can exceed the 1-hour `Monitor` timeout cap on large runs.

   - **Detect failure:** completion lines like `pipeline finished (exit N)` with `N != 0` indicate a failure — capture more pane lines (`-S -200`) and report the failing stage.
   - **On any completion notification:** verify outputs exist (`ls {data_dir}/processed_il_data*/`) and report the dataset h5 names plus visualization count to the user.
   - **Stage progress (between completions):** if the user asks for status, capture each pane and infer the stage from the log tail:
     - `Symlinking …` → stage 1 (rename)
     - `Preprocessed …` / `Writing demo_…` / per-demo numpy prints → stage 2 (create_dataset)
     - `[transform] … -> …` → stage 3 (camera-frame transform)
     - `[viz] layout=…` / `[viz] demo_…` → stage 4 (EEF projection viz)

## Notes

- `rename_h5_files.py` creates **symlinks** into `generated_il_data/`; the source files in `h5_saved/` are not moved. It does, however, write an `original_demo_name` HDF5 attribute through the symlink, which mutates the source files in place (metadata only, no array data changes).
- `create_dataset.py` lives at the project root (`/home/ec2-user/pipeline-momasplat/create_dataset.py`).
- `--group_size 300` is the standard for this pipeline; do not change unless the user asks.
- `--viz` is on by default — saves a 5-frame collage per demo to `{processed_il_data}/visualizations/`.
- Stage 3 (`transform_il_data_to_camera_frame.py`) rewrites `/obs/{left,right}` (base→camera) and arm-delta actions (torso→camera) using the built-in calibration in `/home/ec2-user/action-transformation/calibration.py`. Stamps `T_base_torso`, `T_base_camera`, `K`, and `frame=camera` as h5 root attrs. To use a different calibration, append `--calib /path/to/calib.npz` to the stage 3 command.
- Stage 3 directory mode globs only top-level `*.h5` files (not recursive), so the `visualizations/` subdir is ignored. Output filenames are preserved (no `_cam` suffix on individual files — the suffix is only on the parent directory).
- If the user says a stage is already done for a given `data_dir`, skip it and run only the remaining stages in the tmux session.

## Quick reference

| Action | Command |
|---|---|
| Attach | `tmux attach -t preprocess-gen-data-<basename>` |
| Detach from inside | `Ctrl-b d` |
| List sessions | `tmux ls` |
| Kill session | `tmux kill-session -t <name>` |
