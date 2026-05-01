# Claude Skills for the 3D-moma Pipeline

This document lists the Claude Code skills available for working with this codebase. Each skill is a structured prompt that tells Claude how to run a specific stage of the pipeline end-to-end (which scripts, which conda env, what inputs to ask the user for, how to verify output).

## How skills are loaded

Skills live in two places:

- **In this repo** (`pipeline_scripts/skills/<name>/SKILL.md`) — the source of truth, versioned with the code.
- **In `~/.claude/skills/<name>/`** — where Claude Code discovers them. Skills authored here should be symlinked from `~/.claude/skills/` so edits in the repo take effect immediately.

To register a new skill from this repo:

```bash
ln -sf /data/sateesh/3D-moma/pipeline_scripts/skills/<name> ~/.claude/skills/<name>
```

When chatting with Claude, invoke a skill by saying any of its trigger phrases (listed below) or with `/<skill-name>`. Claude will load `SKILL.md` and follow it.

## Pipeline order

The skills below are listed in the order you typically run them on a new dataset:

```
organize_input_data
        │
        ▼
preprocess-and-segment        ──►  (optional) preprocess-gen-data
        │
        ▼
merge-preprocessed
        │
        ▼
create-scene-gsplat
        │
        ▼
train-imitation-policy
```

## Available skills

### `organize_input_data`

- **Purpose:** Combine raw H5 demos from one or more viewpoint folders into a single merged directory with sequential `demo_N.h5` symlinks and a `metadata.json` classifying each demo as `man` (manipulation) or `nav` (navigation).
- **Triggers:** "organize input data", "merge h5 demos", "create metadata.json with viewpoints", "combine viewpoint folders".
- **Asks for:** output directory, one or more `NAME=DIR` viewpoint folders (with optional `man`/`nav` task_type), optional individual H5 files to add as separate demos.
- **Underlying script:** `utility_scripts/organize_input_data.py`
- **Skill file:** [organize_input_data/SKILL.md](organize_input_data/SKILL.md)
- **Run before:** `preprocess-and-segment`.

### `preprocess-and-segment`

- **Purpose:** Run the initial video pipeline (frame extraction, padding, IL frame selection) and SAM2 segmentation on a folder of raw demos. Output is a "preprocessed folder" consumed by downstream stages.
- **Triggers:** "preprocess and segment", "run preprocessing", "prepare data for reconstruction".
- **Asks for:** input H5 folder, output directory, segmentation prompts/config.
- **Skill file:** `~/.claude/skills/preprocess-and-segment/SKILL.md` (not in this repo).
- **Run before:** `merge-preprocessed` (if combining multiple sessions/viewpoints) or directly before `create-scene-gsplat`.

### `preprocess-gen-data`

- **Purpose:** Preprocess a completed data-generation run for IL training — symlinks/renames generated H5 files, builds the processed dataset, transforms it to the camera frame, and renders EEF projection visualizations. Runs in a detached `tmux` session so the long pipeline survives terminal disconnects.
- **Triggers:** "preprocess gen data", "process generated data for training".
- **Asks for:** generated data directory, output dataset path.
- **Skill file:** plugin-provided.
- **When to use:** alternative to `preprocess-and-segment` when the input is a synthetic/generated rollout rather than raw human teleop demos.

### `merge-preprocessed`

- **Purpose:** Merge two or more preprocessed folders into one unified dataset, generate `homo90.txt` for homography filtering, and optionally run COLMAP registration against an existing scene model.
- **Triggers:** "merge folders", "combine datasets", "merge preprocessed".
- **Asks for:** preprocessed folder paths, output directory, nav demo names per folder, optional base COLMAP model for registration.
- **Underlying scripts:** `pipeline_scripts/data/merge_preprocessed_folders.py`, `pipeline_scripts/generate_homo90.py`, `pipeline_scripts/register_colmap.py`.
- **Skill file:** `~/.claude/skills/merge-preprocessed/SKILL.md` (not in this repo).
- **Conda env:** `colmap-env` (for the homography + COLMAP steps).

### `create-scene-gsplat`

- **Purpose:** Run scene reconstruction on a preprocessed folder — COLMAP sparse reconstruction, Wild-Gaussians training, and pose interpolation.
- **Triggers:** "create scene gsplat", "run scene reconstruction", "train scene gsplat", "scene colmap".
- **Asks for:** preprocessed folder path, scene COLMAP output name, Wild-Gaussians training config.
- **Underlying script:** `pipeline_scripts/run_scene_gsplat_with_gsam.py`
- **Skill file:** `~/.claude/skills/create-scene-gsplat/SKILL.md` (not in this repo).

### `train-imitation-policy`

- **Purpose:** Launch imitation-learning policy training (diffusion policy) on AWS EC2 given a processed H5 dataset path.
- **Triggers:** "train policy", "launch IL training", "train diffusion policy on EC2".
- **Asks for:** processed H5 data path, instance type, training config, run name.
- **Skill file:** `~/.claude/skills/train-imitation-policy/SKILL.md` (not in this repo).

## Adding a new skill

1. Create a directory under `pipeline_scripts/skills/<name>/` with a `SKILL.md` file.
2. The `SKILL.md` must start with YAML frontmatter:
   ```yaml
   ---
   name: <name>
   description: Use when ... (include trigger phrases the user is likely to say)
   ---
   ```
3. Document: purpose, prerequisites, user inputs to ask for, the exact command(s) to run, expected output, verification steps.
4. Symlink into `~/.claude/skills/`:
   ```bash
   ln -sf /data/sateesh/3D-moma/pipeline_scripts/skills/<name> ~/.claude/skills/<name>
   ```
5. Add an entry to this README under "Available skills".
