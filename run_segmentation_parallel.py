import atexit
import json
import subprocess
import threading
import time
import yaml
import os
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pipeline_utils import load_config, run_command, log_skip, repo_path


# --- Missing-upstream shims ------------------------------------------------------------------
# This checkout calls _read_stage_env / _register_efs_rsync_on_exit and the wandb_logging module,
# none of which exist here -- they are EFS-staging and logging helpers from the upstream repo.
# The script dies on the first line of main() without them. All three are no-ops for a purely
# local run (nothing is staged from EFS, and wandb is disabled), so they are stubbed rather than
# reimplemented. If the real helpers ever land, delete this block.
def _read_stage_env(_input_dir):
    return None


def _register_efs_rsync_on_exit(_input_dir):
    return None


class _NullWandb:
    def resume_run(self, *a, **k):
        return None

    def get_run(self, *a, **k):
        return None

    def _try_import_wandb(self, *a, **k):
        return None

    def __getattr__(self, _name):
        return lambda *a, **k: None


wandb_logging = _NullWandb()



# --- skip_demos.json helpers -------------------------------------------------
# These four were REFERENCED but never DEFINED in this file (NameError on every run,
# regardless of whether skip_demos.json exists, because _load_skip_set is called
# unconditionally at Task 0). Restored 2026-09-17 to match the documented behaviour:
# skip_demos.json = {"skip": ["demo_3", ...]} sitting next to the processed data.
def _skip_demos_path(input_dir):
    return os.path.join(input_dir, "skip_demos.json")


def _load_skip_set(input_dir):
    path = _skip_demos_path(input_dir)
    if not os.path.exists(path):
        return set()
    try:
        with open(path) as f:
            return set(json.load(f).get("skip", []))
    except Exception as e:
        print(f"[skip_demos] failed to read {path}: {e}")
        return set()


def _filter_clicks_by_skip(start_clicks_json, skip_set):
    """Drop skipped demos from start_clicks.json, backing up the original."""
    if not os.path.exists(start_clicks_json):
        return 0, []
    with open(start_clicks_json) as f:
        clicks = json.load(f)
    removed = sorted(k for k in clicks if k in skip_set)
    if not removed:
        return 0, []
    backup = start_clicks_json + ".unfiltered.json"
    if not os.path.exists(backup):
        with open(backup, "w") as f:
            json.dump(clicks, f, indent=1)
    for k in removed:
        clicks.pop(k, None)
    with open(start_clicks_json, "w") as f:
        json.dump(clicks, f, indent=1)
    return len(removed), removed


def _hide_skipped_demo_dirs(gsam_data_dir, skip_set):
    """Move skipped demo dirs into <gsam_data_dir>/_skipped/ so scripts that glob
    `demo_*` blindly do not pick them up. Returns [(src, dst), ...] for restore."""
    if not skip_set or not os.path.isdir(gsam_data_dir):
        return []
    hidden = os.path.join(gsam_data_dir, "_skipped")
    moves = []
    for d in sorted(skip_set):
        src = os.path.join(gsam_data_dir, d)
        if not os.path.isdir(src):
            continue
        os.makedirs(hidden, exist_ok=True)
        dst = os.path.join(hidden, d)
        try:
            os.rename(src, dst)
            moves.append((src, dst))
        except OSError as e:
            print(f"[skip_demos] could not hide {src}: {e}")
    return moves


def _restore_hidden_dirs(moves):
    for src, dst in moves:
        try:
            if os.path.isdir(dst):
                os.rename(dst, src)
        except OSError as e:
            print(f"[skip_demos] could not restore {dst} -> {src}: {e}")


def _resolve_required_path(path_value, label):
    if not path_value:
        raise ValueError(f"Config error: missing required path for {label}.")
    path = os.path.abspath(path_value)
    if not os.path.exists(path):
        raise ValueError(f"Config error: {label} does not exist: {path}")
    return path


def _resolve_external_script(env_cfg, override_key, repo_key, relative_path, label):
    if env_cfg.get(override_key):
        return _resolve_required_path(env_cfg[override_key], override_key)
    repo_dir = env_cfg.get(repo_key)
    if not repo_dir:
        raise ValueError(
            f"Config error: set env.{override_key} or env.{repo_key} so {label} can be resolved."
        )
    return _resolve_required_path(os.path.join(repo_dir, relative_path), label)


def _parse_cuda_device_mapping(cuda_devices):
    cuda_devices = str(cuda_devices).strip()
    if cuda_devices == "-1":
        raise ValueError(
            "Config error: run_segmentation_parallel.py requires explicit env.cuda_devices "
            "because SAM2 child processes need visible-local --gpu_ids. "
            "Example: env.cuda_devices: \"7\"."
        )
    physical_gpu_ids = [gpu.strip() for gpu in cuda_devices.split(",") if gpu.strip()]
    if not physical_gpu_ids:
        raise ValueError("Config error: env.cuda_devices is empty.")
    local_gpu_ids = [str(i) for i in range(len(physical_gpu_ids))]
    return ",".join(physical_gpu_ids), local_gpu_ids


def sam2_outputs_exist(gsam_data_dir, num_objects, start_clicks=None):
    """Return True if all SAM2 pipeline outputs already exist and are complete.

    If start_clicks is provided, only check object IDs that each demo actually
    has clicks for (instead of assuming all demos need range(num_objects)).
    """
    gsam_path = Path(gsam_data_dir)
    if not gsam_path.exists():
        return False
    demo_dirs = [d for d in sorted(gsam_path.iterdir()) if d.is_dir() and d.name.startswith('demo_')]
    if not demo_dirs:
        return False
    for d in demo_dirs:
        rgb_dir = d / "rgb"
        if not rgb_dir.is_dir():
            continue
        rgb_count = len(list(rgb_dir.iterdir()))
        if rgb_count == 0:
            continue
        # Determine which object IDs this demo needs
        if start_clicks and d.name in start_clicks:
            obj_ids = [int(k) for k in start_clicks[d.name] if k not in ('start_frame', 'start_frames')]
        else:
            obj_ids = list(range(num_objects))
        for obj_id in obj_ids:
            mask_dir = d / f"masks_{obj_id}"
            if not mask_dir.is_dir():
                return False
            mask_count = len(list(mask_dir.iterdir()))
            if mask_count != rgb_count:
                print(f"  masks_{obj_id} count mismatch ({mask_count}/{rgb_count} rgb) in {d.name}, will re-run SAM2")
                return False
        combined_dir = d / "masks_combined"
        if not combined_dir.is_dir():
            return False
        combined_count = len([f for f in combined_dir.iterdir()])
        if combined_count != rgb_count:
            print(f"  masks_combined count mismatch ({combined_count}/{rgb_count} rgb) in {d.name}, will re-run SAM2")
            return False
    merged_combined = gsam_path / "merged_demos_combined"
    return merged_combined.is_dir() and any(merged_combined.iterdir())


def _write_summary(path, records):
    """Write a timing summary file with one section per completed step."""
    with open(path, "w") as f:
        for r in records:
            f.write(f"[{r['step']}]\n")
            f.write(f"  command:  {r['cmd']}\n")
            f.write(f"  log:      {r['log']}\n")
            f.write(f"  duration: {r['duration']:.1f}s\n")
            f.write(f"  status:   {r['status']}\n\n")
        total = sum(r['duration'] for r in records)
        f.write(f"TOTAL: {total:.1f}s\n")


def main():
    parser = argparse.ArgumentParser(description="Run GSAM + SAM2 segmentation pipeline (parallel)")
    parser.add_argument("--config", type=str, required=True, help="Path to config_scene.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)

    skip           = cfg['params'].get('skip', "")
    overwrite_gsam = cfg['params'].get('overwrite_gsam', False)
    overwrite_sam2 = cfg['params'].get('overwrite_sam2', False)
    click_source   = cfg['params'].get('click_source', 'gsam')
    manual_clicks_port = cfg['params'].get('manual_clicks_port', 7860)
    if click_source not in ('gsam', 'manual'):
        raise ValueError(f"params.click_source must be 'gsam' or 'manual', got: {click_source!r}")

    env_cfg  = cfg['env']
    data_cfg = cfg['data']

    # ★ REMOVED: an earlier block here read `env.gsam_repo` / `env.gsam_script` /
    #   `env.sam2_repo` and fell back to hardcoded /data-local/arnavb21/... paths. The three
    #   values it produced (GSAM_WORK_DIR, GSAM_SCRIPT, SAM2_WORK_DIR) were never read again:
    #   the paths this script actually uses are resolved ~50 lines below from
    #   `gsam_script_path` / `gsam_repo_dir` / `gsam_work_dir` / `sam2_repo_dir` /
    #   `sam2_work_dir`, which is what configs/recon_base.yaml supplies.
    #   Harmless, but it is exactly what makes a reader think the config keys are misspelled,
    #   and it left one person's home directory in the release for no reason.

    # The local GSAM driver uses no cloud API, so no extra subprocess env is needed.
    gsam_extra_env = None

    input_dir          = os.path.abspath(data_cfg['input_dir'])

    # Pick up EFS staging info written by the preprocessing shell + register an
    # exit-time rsync so segmentation outputs flow back to /mnt/efs without a
    # separate manual step.
    _read_stage_env(input_dir)
    _register_efs_rsync_on_exit(input_dir)
    # Object declaration: optional `data.objects` lets the user list final
    # labels and (per label) one or more component sub-masks. Hybrid labels
    # (>1 component) get OR-merged after SAM2 propagation by the collapse
    # step below. When present, this overrides the legacy
    # `class_name`/`num_objects`/`class_names_json` fields for everything
    # downstream of SAM2; SAM2 still sees the flat component count.
    objects_decl = data_cfg.get('objects', None)
    if objects_decl:
        if not isinstance(objects_decl, list) or not objects_decl:
            raise ValueError("data.objects must be a non-empty list")
        for j, obj in enumerate(objects_decl):
            if not isinstance(obj, dict) or 'name' not in obj or 'components' not in obj:
                raise ValueError(
                    f"data.objects[{j}] must be {{name, components}}; got: {obj!r}"
                )
            if not isinstance(obj['components'], list) or len(obj['components']) == 0:
                raise ValueError(
                    f"data.objects[{j}].components must be a non-empty list"
                )
        num_components = sum(len(o['components']) for o in objects_decl)
        num_labels     = len(objects_decl)
        # Postprocessing iterates final labels, so num_objects = num_labels.
        num_objects    = num_labels
        class_name     = data_cfg.get('class_name') or objects_decl[0]['name']
    else:
        class_name      = data_cfg['class_name']
        num_objects     = data_cfg.get('num_objects', 1)
        num_components  = num_objects  # legacy: 1 component per label
        num_labels      = num_objects
    colmap_dir_name    = data_cfg.get('colmap_dir_name', 'scene_colmap')

    # Config validation
    if not objects_decl and 'class_names_json' in data_cfg and num_objects == 1:
        raise ValueError(
            "Config error: 'class_names_json' is set but 'num_objects' is 1. "
            "Set 'num_objects' to the actual number of objects when using class_names_json."
        )
    center_crop_colmap = cfg['params'].get('center_crop_colmap', False)
    homo_overlap       = cfg['params'].get('homo_overlap', None)
    use_box_prompt     = cfg['params'].get('use_box_prompt', True)

    gsam_script = _resolve_external_script(
        env_cfg,
        "gsam_script_path",
        "gsam_repo_dir",
        "grounded_sam2_gd1.5_demo.py",
        "GSAM script",
    )
    gsam_work_dir = _resolve_required_path(
        env_cfg.get("gsam_work_dir", env_cfg.get("gsam_repo_dir")),
        "env.gsam_work_dir",
    )
    sam2_work_dir = _resolve_required_path(
        env_cfg.get("sam2_work_dir", env_cfg.get("sam2_repo_dir")),
        "env.sam2_work_dir",
    )
    sam2_video_script = _resolve_external_script(
        env_cfg,
        "sam2_video_script_path",
        "sam2_repo_dir",
        "notebooks/run_sam_video_parallel.py",
        "SAM2 video script",
    )
    generate_masked_rgb_script = _resolve_external_script(
        env_cfg,
        "generate_masked_rgb_script_path",
        "sam2_repo_dir",
        "generate_masked_rgb_parallel.py",
        "SAM2 masked RGB script",
    )
    pack_rgba_script = _resolve_required_path(
        env_cfg.get("pack_rgba_script_path", repo_path("data", "pack_rgba_parallel.py")),
        "pack_rgba script",
    )
    invert_masks_script = _resolve_required_path(
        env_cfg.get("invert_masks_script_path", repo_path("data", "invert_masks_parallel.py")),
        "invert_masks script",
    )
    sam2_sanity_check_script = _resolve_required_path(
        env_cfg.get("sam2_sanity_check_script_path", repo_path("segmentation_utils", "sam2_sanity_check.py")),
        "sam2_sanity_check script",
    )
    cuda_visible_str, local_gpu_ids = _parse_cuda_device_mapping(env_cfg['cuda_devices'])

    # gsam_data_dir: auto-redirect to cropped version when center_crop_colmap is set
    if center_crop_colmap and 'gsam_data_dir' not in data_cfg:
        gsam_data_dir = os.path.join(input_dir, 'il_frames_padded_cropped')
    else:
        gsam_data_dir = os.path.abspath(data_cfg.get('gsam_data_dir', os.path.join(input_dir, 'il_frames_padded')))

    # colmap_out_path is needed for invert_masks and sanity_check outputs
    effective_colmap_dir = colmap_dir_name
    if center_crop_colmap:
        effective_colmap_dir += "_cropped"
    if homo_overlap is not None:
        effective_colmap_dir += f"_homo{homo_overlap}"
    colmap_out_path = os.path.join(input_dir, effective_colmap_dir)

    gsam_output_dir    = os.path.join(input_dir, "gsam_outputs")
    global_frames_json = os.path.join(input_dir, "global_start_end_frames.json")
    start_clicks_json  = os.path.join(gsam_data_dir, "start_clicks.json")
    objects_json_path  = os.path.join(gsam_data_dir, "objects.json")
    seg_suffix = "_cropped" if center_crop_colmap else ""
    log_dir    = os.path.join(input_dir, "scene_logs", f"segmentation{seg_suffix}")
    os.makedirs(log_dir, exist_ok=True)

    # Persist objects.json next to start_clicks.json so manual_clicks_app
    # (and any future re-launch) can pick it up without re-parsing the YAML.
    if objects_decl:
        os.makedirs(gsam_data_dir, exist_ok=True)
        with open(objects_json_path, "w") as f:
            json.dump(objects_decl, f, indent=2)
        # Mirror final-label name → label idx for downstream tooling.
        label_mapping = {o['name']: j for j, o in enumerate(objects_decl)}
        with open(os.path.join(gsam_data_dir, "label_mapping.json"), "w") as f:
            json.dump(label_mapping, f, indent=2)

    # Remove previous log files to avoid confusion
    for f in Path(log_dir).glob("*.log"):
        f.unlink()

    # Dump merged config for reproducibility
    with open(os.path.join(log_dir, "run_config.yaml"), "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)

    # Rejoin the wandb run created by the preprocessing driver (no-op if absent)
    seg_run = wandb_logging.resume_run(input_dir)
    if seg_run is not None:
        seg_run.config.update({
            "segmentation_click_source": click_source,
            "segmentation_num_objects": num_objects,
            "segmentation_class_name": class_name,
        }, allow_val_change=True)

    # Timing summary state
    step_records = []
    summary_lock = threading.Lock()
    summary_path = os.path.join(log_dir, "summary.txt")

    # ---- Wandb logging helpers (segmentation stage) -------------------------
    def _wandb_log_demo_videos(prefix, mask_subdir, max_frames=12, fps=4):
        """For each demo under gsam_data_dir, sample frames from <demo>/<subdir>/
        and log as a short MP4 to wandb at key f"{prefix}/{demo}".
        """
        if wandb_logging.get_run() is None:
            return
        if not os.path.isdir(gsam_data_dir):
            return
        for d in sorted(os.listdir(gsam_data_dir)):
            demo_dir = os.path.join(gsam_data_dir, d)
            if not (d.startswith('demo_') and os.path.isdir(demo_dir)):
                continue
            sub = os.path.join(demo_dir, mask_subdir)
            if not os.path.isdir(sub):
                continue
            frames = sorted(
                os.path.join(sub, f) for f in os.listdir(sub) if f.endswith('.png')
            )
            if frames:
                wandb_logging.log_video_preview(
                    f"{prefix}/{d}", frames, fps=fps, max_frames=max_frames
                )

    def _wandb_log_clicks_table(clicks_path):
        if wandb_logging.get_run() is None or not os.path.exists(clicks_path):
            return
        with open(clicks_path) as f:
            clicks = json.load(f)
        rows = []
        for demo in sorted(clicks.keys()):
            entry = clicks[demo]
            sf = entry.get('start_frame') if isinstance(entry, dict) else None
            obj_keys = sorted(k for k in (entry.keys() if isinstance(entry, dict) else []) if k not in ('start_frame', 'start_frames'))
            for obj_id in obj_keys:
                pts = entry[obj_id]
                rows.append([demo, obj_id, sf, str(pts)])
        wandb_logging.log_table("step_gsam_clicks_table", rows,
                                columns=["demo", "obj_id", "start_frame", "points_or_bbox"])

    def _wandb_log_sanity_gifs(sanity_root):
        if wandb_logging.get_run() is None or not os.path.isdir(sanity_root):
            return
        wandb = wandb_logging._try_import_wandb()
        if wandb is None:
            return
        for d in sorted(os.listdir(sanity_root)):
            gif = os.path.join(sanity_root, d, "demo.gif")
            if os.path.exists(gif):
                wandb_logging.get_run().log({f"step_sanity/{d}": wandb.Video(gif, format="gif")})


    def run_step(step_name, cmd, log_file, **kwargs):
        """Wrapper around run_command that records timing and writes summary.txt."""
        t0 = time.time()
        status = "OK"
        try:
            run_command(cmd, log_file=log_file, **kwargs)
        except SystemExit:
            status = "FAILED"
            raise
        finally:
            elapsed = time.time() - t0
            with summary_lock:
                step_records.append({
                    "step": step_name,
                    "cmd": cmd,
                    "log": log_file,
                    "duration": elapsed,
                    "status": status,
                })
                _write_summary(summary_path, step_records)

    # -------------------------------------------------------------------------
    # Task -1: Crop IL Frames (only when center_crop_colmap is set)
    #   Produces: {input_dir}/il_frames_padded_cropped/demo_*/rgb/
    # -------------------------------------------------------------------------
    if center_crop_colmap:
        crop_frames_script = repo_path("crop_il_frames.py")
        run_step(
            "crop_il_frames",
            f"python3 {crop_frames_script} "
            f"--input_dir {os.path.join(input_dir, 'il_frames_padded')} "
            f"--output_dir {gsam_data_dir} "
            f"--video_path {os.path.join(input_dir, 'merged.mp4')}",
            log_file=os.path.join(log_dir, "00a_crop_il_frames.log"),
            env_name=env_cfg['sam2_env'],
            work_dir=input_dir,
            cuda_visible=env_cfg['cuda_devices'],
            conda_bin=env_cfg.get('conda_bin'),
        )

    # -------------------------------------------------------------------------
    # Task 0: GSAM Extraction
    #   Produces: {gsam_data_dir}/start_clicks.json
    # -------------------------------------------------------------------------
    # Discover expected demo names from gsam_data_dir, honoring skip_demos.json
    # so the click-completeness gate doesn't try to re-launch manual_clicks_app
    # for demos the user has already flagged as bad.
    skip_set_for_expected = _load_skip_set(input_dir)
    expected_demos = set()
    if os.path.isdir(gsam_data_dir):
        for d in os.listdir(gsam_data_dir):
            if not d.startswith('demo_') or not os.path.isdir(os.path.join(gsam_data_dir, d)):
                continue
            if d in skip_set_for_expected:
                continue
            expected_demos.add(d)

    def _gsam_clicks_complete(clicks_path, expected):
        """Return True if start_clicks.json has entries for all expected demos."""
        if not os.path.exists(clicks_path):
            return False
        clicks = json.load(open(clicks_path))
        missing = expected - set(clicks.keys())
        if missing:
            print(f"[INFO] start_clicks.json missing entries for: {sorted(missing)}")
            return False
        return True

    gsam_log = os.path.join(log_dir, "00_gsam_extraction.log")
    if 'gsam' in skip:
        assert os.path.exists(start_clicks_json), (
            f"GSAM is skipped but {start_clicks_json} does not exist. "
            f"Run without skipping GSAM first to generate it."
        )
    elif not overwrite_gsam and _gsam_clicks_complete(start_clicks_json, expected_demos):
        log_skip(gsam_log, f"clicks auto-skipped: {start_clicks_json} has all {len(expected_demos)} demos.")
        _wandb_log_clicks_table(start_clicks_json)
    elif click_source == 'manual':
        print("\n" + "="*70)
        print(f"Launching manual_clicks_app on port {manual_clicks_port}.")
        print(f"  data_dir: {gsam_data_dir}")
        print(f"  output:   {start_clicks_json}")
        print(f"Open http://localhost:{manual_clicks_port} in a browser, annotate")
        print("each demo, then click 'Save & Quit' to continue the pipeline.")
        print("="*70 + "\n")
        manual_cmd = (
            f"python3 {PIPELINE_DIR}/manual_clicks_app.py "
            f"--data_dir {gsam_data_dir} "
            f"--output_clicks_json {start_clicks_json} "
            f"--port {manual_clicks_port}"
        )
        if objects_decl:
            manual_cmd += f" --objects_json {objects_json_path}"
        run_step(
            "manual_clicks_app",
            manual_cmd,
            log_file=gsam_log,
            env_name=env_cfg['sam2_env'],
            work_dir=PIPELINE_DIR,
            cuda_visible=env_cfg['cuda_devices'],
        )
    else:
        if num_objects  == 1:
            gsam_cmd = (
                f"python3 {gsam_script} "
                f"--data_dir {gsam_data_dir} "
                f"--class_name \"{class_name}\" "
                f"--output_dir {gsam_output_dir}"
            )
            run_step(
                "gsam_extraction",
                gsam_cmd,
                log_file=gsam_log,
                env_name=env_cfg['gsam_env'],
                work_dir=gsam_work_dir,
                cuda_visible=env_cfg['cuda_devices'],
                conda_bin=env_cfg.get('conda_bin'),
            )
            _wandb_log_clicks_table(start_clicks_json)
        else:
            gsam_cmd = (
                f"python3 {gsam_script} "
                f"--data_dir {gsam_data_dir} "
                f"--class_names_json {data_cfg['class_names_json']} "
                f"--mapping_json {data_cfg['mapping']} "
                f"--output_dir {gsam_output_dir}"
            )
            run_step(
                "gsam_extraction_multi",
                gsam_cmd,
                log_file=gsam_log,
                env_name=env_cfg['gsam_env'],
                work_dir=gsam_work_dir,
                cuda_visible=env_cfg['cuda_devices'],
                conda_bin=env_cfg.get('conda_bin'),
            )
            _wandb_log_clicks_table(start_clicks_json)

    # -------------------------------------------------------------------------
    # Verification gate: pause after GSAM and wait for user confirmation.
    # Skipped when GSAM was skipped (e.g. manual_clicks_app already used).
    # -------------------------------------------------------------------------
    if 'gsam' in skip:
        print("\nGSAM skipped — verification gate also skipped "
              "(start_clicks.json assumed pre-validated).\n")
    elif click_source == 'manual':
        print("\nManual clicks captured via web app — verification gate skipped.\n")
    else:
        print("\n" + "="*70)
        print("GSAM extraction complete.")
        print(f"  GSAM outputs:     {gsam_output_dir}")
        print(f"  start_clicks.json: {start_clicks_json}")
        print("\nPlease verify the segmentation masks before continuing.")
        print("="*70)
        answer = ""
        # This gate is a deliberate human checkpoint: SAM2 tracking and everything after it
        # inherit these masks, so a bad detection is cheapest to catch here. It used to be an
        # unconditional input(), which is an EOFError in any detached/non-interactive run --
        # i.e. in every way these stages are actually launched. Two non-interactive paths:
        #   MOMASPLAT_ASSUME_VERIFIED=1  -> caller asserts it has already looked
        #   no tty                       -> stop cleanly and say how to continue
        if os.environ.get("MOMASPLAT_ASSUME_VERIFIED", "0") == "1":
            print("MOMASPLAT_ASSUME_VERIFIED=1 -- gate auto-confirmed by the caller.\n")
            answer = "yes"
        elif not os.isatty(0):
            print("stdin is not a terminal, so this gate cannot be answered here.")
            print("Look at the masks in the GSAM output directory above, then continue with:")
            print("    bin/momasplat reconstruct --domain <domain> --step track")
            raise SystemExit(0)
        while True:
            if answer in ("yes", "y"):
                break
            answer = input("Have you verified the segmentation masks? [yes/no]: ").strip().lower()
            if answer in ("yes", "y"):
                break
            elif answer in ("no", "n"):
                print("Pipeline paused. Re-run when verification is complete.")
                raise SystemExit(0)
            else:
                print("Please enter 'yes' or 'no'.")
        print("Verification confirmed. Continuing with SAM2 segmentation...\n")

    # -------------------------------------------------------------------------
    # skip_demos.json filter: drop user-flagged bad demos from start_clicks.json
    # so SAM2 (and downstream steps) won't process them. Populated by the user
    # post-manual-clicks based on what they saw in the click app.
    # -------------------------------------------------------------------------
    skip_set = _load_skip_set(input_dir)
    if skip_set:
        n_removed, removed = _filter_clicks_by_skip(start_clicks_json, skip_set)
        if n_removed:
            print(f"[skip_demos] Removed {n_removed} demo(s) from start_clicks.json: {removed}")
            print(f"            Backup at {start_clicks_json}.unfiltered.json")
        else:
            print(f"[skip_demos] {_skip_demos_path(input_dir)} present but no entries matched start_clicks.json")
        # Hide demo dirs from merge_demos / postprocess scripts that iterate
        # `demo_*` blindly (they don't read skip_demos.json themselves).
        # Restored on script exit.
        hidden_moves = _hide_skipped_demo_dirs(gsam_data_dir, skip_set)
        if hidden_moves:
            print(f"[skip_demos] Moved {len(hidden_moves)} demo dir(s) to {gsam_data_dir}/_skipped/ for postprocess")
            atexit.register(_restore_hidden_dirs, hidden_moves)

    # -------------------------------------------------------------------------
    # Task 1: SAM2 Video Segmentation (parallel across GPUs)
    #   Reads:   {gsam_data_dir}/start_clicks.json
    #   Produces: {gsam_data_dir}/demo_*/masks_* directories
    # -------------------------------------------------------------------------
    sam2_log = os.path.join(log_dir, "01_sam2_video.log")
    # In objects-mode, SAM2 sees the flat component count; the steady-state
    # check is "components are all moved aside AND label masks are built"
    # (post-collapse). Pre-collapse — components still at masks_<i>/ — also
    # counts as "SAM2 done; collapse pending." Either way, the collapse step
    # below is idempotent and is always invoked when objects_decl is set.
    # REMOVED 2026-09-17: this line referenced an undefined `gpu_ids` (NameError on every
    # SAM2 run) AND would have clobbered the correct value already computed above by
    # _parse_cuda_device_mapping(env_cfg['cuda_devices']), which returns the PHYSICAL ids.
    sc_data = json.load(open(start_clicks_json)) if os.path.exists(start_clicks_json) else None
    if objects_decl:
        sam2_can_skip = (
            _post_collapse_complete(gsam_data_dir, num_components, num_labels)
            or sam2_outputs_exist(gsam_data_dir, num_components, sc_data)
        )
    else:
        sam2_can_skip = sam2_outputs_exist(gsam_data_dir, num_objects, sc_data)

    if 'sam2' in skip:
        pass
    elif not overwrite_sam2 and sam2_can_skip:
        log_skip(sam2_log, f"SAM2 auto-skipped: outputs already exist in {gsam_data_dir}.")
    else:
        # ★ PHYSICAL ids, not visible-local. run_sam_video_parallel.py does
        #   os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        # in each worker -- it OVERWRITES the inherited mask instead of indexing into it,
        # so passing local 0..N-1 lands the workers on PHYSICAL GPUs 0..N-1. On 2026-09-17
        # that put 19GB+24GB onto two other users' cards while 6 and 7 sat empty.
        gpu_ids_str = ' '.join(cuda_visible_str.split(','))

        sam2_video_cmd = (
            f"python3 {sam2_video_script} "
            f"--root_dir {gsam_data_dir} "
            f"--clicks_json {start_clicks_json} "
            f"--num_objects {num_components} "
            + ("--use_box_prompt " if use_box_prompt else "")
            + f"{'--overwrite ' if overwrite_sam2 else ''}"
            + f"--gpu_ids {gpu_ids_str}"
        )
        run_step(
            "sam2_video_parallel",
            sam2_video_cmd,
            log_file=sam2_log,
            env_name=env_cfg['sam2_env'],
            work_dir=sam2_work_dir,
            cuda_visible=cuda_visible_str,
            conda_bin=env_cfg.get('conda_bin'),
        )

    # Collapse component masks → label masks. After this, masks_<j>/ holds
    # the OR-union of label j's component masks, and masks_components/<i>/
    # retains the raw per-component output. Downstream postprocessing then
    # operates on masks_<j>/ exactly as in the legacy single-component path.
    # The script is idempotent, so it's safe to run whenever SAM2 wasn't
    # skipped via skip='sam2'.
    if objects_decl and 'sam2' not in skip:
        collapse_cmd = (
            f"python3 {PIPELINE_DIR}/segmentation_utils/merge_components_parallel.py "
            f"--root_dir {gsam_data_dir} "
            f"--objects_json {objects_json_path} "
            f"--workers 16"
        )
        if overwrite_sam2:
            collapse_cmd += " --force"
        run_step(
            "collapse_components",
            collapse_cmd,
            log_file=os.path.join(log_dir, "01b_collapse_components.log"),
            env_name=env_cfg['sam2_env'],
            work_dir=PIPELINE_DIR,
            cuda_visible=cuda_visible_str,
        )

    # Log per-demo combined-mask preview MP4s (12 frames @ 4 fps)
    if 'sam2' not in skip:
        _wandb_log_demo_videos("step_sam2_masks_combined", "masks_combined")

    # -------------------------------------------------------------------------
    # Task 2: Postprocessing (per-object 02a/02b/02c + combined 03a/03b/03c/03d)
    #   Skipped via skip='postprocessing'.
    # -------------------------------------------------------------------------
    if 'postprocessing' in skip:
        log_skip(os.path.join(log_dir, "02_postprocessing.log"),
                 "Postprocessing skipped via skip='postprocessing'.")
    else:
        merged_demos_combined = os.path.join(gsam_data_dir, "merged_demos_combined")

        def per_object_wave(i):
            merged_demos_dir = os.path.join(gsam_data_dir, f"merged_demos_{i}")

            run_step(
                f"generate_masked_rgb_{i}",
                f"python3 {generate_masked_rgb_script} "
                f"--root_dir {gsam_data_dir} "
                f"--mask-dir masks_{i} "
                f"--output-dir masked_rgb_{i} "
                f"{'--overwrite ' if overwrite_sam2 else ''}"
                f"--workers 16",
                log_file=os.path.join(log_dir, f"02a_generate_masked_rgb_{i}.log"),
                env_name=env_cfg['sam2_env'],
                work_dir=sam2_work_dir,
                cuda_visible=env_cfg['cuda_devices'],
                conda_bin=env_cfg.get('conda_bin'),
            )
            _wandb_log_demo_videos(f"step_masked_rgb_{i}", f"masked_rgb_{i}")

            run_step(
                f"merge_demos_{i}",
                f"python3 merge_demos_parallel.py "
                f"--root_dir {gsam_data_dir} "
                f"--output_dir {merged_demos_dir} "
                f"--start_end_frame_json {global_frames_json} "
                f"--masks_dir masks_{i} "
                f"--masked_rgb_dir masked_rgb_{i} "
                f"--workers 16",
                log_file=os.path.join(log_dir, f"02b_merge_demos_{i}.log"),
                env_name=env_cfg['sam2_env'],
                work_dir=sam2_work_dir,
                cuda_visible=env_cfg['cuda_devices'],
                conda_bin=env_cfg.get('conda_bin'),
            )

            run_step(
                f"pack_rgba_{i}",
                f"python3 {pack_rgba_script} "
                f"--images-dir {merged_demos_dir}/rgb "
                f"--masks-dir {merged_demos_dir}/masks_{i} "
                f"--output-dir {merged_demos_dir}/images_rgba_{i} "
                f"--workers 16",
                log_file=os.path.join(log_dir, f"02c_pack_rgba_{i}.log"),
                env_name=env_cfg['sam2_env'],
                work_dir=sam2_work_dir,
                cuda_visible=env_cfg['cuda_devices'],
                conda_bin=env_cfg.get('conda_bin'),
            )

        # ★ per_object_wave WAS DEFINED AND NEVER CALLED (found 2026-10-19 on a from-scratch
        #   run). Nothing produced merged_demos_<i> or images_rgba_<i>, so 03d_sam2_sanity_check
        #   died on "Required directory not found: .../merged_demos_0" and the OBJECT
        #   reconstruction, which consumes images_rgba_<i>, had no input at all. Same class as the
        #   three NameErrors fixed in this file on 2026-09-17: referenced-but-never-wired code.
        for _i in range(num_objects):
            per_object_wave(_i)

        # --- Combined: generate masked RGB and merge demos ---
        merged_demos_combined = os.path.join(gsam_data_dir, "merged_demos_combined")

        run_step(
            "generate_masked_rgb_combined",
            f"python3 {generate_masked_rgb_script} "
            f"--root_dir {gsam_data_dir} "
            f"--mask-dir masks_combined "
            f"--output-dir masked_rgb_combined "
            f"--workers 16",
            log_file=os.path.join(log_dir, "03a_generate_masked_rgb_combined.log"),
            env_name=env_cfg['sam2_env'],
            work_dir=sam2_work_dir,
            cuda_visible=env_cfg['cuda_devices'],
            conda_bin=env_cfg.get('conda_bin'),
        )

        run_step(
            "merge_demos_combined",
            f"python3 merge_demos.py "
            f"--root_dir {gsam_data_dir} "
            f"--output_dir {merged_demos_combined} "
            f"--start_end_frame_json {global_frames_json} "
            f"--masks_dir masks_combined "
            f"--masked_rgb_dir masked_rgb_combined",
            log_file=os.path.join(log_dir, "03b_merge_demos_combined.log"),
            env_name=env_cfg['sam2_env'],
            work_dir=sam2_work_dir,
            cuda_visible=env_cfg['cuda_devices'],
            conda_bin=env_cfg.get('conda_bin'),
        )

        # Invert combined masks → scene_colmap/scene_masks (used by wild-gaussians)
        run_step(
            "invert_masks",
            f"python3 {invert_masks_script} "
            f"--masks_dir {merged_demos_combined}/masks_combined "
            f"--out_dir {colmap_out_path}/scene_masks "
            f"--global_start_end_json {global_frames_json} "
            f"--workers 16",
            log_file=os.path.join(log_dir, "03c_invert_masks.log"),
            env_name=env_cfg['sam2_env'],
            work_dir=sam2_work_dir,
            cuda_visible=env_cfg['cuda_devices'],
            conda_bin=env_cfg.get('conda_bin'),
        )

        # Sanity check visualisation
        run_step(
            "sam2_sanity_check",
            f"python3 {sam2_sanity_check_script} "
            f"--root_dir {gsam_data_dir} "
            f"--out_dir {input_dir}/sam2_sanity_check "
            f"--colmap_path {colmap_dir_name} "
            f"--num_objects {num_objects} "
            f"--global_start_end_json {global_frames_json}",
            log_file=os.path.join(log_dir, "03d_sam2_sanity_check.log"),
            env_name=env_cfg['sam2_env'],
            work_dir=sam2_work_dir,
            cuda_visible=env_cfg['cuda_devices'],
            conda_bin=env_cfg.get('conda_bin'),
        )
        _wandb_log_sanity_gifs(os.path.join(input_dir, "sam2_sanity_check"))

    # Log total segmentation wall time (sum of all sub-steps); per-step
    # timings used to clutter the panel and made the high-level "how long
    # did segmentation take" answer hard to spot.
    if wandb_logging.get_run() is not None and step_records:
        total = sum(r['duration'] for r in step_records)
        wandb_logging.log_step_timing("segmentation_total", total)


if __name__ == "__main__":
    try:
        main()
    finally:
        wandb_logging.finish()
