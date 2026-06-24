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

from pipeline_utils import load_config, run_command, log_skip, get_video_longside
from processing_utils import wandb_logging

PIPELINE_DIR = os.path.dirname(os.path.abspath(__file__))

# Defaults preserved for back-compat with configs that don't set these env keys.
DEFAULT_GSAM_REPO   = "/data/sateesh/gsam2/Grounded-SAM-2"
DEFAULT_GSAM_SCRIPT = "grounded_sam2_gd1.5_demo.py"
DEFAULT_SAM2_REPO   = "/home/ec2-user/sam2-momasplat"

def _skip_demos_path(input_dir):
    """Per-dataset skip_demos.json lives in the processed dataset dir
    (the `input_dir` of the segmentation config). No repo-root override."""
    return os.path.join(os.path.abspath(input_dir), "skip_demos.json")


def _read_stage_env(input_dir):
    """Hydrate ORIG_INPUT_DIR / ORIG_OUTPUT_ROOT from <input_dir>/.wandb_env if
    those env vars aren't already set. The preprocessing shell driver writes
    them there so segmentation knows where to rsync outputs back to.
    """
    if os.environ.get("ORIG_OUTPUT_ROOT"):
        return
    env_path = os.path.join(input_dir, ".wandb_env")
    if not os.path.exists(env_path):
        return
    try:
        for line in open(env_path):
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())
    except Exception as e:
        print(f"[stage] failed to read {env_path}: {e}")


def _register_efs_rsync_on_exit(input_dir):
    """Mirror local stage to ORIG_OUTPUT_ROOT (EFS) on exit, mirroring the
    EXIT-trap pattern in generate_initial_video_parallel.sh.

    Default behavior is DEFERRED — segmentation outputs stay on local NVMe so
    downstream stages keep reading from there. Set PIPELINE_DEFER_RSYNC=0 to
    opt back into auto-rsync at script exit. To trigger a manual sync at any
    point: `bash data/sync_to_efs.sh <input_dir>`.
    """
    orig = os.environ.get("ORIG_OUTPUT_ROOT")
    if not orig:
        return
    src = os.path.abspath(input_dir).rstrip("/") + "/"
    dst = orig.rstrip("/") + "/"
    if os.path.realpath(src.rstrip("/")) == os.path.realpath(dst.rstrip("/")):
        return  # input dir IS the orig — nothing to sync

    def _do_sync():
        if os.environ.get("PIPELINE_DEFER_RSYNC", "1") != "0":
            print(f"[stage] auto-rsync deferred (default). Local stage at {src}")
            print(f"        run `bash data/sync_to_efs.sh {input_dir}` to push to {dst}")
            return
        print(f"[stage] Syncing {src} -> {dst}")
        try:
            subprocess.run(["rsync", "-a", src, dst], check=False)
        except Exception as e:
            print(f"[stage] rsync failed: {e}")

    atexit.register(_do_sync)


def _load_skip_set(input_dir):
    """Read per-dataset skip_demos.json from the processed dataset dir
    (populated post-manual-clicks when the user identifies bad demos).
    Returns a set of demo names to skip in segmentation. Empty set when
    the file is missing.
    """
    path = _skip_demos_path(input_dir)
    if not os.path.exists(path):
        return set()
    try:
        with open(path) as f:
            return set(json.load(f).get("skip", []))
    except Exception as e:
        print(f"[skip_demos] failed to read {path}: {e}")
        return set()


def _hide_skipped_demo_dirs(gsam_data_dir, skip_set):
    """Move `<gsam_data_dir>/<demo>` for each demo in skip_set into
    `<gsam_data_dir>/_skipped/<demo>` before merge_demos / postprocess runs,
    so the SAM2-side scripts (which iterate `demo_*` blindly) don't pick up
    demos the user has flagged as bad. Returns the list of (src, dst) pairs
    we moved so a later restore can undo it.

    SAM2 propagation outputs (masks_*, masked_rgb_*) for these demos still
    sit on disk — they just don't get aggregated into merged_demos_*.
    """
    if not skip_set:
        return []
    skipped_root = os.path.join(gsam_data_dir, "_skipped")
    moves = []
    for demo in sorted(skip_set):
        src = os.path.join(gsam_data_dir, demo)
        if os.path.isdir(src):
            os.makedirs(skipped_root, exist_ok=True)
            dst = os.path.join(skipped_root, demo)
            os.rename(src, dst)
            moves.append((src, dst))
    return moves


def _restore_hidden_dirs(moves):
    for src, dst in moves:
        if os.path.isdir(dst) and not os.path.exists(src):
            os.rename(dst, src)


def _filter_clicks_by_skip(start_clicks_json, skip_set):
    """Drop skipped demos from start_clicks.json so SAM2 (and later steps)
    won't process them. Backs up the unfiltered original to *.unfiltered.json.
    Returns (count_removed, removed_names).
    """
    if not skip_set or not os.path.exists(start_clicks_json):
        return 0, []
    with open(start_clicks_json) as f:
        clicks = json.load(f)
    removed = sorted(d for d in skip_set if d in clicks)
    if not removed:
        return 0, []
    backup = start_clicks_json + ".unfiltered.json"
    if not os.path.exists(backup):
        with open(backup, "w") as f:
            json.dump(clicks, f, indent=2)
    for d in removed:
        clicks.pop(d, None)
    with open(start_clicks_json, "w") as f:
        json.dump(clicks, f, indent=2)
    return len(removed), removed


def _post_collapse_complete(gsam_data_dir, num_components, num_labels):
    """All demos have masks_components/<i>/ (i ∈ 0..C-1) AND masks_<j>/
    (j ∈ 0..N-1) populated to match rgb count. This is the steady state
    after a successful SAM2 + collapse_components run."""
    gsam_path = Path(gsam_data_dir)
    if not gsam_path.exists():
        return False
    saw_demo = False
    for d in sorted(gsam_path.iterdir()):
        if not (d.is_dir() and d.name.startswith("demo_")):
            continue
        rgb_dir = d / "rgb"
        if not rgb_dir.is_dir():
            continue
        rgb_count = len(list(rgb_dir.iterdir()))
        if rgb_count == 0:
            continue
        saw_demo = True
        comp_root = d / "masks_components"
        for i in range(num_components):
            if not (comp_root / str(i)).is_dir():
                return False
        for j in range(num_labels):
            mask_dir = d / f"masks_{j}"
            if not mask_dir.is_dir():
                return False
            if len(list(mask_dir.iterdir())) != rgb_count:
                return False
    return saw_demo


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

    # External repo locations (configurable; defaults preserve previous behavior)
    GSAM_WORK_DIR = env_cfg.get('gsam_repo', DEFAULT_GSAM_REPO)
    GSAM_SCRIPT   = os.path.join(GSAM_WORK_DIR, env_cfg.get('gsam_script', DEFAULT_GSAM_SCRIPT))
    SAM2_WORK_DIR = env_cfg.get('sam2_repo', DEFAULT_SAM2_REPO)

    # DDS API token for the cloud gd1.5 GSAM driver: read from the config (inline
    # value or a token file) and pass to the GSAM subprocess as $DDS_API_TOKEN,
    # so it never has to be hand-edited into the gsam script. No-op (None) for the
    # local driver, which uses no API.
    dds_api_token = env_cfg.get('dds_api_token')
    if not dds_api_token and env_cfg.get('dds_api_token_file'):
        _tok_path = os.path.expanduser(env_cfg['dds_api_token_file'])
        if os.path.isfile(_tok_path):
            dds_api_token = open(_tok_path).read().strip()
    gsam_extra_env = {"DDS_API_TOKEN": dds_api_token} if dds_api_token else None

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

    # Parse GPU IDs from cuda_devices string (e.g. "0" -> [0], "0,1" -> [0, 1])
    gpu_ids = [int(g.strip()) for g in str(env_cfg['cuda_devices']).split(',')]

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
        crop_frames_script = os.path.join(os.path.dirname(__file__), "crop_il_frames.py")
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
                f"python3 {GSAM_SCRIPT} "
                f"--data_dir {gsam_data_dir} "
                f"--class_name \"{class_name}\" "
                f"--output_dir {gsam_output_dir}"
            )
            run_step(
                "gsam_extraction",
                gsam_cmd,
                log_file=gsam_log,
                env_name=env_cfg['gsam_env'],
                work_dir=GSAM_WORK_DIR,
                cuda_visible=env_cfg['cuda_devices'],
                extra_env_vars=gsam_extra_env,
            )
            _wandb_log_clicks_table(start_clicks_json)
        else:
            gsam_cmd = (
                f"python3 {GSAM_SCRIPT} "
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
                work_dir=GSAM_WORK_DIR,
                cuda_visible=env_cfg['cuda_devices'],
                extra_env_vars=gsam_extra_env,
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
        while True:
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
    cuda_visible_str = ','.join(str(g) for g in gpu_ids)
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
        gpu_ids_str = ' '.join(str(g) for g in gpu_ids)

        sam2_video_cmd = (
            f"python3 notebooks/run_sam_video_parallel.py "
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
            work_dir=SAM2_WORK_DIR,
            cuda_visible=cuda_visible_str,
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
                f"python3 {SAM2_WORK_DIR}/generate_masked_rgb_parallel.py "
                f"--root_dir {gsam_data_dir} "
                f"--mask-dir masks_{i} "
                f"--output-dir masked_rgb_{i} "
                f"{'--overwrite ' if overwrite_sam2 else ''}"
                f"--workers 16",
                log_file=os.path.join(log_dir, f"02a_generate_masked_rgb_{i}.log"),
                env_name=env_cfg['sam2_env'],
                work_dir=SAM2_WORK_DIR,
                cuda_visible=env_cfg['cuda_devices'],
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
                work_dir=SAM2_WORK_DIR,
                cuda_visible=env_cfg['cuda_devices'],
            )

            run_step(
                f"pack_rgba_{i}",
                f"python3 {PIPELINE_DIR}/pack_rgba_parallel.py "
                f"--images-dir {merged_demos_dir}/rgb "
                f"--masks-dir {merged_demos_dir}/masks_{i} "
                f"--output-dir {merged_demos_dir}/images_rgba_{i} "
                f"--workers 16",
                log_file=os.path.join(log_dir, f"02c_pack_rgba_{i}.log"),
                env_name=env_cfg['sam2_env'],
                work_dir=SAM2_WORK_DIR,
                cuda_visible=env_cfg['cuda_devices'],
            )

        def combined_wave():
            run_step(
                "generate_masked_rgb_combined",
                f"python3 {SAM2_WORK_DIR}/generate_masked_rgb_parallel.py "
                f"--root_dir {gsam_data_dir} "
                f"--mask-dir masks_combined "
                f"--output-dir masked_rgb_combined "
                f"{'--overwrite ' if overwrite_sam2 else ''}"
                f"--workers 16",
                log_file=os.path.join(log_dir, "03a_generate_masked_rgb_combined.log"),
                env_name=env_cfg['sam2_env'],
                work_dir=SAM2_WORK_DIR,
                cuda_visible=env_cfg['cuda_devices'],
            )
            _wandb_log_demo_videos("step_masked_rgb_combined", "masked_rgb_combined")

            run_step(
                "merge_demos_combined",
                f"python3 merge_demos_parallel.py "
                f"--root_dir {gsam_data_dir} "
                f"--output_dir {merged_demos_combined} "
                f"--start_end_frame_json {global_frames_json} "
                f"--masks_dir masks_combined "
                f"--masked_rgb_dir masked_rgb_combined "
                f"{'--overwrite ' if overwrite_sam2 else ''}"
                f"--workers 16",
                log_file=os.path.join(log_dir, "03b_merge_demos_combined.log"),
                env_name=env_cfg['sam2_env'],
                work_dir=SAM2_WORK_DIR,
                cuda_visible=env_cfg['cuda_devices'],
            )

        # Per-object waves and the combined wave touch disjoint directories, so
        # run them concurrently. Cap parallelism so we don't blow up CPU when each
        # underlying script already uses --workers 16.
        post_parallel = cfg['params'].get('postprocess_parallel', min(num_objects + 1, 4))
        with ThreadPoolExecutor(max_workers=post_parallel) as ex:
            futures = [ex.submit(per_object_wave, i) for i in range(num_objects)]
            futures.append(ex.submit(combined_wave))
            for fut in futures:
                fut.result()

        # Invert combined masks → scene_colmap/scene_masks (used by wild-gaussians).
        # `data.scene_keep_objects` (list of parent names) lets the user keep
        # specific objects visible in the scene reconstruction — those parents'
        # masks are excluded from the union before inversion.
        invert_masks_log = os.path.join(log_dir, "03c_invert_masks.log")
        if 'invert_masks' in skip:
            log_skip(invert_masks_log, "invert_masks skipped via skip='invert_masks'.")
        else:
            keep_set = set(data_cfg.get('scene_keep_objects', []) or [])
            if keep_set:
                parent_names = ([o['name'] for o in objects_decl] if objects_decl
                                else [class_name])
                unknown = keep_set - set(parent_names)
                if unknown:
                    raise ValueError(
                        f"data.scene_keep_objects references unknown parents: {sorted(unknown)}. "
                        f"Known parents: {parent_names}"
                    )
                invert_dirs = [
                    f"{gsam_data_dir}/merged_demos_{j}/masks_{j}"
                    for j, name in enumerate(parent_names) if name not in keep_set
                ]
                if not invert_dirs:
                    raise ValueError(
                        "data.scene_keep_objects keeps every parent — nothing left "
                        "to carve out of the scene mask."
                    )
                masks_arg = "--masks_dirs " + " ".join(invert_dirs)
                print(f"[invert_masks] keeping {sorted(keep_set)} in scene; "
                      f"inverting union of {invert_dirs}")
            else:
                masks_arg = f"--masks_dir {merged_demos_combined}/masks_combined"
            run_step(
                "invert_masks",
                f"python3 {PIPELINE_DIR}/data/invert_masks_parallel.py "
                f"{masks_arg} "
                f"--out_dir {colmap_out_path}/scene_masks "
                f"--global_start_end_json {global_frames_json} "
                f"--workers 16",
                log_file=invert_masks_log,
                env_name=env_cfg['sam2_env'],
                work_dir=SAM2_WORK_DIR,
                cuda_visible=env_cfg['cuda_devices'],
            )

        # Sanity check visualisation
        run_step(
            "sam2_sanity_check",
            f"python3 {PIPELINE_DIR}/segmentation_utils/sam2_sanity_check.py "
            f"--root_dir {gsam_data_dir} "
            f"--out_dir {input_dir}/sam2_sanity_check "
            f"--colmap_path {colmap_dir_name} "
            f"--num_objects {num_objects} "
            f"--global_start_end_json {global_frames_json}",
            log_file=os.path.join(log_dir, "03d_sam2_sanity_check.log"),
            env_name=env_cfg['sam2_env'],
            work_dir=SAM2_WORK_DIR,
            cuda_visible=env_cfg['cuda_devices'],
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
