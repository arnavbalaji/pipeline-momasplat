import json
import time
import yaml
import os
import argparse
from pathlib import Path

from pipeline_utils import load_config, run_command, log_skip, get_video_longside

PIPELINE_DIR = os.path.dirname(os.path.abspath(__file__))

# Defaults preserved for back-compat with configs that don't set these env keys.
DEFAULT_GSAM_REPO   = "/data/sateesh/gsam2/Grounded-SAM-2"
DEFAULT_GSAM_SCRIPT = "grounded_sam2_gd1.5_demo.py"
DEFAULT_SAM2_REPO   = "/data/sateesh/sam2"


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
            obj_ids = [int(k) for k in start_clicks[d.name] if k != 'start_frame']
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

    input_dir          = os.path.abspath(data_cfg['input_dir'])
    class_name         = data_cfg['class_name']
    num_objects        = data_cfg.get('num_objects', 1)
    colmap_dir_name    = data_cfg.get('colmap_dir_name', 'scene_colmap')

    # Config validation
    if 'class_names_json' in data_cfg and num_objects == 1:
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
    seg_suffix = "_cropped" if center_crop_colmap else ""
    log_dir    = os.path.join(input_dir, "scene_logs", f"segmentation{seg_suffix}")
    os.makedirs(log_dir, exist_ok=True)

    # Remove previous log files to avoid confusion
    for f in Path(log_dir).glob("*.log"):
        f.unlink()

    # Dump merged config for reproducibility
    with open(os.path.join(log_dir, "run_config.yaml"), "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)

    # Timing summary state
    step_records = []
    summary_path = os.path.join(log_dir, "summary.txt")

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
    # Discover expected demo names from gsam_data_dir
    expected_demos = set()
    if os.path.isdir(gsam_data_dir):
        for d in os.listdir(gsam_data_dir):
            if d.startswith('demo_') and os.path.isdir(os.path.join(gsam_data_dir, d)):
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
    elif click_source == 'manual':
        print("\n" + "="*70)
        print(f"Launching manual_clicks_app on port {manual_clicks_port}.")
        print(f"  data_dir: {gsam_data_dir}")
        print(f"  output:   {start_clicks_json}")
        print(f"Open http://localhost:{manual_clicks_port} in a browser, annotate")
        print("each demo, then click 'Save & Quit' to continue the pipeline.")
        print("="*70 + "\n")
        run_step(
            "manual_clicks_app",
            f"python3 {PIPELINE_DIR}/manual_clicks_app.py "
            f"--data_dir {gsam_data_dir} "
            f"--output_clicks_json {start_clicks_json} "
            f"--port {manual_clicks_port}",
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
            )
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
            )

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
    # Task 1: SAM2 Video Segmentation (parallel across GPUs)
    #   Reads:   {gsam_data_dir}/start_clicks.json
    #   Produces: {gsam_data_dir}/demo_*/masks_* directories
    # -------------------------------------------------------------------------
    sam2_log = os.path.join(log_dir, "01_sam2_video.log")
    if 'sam2' in skip:
        pass
    elif not overwrite_sam2 and sam2_outputs_exist(gsam_data_dir, num_objects, json.load(open(start_clicks_json)) if os.path.exists(start_clicks_json) else None):
        log_skip(sam2_log, f"SAM2 auto-skipped: outputs already exist in {gsam_data_dir}.")
    else:
        gpu_ids_str = ' '.join(str(g) for g in gpu_ids)
        cuda_visible_str = ','.join(str(g) for g in gpu_ids)

        sam2_video_cmd = (
            f"python3 notebooks/run_sam_video_parallel.py "
            f"--root_dir {gsam_data_dir} "
            f"--clicks_json {start_clicks_json} "
            f"--num_objects {num_objects} "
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

    # -------------------------------------------------------------------------
    # Task 2: Postprocessing (per-object 02a/02b/02c + combined 03a/03b/03c/03d)
    #   Skipped via skip='postprocessing'.
    # -------------------------------------------------------------------------
    if 'postprocessing' in skip:
        log_skip(os.path.join(log_dir, "02_postprocessing.log"),
                 "Postprocessing skipped via skip='postprocessing'.")
    else:
        # --- Per-object: generate masked RGB, merge demos, pack RGBA ---
        for i in range(num_objects):
            merged_demos_dir = os.path.join(gsam_data_dir, f"merged_demos_{i}")

            run_step(
                f"generate_masked_rgb_{i}",
                f"python3 {SAM2_WORK_DIR}/generate_masked_rgb_parallel.py "
                f"--root_dir {gsam_data_dir} "
                f"--mask-dir masks_{i} "
                f"--output-dir masked_rgb_{i} "
                f"--workers 16",
                log_file=os.path.join(log_dir, f"02a_generate_masked_rgb_{i}.log"),
                env_name=env_cfg['sam2_env'],
                work_dir=SAM2_WORK_DIR,
                cuda_visible=env_cfg['cuda_devices'],
            )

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

        # --- Combined: generate masked RGB and merge demos ---
        merged_demos_combined = os.path.join(gsam_data_dir, "merged_demos_combined")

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

        # Invert combined masks → scene_colmap/scene_masks (used by wild-gaussians)
        invert_masks_log = os.path.join(log_dir, "03c_invert_masks.log")
        if 'invert_masks' in skip:
            log_skip(invert_masks_log, "invert_masks skipped via skip='invert_masks'.")
        else:
            run_step(
                "invert_masks",
                f"python3 {PIPELINE_DIR}/data/invert_masks_parallel.py "
                f"--masks_dir {merged_demos_combined}/masks_combined "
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


if __name__ == "__main__":
    main()
