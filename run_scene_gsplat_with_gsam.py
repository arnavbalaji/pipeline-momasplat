import os
import time
import argparse

from pipeline_utils import load_config, run_command, get_video_longside, repo_path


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
    parser = argparse.ArgumentParser(description="Run Scene COLMAP + Wild-Gaussians Training + Interpolation")
    parser.add_argument("--config", type=str, required=True, help="Path to config_scene.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)

    skip = cfg['params'].get('skip', "")

    epic_code_dir = cfg['paths']['epic_fields_code_dir']
    env_cfg  = cfg['env']
    data_cfg = cfg['data']

    input_dir       = os.path.abspath(data_cfg['input_dir'])
    nav_demo        = data_cfg.get('nav_demo', None)
    remove_list     = data_cfg.get('remove_list', None)
    colmap_dir_name = data_cfg.get('colmap_dir_name', 'scene_colmap')
    colmap_subdir   = data_cfg.get('colmap_subdir', 'colmap')

    center_crop_colmap = cfg['params'].get('center_crop_colmap', False)
    homo_overlap       = cfg['params'].get('homo_overlap', None)
    colmap_dir_suffix  = cfg['params'].get('colmap_dir_suffix', '')

    # Video path fed to COLMAP (cropped version if center_crop_colmap is set)
    colmap_video = os.path.join(input_dir, "merged_cropped.mp4" if center_crop_colmap else "merged.mp4")

    # Shared frames dir — keyed to the video used so cropped/non-cropped never mix:
    #   merged.mp4         → shared_frames_merged/
    #   merged_cropped.mp4 → shared_frames_merged_cropped/
    video_stem = "merged_cropped" if center_crop_colmap else "merged"
    shared_frames_dir = os.path.join(input_dir, f"shared_frames_{video_stem}")

    # Derived paths — build suffix shared by colmap dir, gsplat output dir, and log dir
    effective_colmap_dir = colmap_dir_name
    if center_crop_colmap:
        effective_colmap_dir += "_cropped"
    if homo_overlap is not None:
        effective_colmap_dir += f"_homo{homo_overlap}"
    if colmap_dir_suffix:
        effective_colmap_dir += f"_{colmap_dir_suffix}"
    colmap_out_path = os.path.join(input_dir, effective_colmap_dir)

    # Scene masks: run_segmentation.py writes them WITHOUT the homo_overlap suffix.
    seg_effective_colmap_dir = colmap_dir_name
    if center_crop_colmap:
        seg_effective_colmap_dir += "_cropped"
    seg_colmap_out_path = os.path.join(input_dir, seg_effective_colmap_dir)
    scene_masks_path = os.path.join(seg_colmap_out_path, "scene_masks")

    # gsplat output: explicit override, or gsplat_scene_{suffix} mirroring the colmap dir suffix
    _gsplat_default = os.path.join(input_dir, "gsplat_scene" + effective_colmap_dir[len(colmap_dir_name):])
    gsplat_output_dir  = os.path.abspath(data_cfg.get('gsplat_output_dir', _gsplat_default))
    os.makedirs(gsplat_output_dir, exist_ok=True)
    global_frames_json = os.path.join(input_dir, "global_start_end_frames.json")
    log_dir            = os.path.join(input_dir, "scene_logs", effective_colmap_dir)
    os.makedirs(log_dir, exist_ok=True)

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

    # Dump the fully-merged config into the per-experiment log dir for reproducibility
    import yaml as _yaml
    dumped_cfg_path = os.path.join(log_dir, "run_config.yaml")
    with open(dumped_cfg_path, "w") as f:
        _yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
    print(f"Merged config written to: {dumped_cfg_path}")

    # Ensure run_segmentation.py was run first
    if "gsplat" not in skip:
        assert os.path.isdir(scene_masks_path) and any(os.scandir(scene_masks_path)), (
            f"scene_masks not found at {scene_masks_path}. "
            f"Run run_segmentation.py first to generate it."
        )

    # -------------------------------------------------------------------------
    # Task 2: COLMAP / Epic Fields Demo
    # -------------------------------------------------------------------------
    colmap_model_path = os.path.join(colmap_out_path, "colmap")
    if 'colmap' not in skip and os.path.isdir(colmap_model_path) and any(os.scandir(colmap_model_path)):
        print(f"Skipping COLMAP: model already exists at {colmap_model_path}")
    elif 'colmap' not in skip:
        # Optional center-crop: produces merged_cropped.mp4 used in place of merged.mp4
        if center_crop_colmap:
            crop_script = repo_path("center_crop_video.py")
            run_step(
                "center_crop",
                f"python3 {crop_script} "
                f"--input {input_dir}/merged.mp4 "
                f"--output {colmap_video}",
                log_file=os.path.join(log_dir, "04a_center_crop.log"),
                env_name=env_cfg['colmap_env'],
                work_dir=input_dir,
                cuda_visible=env_cfg['cuda_devices'],
                conda_bin=env_cfg.get('conda_bin'),
            )

        demo_script_path = os.path.join(epic_code_dir, "demo", "demo.py")
        opt_cam  = cfg['params'].get('opt_cam', False)
        parallel = cfg['params'].get('parallel', False)
        longside = cfg['params'].get('longside', None) or get_video_longside(colmap_video)
        print(f"Video long side: {longside}px")
        colmap_cmd = (
            f"python3 {demo_script_path} "
            f"--video_path {colmap_video} "
            f"--out_dir {colmap_out_path} "
            f"--start_end_frames {global_frames_json} "
            f"--longside {longside} "
            f"--shared_frames_dir {shared_frames_dir}"
        )
        if nav_demo is not None:
            nav_demo_str = ' '.join(nav_demo) if isinstance(nav_demo, list) else nav_demo
            colmap_cmd += f" --nav_demo {nav_demo_str}"
        if remove_list is not None:
            colmap_cmd += f" --remove_list {remove_list}"
        if opt_cam:
            colmap_cmd += " --opt_cam"
        if homo_overlap is not None:
            colmap_cmd += f" --homo_overlap {homo_overlap}"
        if parallel:
            colmap_cmd += " --parallel"
        run_step(
            "scene_colmap",
            colmap_cmd,
            log_file=os.path.join(log_dir, "04_scene_colmap.log"),
            env_name=env_cfg['colmap_env'],
            work_dir=epic_code_dir,
            cuda_visible=env_cfg['cuda_devices'],
            conda_bin=env_cfg.get('conda_bin'),
        )

    # -------------------------------------------------------------------------
    # Task 3: NerfBaselines Training
    # -------------------------------------------------------------------------
    if 'gsplat' not in skip:
        method = cfg['params'].get('method', 'wild-gaussians')
        num_iterations = cfg['params'].get('num_iterations', None)
        checkpoint = cfg['params'].get('checkpoint', None)
        images_path = os.path.abspath(data_cfg.get('images_path', shared_frames_dir))
        extra_vars = {"CUDA_LAUNCH_BLOCKING": "1"}
        data_arg = (
            f"{colmap_out_path}/{colmap_subdir}"
            f"#images_path={images_path}"
            f"&sampling_masks_path={scene_masks_path}"
        )
        train_cmd = (
            f"nerfbaselines train "
            f"--method {method} "
            f"--data '{data_arg}' "
            f"--output {gsplat_output_dir} "
            f"--save-iters 5000::5000"
        )
        if num_iterations is not None:
            train_cmd += f" --set iterations={num_iterations}"
        if checkpoint is not None:
            train_cmd += f" --checkpoint {checkpoint}"
        run_step(
            "nerfbaselines_train",
            train_cmd,
            log_file=os.path.join(log_dir, "05_nerfbaselines_train.log"),
            env_name=env_cfg['nerf_env'],
            work_dir=input_dir,
            cuda_visible=env_cfg['cuda_devices'],
            extra_env_vars=extra_vars,
            conda_bin=env_cfg.get('conda_bin'),
        )

    # -------------------------------------------------------------------------
    # Task 4: Frame Interpolation
    # -------------------------------------------------------------------------
    if 'interpolation' not in skip:
        extra_vars = {"CUDA_LAUNCH_BLOCKING": "1"}
        interpolation_script = os.path.abspath(
            data_cfg.get(
                'interpolation_script_path',
                repo_path("third_party", "object-gsplat", "interpolate_frames_with_outlier_detection.py"),
            )
        )
        if not os.path.exists(interpolation_script):
            raise ValueError(f"Config error: interpolation script does not exist: {interpolation_script}")
        interpolation_cmd = (
            f"python3 {interpolation_script} "
            f"--data_dir {colmap_out_path}/{colmap_subdir} "
            f"--il_start_end_frames_path {global_frames_json} "
            f"--out_npz {colmap_out_path}/scene_poses_interpolated.npz "
            f"--interpolate_to_end --perc 0"
        )
        run_step(
            "interpolation",
            interpolation_cmd,
            log_file=os.path.join(log_dir, "06_interpolation.log"),
            env_name=env_cfg['interp_env'],
            work_dir=input_dir,
            cuda_visible=env_cfg['cuda_devices'],
            extra_env_vars=extra_vars,
            conda_bin=env_cfg.get('conda_bin'),
        )


if __name__ == "__main__":
    main()
