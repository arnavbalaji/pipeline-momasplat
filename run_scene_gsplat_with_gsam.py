import os
import argparse

from pipeline_utils import load_config, run_command, get_video_longside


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
    colmap_dir_name = data_cfg.get('colmap_dir_name', 'scene_colmap')

    center_crop_colmap = cfg['params'].get('center_crop_colmap', False)
    homo_overlap       = cfg['params'].get('homo_overlap', None)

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
    colmap_out_path = os.path.join(input_dir, effective_colmap_dir)

    # gsplat output: explicit override, or gsplat_scene_{suffix} mirroring the colmap dir suffix
    _gsplat_default = os.path.join(input_dir, "gsplat_scene" + effective_colmap_dir[len(colmap_dir_name):])
    gsplat_output_dir  = os.path.abspath(data_cfg.get('gsplat_output_dir', _gsplat_default))
    global_frames_json = os.path.join(input_dir, "global_start_end_frames.json")
    log_dir            = os.path.join(input_dir, "scene_logs", effective_colmap_dir)
    os.makedirs(log_dir, exist_ok=True)

    # Dump the fully-merged config into the per-experiment log dir for reproducibility
    import yaml as _yaml
    dumped_cfg_path = os.path.join(log_dir, "run_config.yaml")
    with open(dumped_cfg_path, "w") as f:
        _yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
    print(f"Merged config written to: {dumped_cfg_path}")

    # Ensure run_segmentation.py was run first
    scene_masks_dir = os.path.join(colmap_out_path, "scene_masks")
    assert os.path.isdir(scene_masks_dir) and any(os.scandir(scene_masks_dir)), (
        f"scene_masks not found at {scene_masks_dir}. "
        f"Run run_segmentation.py first to generate it."
    )

    # -------------------------------------------------------------------------
    # Task 2: COLMAP / Epic Fields Demo
    # -------------------------------------------------------------------------
    if 'colmap' not in skip:
        # Optional center-crop: produces merged_cropped.mp4 used in place of merged.mp4
        if center_crop_colmap:
            crop_script = os.path.join(os.path.dirname(__file__), "center_crop_video.py")
            run_command(
                f"python3 {crop_script} "
                f"--input {input_dir}/merged.mp4 "
                f"--output {colmap_video}",
                env_name=env_cfg['colmap_env'],
                work_dir=input_dir,
                log_file=os.path.join(log_dir, "04a_center_crop.log"),
                cuda_visible=env_cfg['cuda_devices']
            )

        demo_script_path = os.path.join(epic_code_dir, "demo", "demo.py")
        opt_cam  = cfg['params'].get('opt_cam', True)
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
            colmap_cmd += f" --nav_demo {nav_demo}"
        if opt_cam:
            colmap_cmd += " --opt_cam"
        if homo_overlap is not None:
            colmap_cmd += f" --homo_overlap {homo_overlap}"
        run_command(
            colmap_cmd,
            env_name=env_cfg['colmap_env'],
            work_dir=epic_code_dir,
            log_file=os.path.join(log_dir, "04_scene_colmap.log"),
            cuda_visible=env_cfg['cuda_devices']
        )

    # -------------------------------------------------------------------------
    # Task 3: NerfBaselines Training
    # -------------------------------------------------------------------------
    if 'gsplat' not in skip:
        method = cfg['params'].get('method', 'wild-gaussians')
        extra_vars = {"CUDA_LAUNCH_BLOCKING": "1"}
        train_cmd = (
            f"nerfbaselines train "
            f"--method {method} "
            f"--data {colmap_out_path}/colmap "
            f"--output {gsplat_output_dir}"
        )
        run_command(
            train_cmd,
            env_name=env_cfg['nerf_env'],
            work_dir=input_dir,
            log_file=os.path.join(log_dir, "05_nerfbaselines_train.log"),
            cuda_visible=env_cfg['cuda_devices'],
            extra_env_vars=extra_vars
        )

    # -------------------------------------------------------------------------
    # Task 4: Frame Interpolation
    # -------------------------------------------------------------------------
    if 'interpolation' not in skip:
        extra_vars = {"CUDA_LAUNCH_BLOCKING": "1"}
        interpolation_cmd = (
            f"python3 /data/sateesh/3D-moma/gsplat/interpolate_frames.py "
            f"--data_dir {colmap_out_path}/colmap "
            f"--il_start_end_frames_path {global_frames_json} "
            f"--out_npz {colmap_out_path}/scene_poses_interpolated.npz "
            f"--interpolate_to_end"
        )
        run_command(
            interpolation_cmd,
            env_name=env_cfg['interp_env'],
            work_dir=input_dir,
            log_file=os.path.join(log_dir, "06_interpolation.log"),
            cuda_visible=env_cfg['cuda_devices'],
            extra_env_vars=extra_vars
        )


if __name__ == "__main__":
    main()
