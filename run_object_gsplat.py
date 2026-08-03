import yaml
import subprocess
import os
import shutil
import argparse
import sys
import time
import torch
import wandb

def deep_merge(base, override):
    """Recursively merge override dict into base dict. Override wins on conflicts."""
    merged = base.copy()
    for key, val in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(val, dict):
            merged[key] = deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def load_config(config_path):
    """Load a YAML config, optionally merging on top of a base config via 'base:' key."""
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    if "base" in cfg:
        base_path = cfg.pop("base")
        # Resolve relative to the config file's directory
        base_path = os.path.join(os.path.dirname(os.path.abspath(config_path)), base_path)
        with open(base_path, "r") as f:
            base_cfg = yaml.safe_load(f)
        cfg = deep_merge(base_cfg, cfg)
    return cfg


def run_command(cmd, env_name, work_dir, log_file=None, cuda_visible="0", extra_env=None):
    """
    Executes command with specific CUDA devices and directory.
    If log_file is provided, output is written to that file instead of the console.
    extra_env: optional dict of environment variables to prepend to the command.
    """

    print("Number of GPUs:", torch.cuda.device_count())

    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")

    print("Using CUDA_VISIBLE_DEVICES:", cuda_visible)

    # Locate conda. Common host layouts checked in order; first existing wins.
    CONDA = next((c for c in [
        "/data-local/arnavb21/miniconda3/bin/conda",
        "/home/ec2-user/miniconda3/bin/conda",
        "/data/sateesh/miniconda3/bin/conda",
        os.path.expanduser("~/miniconda3/bin/conda"),
        os.path.expanduser("~/anaconda3/bin/conda"),
    ] if os.path.exists(c)), "conda")
    env_prefix = (" ".join(f"{k}={v}" for k, v in extra_env.items()) + " ") if extra_env else ""
    if cuda_visible == "-1":
        full_cmd = f"{env_prefix}PYTHONUNBUFFERED=1 {CONDA} run --no-capture-output -n {env_name} {cmd}"
    else:
        full_cmd = f"{env_prefix}PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES={cuda_visible} {CONDA} run --no-capture-output -n {env_name} {cmd}"
    
    print(f"\n>>> Executing in [{env_name}] @ {work_dir}")
    print(f"Command: {cmd}")
    
    if log_file:
        print(f"Logging output to: {log_file}\n")
        # Ensure log directory exists
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        
        try:
            with open(log_file, "w", buffering=1) as f:
                proc = subprocess.Popen(
                    full_cmd, shell=True, cwd=work_dir,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, bufsize=1
                )
                for line in proc.stdout:
                    f.write(line)
                    f.flush()
                proc.wait()
                if proc.returncode != 0:
                    raise subprocess.CalledProcessError(proc.returncode, full_cmd)
        except subprocess.CalledProcessError as e:
            print(f"Command failed! Check log file for details: {log_file}")
            sys.exit(1)
    else:
        print("\n")
        try:
            subprocess.run(full_cmd, shell=True, check=True, cwd=work_dir)
        except subprocess.CalledProcessError as e:
            print(f"Command failed with error: {e}")
            sys.exit(1)

def validate_directories(root_dir, p, global_start_end_json, colmap_path, skip_string):
   # print(root_dir)
    assert os.path.exists(root_dir), f"Root directory does not exist: {root_dir}"


    
    if "sim3" not in skip_string:
        if global_start_end_json is not None:
            global_json_path = os.path.join(root_dir, global_start_end_json)
            assert os.path.exists(global_json_path), f"Global start/end frames JSON does not exist: {global_json_path}"
        assert os.path.exists(f"{colmap_path}"),\
         f"COLMAP sparse directory does not exist in: {colmap_path}"
    if "intrinsics_json" in p:
        intrinsics_path = os.path.join(root_dir, p['intrinsics_json'])
        assert os.path.exists(intrinsics_path), f"Intrinsics JSON does not exist: {intrinsics_path}"

    if "demo_names_vggt" in p:
        demo_names_path = os.path.join(root_dir, p['demo_names_vggt'])
        assert os.path.exists(demo_names_path), f"Demo names JSON does not exist: {demo_names_path}"



def main():
    parser = argparse.ArgumentParser(description="Run Updated Sim3 and Training Pipeline")
    parser.add_argument("--config", type=str, required=True, help="Path to config_sim3.yaml")
    
    args = parser.parse_args()


    cfg = load_config(args.config)
    #import pdb; pdb.set_trace()
    p = cfg['paths']
    m = cfg['params']
    dirs = cfg['script_dirs']
    env_cfg = cfg['env']
    skip_string = m.get('skip', '')
    suffix = m.get('suffix', '')
    root = os.path.abspath(p['root_dir'])
    # skip_demos.json (per-dataset, same file the scene pipeline reads): demos to exclude from
    # object reconstruction — both the filter's man-set AND VGGT's demo_names filtering.
    skip_demos = []
    _skip_path = os.path.join(root, "skip_demos.json")
    if os.path.exists(_skip_path):
        try:
            import json as _json
            skip_demos = list(_json.load(open(_skip_path)).get("skip", []))
        except Exception as _e:
            print(f"[run_object_gsplat] failed to read {_skip_path}: {_e}")
    if skip_demos:
        print(f"[run_object_gsplat] skip_demos: {skip_demos} (excluded from filter man-set + VGGT demo_names)")
    scene_colmap_dir = os.path.join(root, p['colmap_path'], "colmap", "sparse", "1")
    if not os.path.exists(scene_colmap_dir):
        scene_colmap_dir = os.path.join(root, p['colmap_path'], "colmap", "sparse", "0")
    validate_directories(root, p, m.get('global_json', None), scene_colmap_dir, skip_string)
    # Resolve Absolute Paths
    frames_base = os.path.join(root, p['il_frames_subdir']) if 'il_frames_subdir' in p else root
    if m.get('single_demo', False):
        obj_images_dir = os.path.join(frames_base, f"demo_1")
    else:
        obj_images_dir = os.path.join(frames_base, f"merged_demos_{m['object_index']}")
    
    # 1. Setup Log Directory
    # We will save logs inside the root/logs or the object specific folder to keep it clean
    # Here I put it in the object model root so logs travel with the data
    obj_model_root_base = os.path.join(root, f"filtered_obj_{m['object_index']}{suffix}_all_{m['iou_threshold']}")
    log_dir = os.path.join(obj_model_root_base, "pipeline_logs")
    os.makedirs(log_dir, exist_ok=True)

    filter_cmd = (
        f"python3 object_registration_utils/filter_frames.py "
        f"--input-dir {obj_images_dir} "
        f"--output-dir {obj_model_root_base} --object-index {m['object_index']} "
        f"--iou-threshold {m['iou_threshold']} "
    )
    # Pass scene_colmap_model only when the path exists. Without it, filter falls back to
    # `_collect_nav_frames` (no scene-pose validation) — fine when sim3 will run later or be skipped.
    if os.path.exists(scene_colmap_dir):
        filter_cmd += f"--scene_colmap_model {scene_colmap_dir} "
    else:
        print(f"[run_object_gsplat] scene_colmap not found at {scene_colmap_dir} — "
              f"filter will skip scene-pose validation of nav frames.")
    if m.get('center_crop', False):
        filter_cmd += " --center-crop"
    if m.get('nav_min_area_ratio') is not None:
        filter_cmd += f" --nav-min-area-ratio {m['nav_min_area_ratio']}"
    if m.get('skip_median_filter', False):
        filter_cmd += " --skip-median-filter"
    # --always-keep: combine the config list with the optional VGGT reference frame into a single
    # flag (argparse nargs='+' would otherwise keep only the last --always-keep occurrence).
    _always_keep = list(m.get('always_keep') or [])
    if m.get('reference_frame_idx') is not None:
        _always_keep.append(f"{int(m['reference_frame_idx']):06d}.png")
    if _always_keep:
        filter_cmd += f" --always-keep {' '.join(str(f) for f in _always_keep)}"
    # Per-demo first/last-frame anchoring is ON by default in filter_frames.py. Let the config
    # disable it — a demo's boundary frame can have the object off-center, so it survives the
    # filter's empty gate but becomes all-white after VGGT's center-crop (crashes the SfM step).
    if m.get('keep_first_frame_per_demo') is False:
        filter_cmd += " --no-keep-first-frame-per-demo"
    if m.get('keep_last_frame_per_demo') is False:
        filter_cmd += " --no-keep-last-frame-per-demo"
    if m.get('nav_stride') is not None:
        filter_cmd += f" --nav-stride {int(m['nav_stride'])}"
    if m.get('nav_last_n') is not None:
        filter_cmd += f" --nav-last-n {int(m['nav_last_n'])}"
    if m.get('post_filter_stride') is not None:
        filter_cmd += f" --post-filter-stride {int(m['post_filter_stride'])}"
    if m.get('exclude_frames'):
        excl = m['exclude_frames']
        excl_str = ' '.join(excl) if isinstance(excl, list) else str(excl)
        filter_cmd += f" --exclude-frames {excl_str}"
    if m.get('vggt_max_frames') is not None:
        filter_cmd += f" --vggt-max-frames {int(m['vggt_max_frames'])}"
    if m.get('maximum_gap') is not None:
        filter_cmd += f" --maximum-gap {m['maximum_gap']}"
    if m.get('min_mask_pixels') is not None:
        filter_cmd += f" --min-mask-pixels {int(m['min_mask_pixels'])}"
    if 'metadata_json' in p and 'global_json' in m:
        filter_cmd += f" --metadata_json {root}/{p['metadata_json']}"
        filter_cmd += f" --start_end_json {root}/{m['global_json']}"
        if m.get('nav_demo'):
            nav_demos_str = ' '.join(m['nav_demo']) if isinstance(m['nav_demo'], list) else m['nav_demo']
            filter_cmd += f" --nav_demos {nav_demos_str}"
        # Restrict the filter's man-demo set to the same whitelist VGGT uses,
        # so the post-filter cap (vggt_max_frames) and per-demo anchors operate
        # on the same demo universe VGGT will register.
        import json as _json
        _nav = m['nav_demo'] if isinstance(m.get('nav_demo'), list) else ([m['nav_demo']] if m.get('nav_demo') else [])
        _demo_names_file = m.get('demo_names_vggt') or p.get('demo_names_vggt')
        if _demo_names_file:
            _raw = _json.load(open(f"{root}/{_demo_names_file}"))
            _all_demos = _raw.get("demos", _raw) if isinstance(_raw, dict) else _raw
        else:
            _meta = _json.load(open(f"{root}/{p['metadata_json']}"))
            _all_demos = _meta.get("man", []) if isinstance(_meta, dict) else list(_meta)
        # Drop nav demos AND skip_demos from the filter's man-set.
        _drop = set(_nav) | set(skip_demos)
        _man_demos = [d for d in _all_demos if d not in _drop]
        if _man_demos:
            filter_cmd += f" --man_demos {' '.join(_man_demos)}"

    crop_cmd = (
        f"python3 rectangular_crop_with_mask.py "
        f"--rgb {obj_model_root_base}/images "
        f"--mask {obj_images_dir}/masks_{m['object_index']} "
        f"--output {obj_model_root_base}/images "
    )

    square_crop_cmd = (
        f"python3 crop_images_with_mask.py "
        f"--rgb {obj_model_root_base}/images "
        f"--mask {obj_images_dir}/masks_{m['object_index']} "
        f"--output {obj_model_root_base} "
    )
    
    if "filter" not in skip_string and not os.path.exists((f"{obj_model_root_base}/images")):
        # Note: We must ensure obj_model_root exists before we try to put logs in it,
        # but the filter command actually creates the folders. 
        # So we might want to put logs in 'root' temporarily or just create the dir now.
        os.makedirs(log_dir, exist_ok=True)
    
        run_command(
            filter_cmd,
            env_cfg.get('filter_env', env_cfg['conda_env']),
            dirs['rename_script_dir'],
            log_file=os.path.join(log_dir, "01_filter_frames.log"),
            cuda_visible=env_cfg['cuda_devices']
        )

    if m.get('rect_crop', False):

        if not os.path.exists((f"{obj_model_root_base}/offsets.json")):
            run_command(
                crop_cmd, 
                env_cfg['conda_env'], 
                dirs['rename_script_dir'], 
                log_file=os.path.join(log_dir, "01b_rect_crop.log"), 
                cuda_visible=env_cfg['cuda_devices']
            )

    if m.get('square_crop', False):
        if not os.path.exists((f"{obj_model_root_base}/offsets.json")):
            run_command(
                square_crop_cmd, 
                env_cfg['conda_env'], 
                dirs['rename_script_dir'], 
                log_file=os.path.join(log_dir, "01c_square_crop.log"), 
                cuda_visible=env_cfg['cuda_devices']
            )
    
    # Re-define these in case filter was skipped but variables are needed
    obj_model_root = obj_model_root_base
    sim3_root = os.path.join(obj_model_root, p['sim3_output_subpath'])
    os.makedirs(sim3_root, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True) # Ensure it exists if skipping filter
    outlier_k    = m.get('outlier_k',    10)
    outlier_perc = m.get('outlier_perc', 90.0)
    root_name = os.path.basename(root)
    wandb_name = m.get('wandb_name', f"{root_name}_obj_{m['object_index']}_iou_{m['iou_threshold']}")
    if m.get('rect_crop', False):
        wandb_name += "_rect_crop"
    if m.get('square_crop', False):
        wandb_name += "_square_crop"
    if m.get('center_crop', False):
        wandb_name += "_center_crop"
    if m.get('min_conf_thresh', None) is not None:
        wandb_name += f"_conf_{m['min_conf_thresh']}"
    if not m.get('use_ba', False):
        wandb_name += "_no_ba"
    if m.get('max_reproj_error', None) is not None:
        wandb_name += f"_maxrep_{m['max_reproj_error']}"
    if m.get('min_reproj_error', None) is not None:
        wandb_name += f"_minrep_{m['min_reproj_error']}"
    wandb_name += "_" + suffix if suffix else ""
    wandb_project = m.get('wandb_project', '3dmoma_pipeline')
    wandb_run = wandb.init(project=wandb_project, name=wandb_name)
    wandb_run_id = wandb_run.id
    wandb.finish()
    os.environ.pop("WANDB_SERVICE", None)
    wandb_env = {"WANDB_RUN_ID": wandb_run_id, "WANDB_RESUME": "allow", "WANDB_PROJECT": wandb_project, "WANDB_SERVICE": ""}
    # --- Task: VGGT / Colmap ---
    if "vggt" not in skip_string:
        # Note: The original code had a tuple format issue in filter_cmd strings 
        # (comma separated strings create a tuple, not a single string). 
        # I fixed the string concatenation logic below to be safe.
        if os.path.exists(f"{obj_model_root}/sparse_ba"):
            print(f"Found existing BA model at {obj_model_root}/sparse_ba, skipping VGGT/Colmap step.")
        else:
            vggt_cmd = (
                f"python3 eval/eval_custom_colmap.py --data_path {obj_model_root}/images "
                
                f"--wandb_name {wandb_name} "
            
                f"--output_path {obj_model_root}"
            )
            if m.get("use_ba"):
                vggt_cmd += " --use_ba "

            if 'global_json' in m:
                vggt_cmd += f" --start_end_frames {root}/{m['global_json']} "
            if 'intrinsics_json' in p:
                vggt_cmd += f" --intrinsics_json {root}/{p['intrinsics_json']} "
            if 'metadata_json' in p:
                import json as _json, tempfile
                _raw = _json.load(open(f"{root}/{p['metadata_json']}"))
                if isinstance(_raw.get("demos"), dict):
                    _demo_names = list(_raw["demos"].keys())          # rich format
                elif isinstance(_raw, dict):
                    _demo_names = [n for names in _raw.values() for n in names]  # flat {"nav": [...], "man": [...]}
                else:
                    _demo_names = list(_raw)
                if 'nav_demo' in m:
                    _nav = m['nav_demo'] if isinstance(m['nav_demo'], list) else [m['nav_demo']]
                    _demo_names = list(dict.fromkeys(_demo_names + _nav))  # union, preserving order
                if skip_demos:
                    _demo_names = [d for d in _demo_names if d not in set(skip_demos)]  # honor skip_demos at VGGT level
                _tmp = tempfile.NamedTemporaryFile(mode='w', suffix='_demo_names.json', delete=False)
                _json.dump(_demo_names, _tmp)
                _tmp.close()
                vggt_cmd += f" --demo_names_json {_tmp.name} "
            if 'demo_names_vggt' in m:
                vggt_cmd += f" --demo_names_json {root}/{m['demo_names_vggt']}"

            if 'min_reproj_error' in m:
                vggt_cmd += f" --min_reproj_error {m['min_reproj_error']} "

            if 'min_conf_thresh' in m:
                vggt_cmd += f" --min_conf_thresh {m['min_conf_thresh']} "

            if 'abs_conf_thresh' in m:
                vggt_cmd += f" --abs_conf_thresh {m['abs_conf_thresh']} "

            if 'vggt_max_frames' in m:
                vggt_cmd += f" --max_frames {int(m['vggt_max_frames'])} "

            if 'max_reproj_error' in m:
                vggt_cmd += f" --max_reproj_error {m['max_reproj_error']} "
            else:
                vggt_cmd += f" --max_reproj_error 40 "

            if 'sample' in m:
                vggt_cmd += f" --sample "

            if m.get('reference_frame_idx') is not None:
                ref_name = f"{int(m['reference_frame_idx']):06d}.png"
                vggt_cmd += f" --reference_frame_idx {ref_name} "

            if m.get('center_crop', False):
                vggt_cmd += " --use_center_crop"

            if m.get('use_depth_maps', False):
                vggt_cmd += " --use_depth_points"

            run_command(
                vggt_cmd,
                'fastvggt',
                dirs['vggt_script_dir'],
                log_file=os.path.join(log_dir, "02_vggt_colmap.log"),
                cuda_visible=env_cfg['cuda_devices'],
                extra_env=wandb_env
            )

        

      

    # --- Task: Copy Images ---
    if "gsplat" not in skip_string:
        copy_cmd = f"cp -r {obj_images_dir}/images_rgba_{m['object_index']}  {obj_model_root}/images_rgba"
        print(f"Running copy command manually (no log file needed for cp usually)...")
        # You can uncomment run_command if you want to log this too
        # run_command(copy_cmd, env_cfg['conda_env'], dirs['rename_script_dir'], log_file=os.path.join(log_dir, "04_copy_images.log"), cuda_visible=env_cfg['cuda_devices'])
        if not os.path.exists(os.path.join(obj_model_root, "images_rgba")):
            run_command(copy_cmd, env_cfg['conda_env'], dirs['rename_script_dir'], cuda_visible=env_cfg['cuda_devices'])
    if "sim3" not in skip_string:

        
        assert not os.path.exists(os.path.join(obj_model_root, "sparse_aligned")), "Aligned directory already exists! Remove it to re-run Sim3 estimation."
        # --- Task: Estimate Sim3 ---
        sim3_cmd = (
            f"python3 estimate_sim3_from_cameras.py "
            f"--model_scene {scene_colmap_dir} "
            f"--model_object {obj_model_root}/sparse_ba "
            f"--out_dir {sim3_root} "
            f"--nav_demo {' '.join(m['nav_demo']) if isinstance(m['nav_demo'], list) else m['nav_demo']} "
            f"--start_end_frame_json {root}/{m['global_json']} " #temp fix
        )
        if m.get('use_all_frames', False):
            sim3_cmd += " --use_all_frames"
        if m.get('filter_pose_outliers', False):
            sim3_cmd += " --filter_pose_outliers"
            if m.get('pose_outlier_zscore') is not None:
                sim3_cmd += f" --pose_outlier_zscore {float(m['pose_outlier_zscore'])}"
            if m.get('pose_outlier_min_inliers') is not None:
                sim3_cmd += f" --pose_outlier_min_inliers {int(m['pose_outlier_min_inliers'])}"
        # RANSAC sim3 (default: enabled). Set `sim3_ransac: false` to disable.
        if m.get('sim3_ransac', True):
            sim3_cmd += " --ransac"
            if m.get('ransac_scale_min') is not None:
                sim3_cmd += f" --ransac_scale_min {float(m['ransac_scale_min'])}"
            if m.get('ransac_scale_max') is not None:
                sim3_cmd += f" --ransac_scale_max {float(m['ransac_scale_max'])}"
            if m.get('ransac_res_thresh') is not None:
                sim3_cmd += f" --ransac_res_thresh {float(m['ransac_res_thresh'])}"
            if m.get('ransac_trials') is not None:
                sim3_cmd += f" --ransac_trials {int(m['ransac_trials'])}"
            if m.get('ransac_subset_size') is not None:
                sim3_cmd += f" --ransac_subset_size {int(m['ransac_subset_size'])}"

        run_command(
            sim3_cmd,
            "fastvggt",
            dirs['sim3_script_dir'],
            log_file=os.path.join(log_dir, "05_estimate_sim3.log"),
            cuda_visible=env_cfg['cuda_devices'],
            extra_env=wandb_env,
        )
            
        copy_cmd2 = f"cp -r {sim3_root}/{p['aligned_subfolder']} {obj_model_root}/sparse_aligned"

        # We can use run_command for the copy to capture any weird errors
        run_command(
            copy_cmd2,
            env_cfg['conda_env'],
            dirs['sim3_script_dir'],
            log_file=os.path.join(log_dir, "06_copy_aligned.log"),
            cuda_visible=env_cfg['cuda_devices']
        )

        # --- Task: Alignment visualization (scene PCD + cameras + aligned object PCD + transformed obj cameras) ---
        # Logs an interactive HTML and the aligned object PLY into the same wandb run.
        viz_html_path = os.path.join(sim3_root, "viz_alignment.html")
        aligned_ply_path = os.path.join(sim3_root, "object_aligned_sim3_pose_only.ply")
        obj_cams_npz_path = os.path.join(sim3_root, "object_cameras_transformed_sim3_pose_only.npz")
        if os.path.isfile(aligned_ply_path) and os.path.isfile(obj_cams_npz_path):
            viz_cmd = (
                f"python3 sim3_utils/plot_sparse_model.py "
                f"--model_path {scene_colmap_dir} "
                f"--extra_pcd {aligned_ply_path} "
                f"--extra_cameras {obj_cams_npz_path} "
                f"--output {viz_html_path} "
                f"--outlier_percentile 99 "
                f"--scene_label Scene "
            )
            run_command(
                viz_cmd,
                "fastvggt",
                dirs['sim3_script_dir'],
                log_file=os.path.join(log_dir, "06b_viz_alignment.log"),
                cuda_visible=env_cfg['cuda_devices'],
                extra_env=wandb_env,
            )
        else:
            print(f"[run_object_gsplat] skipping viz step — missing artifacts "
                  f"({aligned_ply_path} or {obj_cams_npz_path} not found).")

        # --- Task: Pre-Sim3 alignment visualization (object's own VGGT sparse_ba) ---
        # Always emit a second viz of the object in its native VGGT frame so the
        # parent wandb run carries both pre/post alignment side-by-side.
        # --extra_cameras passes object_cameras_original.npz purely as a names
        # filter so the displayed cameras match the post-align viz (= just the
        # frames sim3 actually used for alignment), not all VGGT-registered
        # cameras.
        pre_viz_html_path = os.path.join(sim3_root, "viz_object_pre_align.html")
        obj_sparse_ba = os.path.join(obj_model_root, "sparse_ba")
        obj_cams_orig_npz = os.path.join(sim3_root, "object_cameras_original.npz")
        if os.path.isdir(obj_sparse_ba) and os.listdir(obj_sparse_ba):
            pre_viz_cmd = (
                f"python3 sim3_utils/plot_sparse_model.py "
                f"--model_path {obj_sparse_ba} "
                f"--output {pre_viz_html_path} "
                f"--outlier_percentile 99 "
                f"--pre-align "
                f"--scene_label \"Object (pre-Sim3, VGGT frame)\" "
            )
            if os.path.isfile(obj_cams_orig_npz):
                pre_viz_cmd += f"--extra_cameras {obj_cams_orig_npz} "
            run_command(
                pre_viz_cmd,
                "fastvggt",
                dirs['sim3_script_dir'],
                log_file=os.path.join(log_dir, "06c_viz_pre_align.log"),
                cuda_visible=env_cfg['cuda_devices'],
                extra_env=wandb_env,
            )
        else:
            print(f"[run_object_gsplat] skipping pre-align viz step — "
                  f"{obj_sparse_ba} not found or empty.")

    # --- Task: Simple Trainer (Using Aligned Path) ---
    if "gsplat" not in skip_string:
        if "sim3" in skip_string:
            if not os.path.exists(os.path.join(obj_model_root, "sparse")):
                if os.path.exists(os.path.join(obj_model_root, "sparse_aligned")):
                    print("Sim3 skipped but sparse_aligned exists — using aligned poses.")
                    copy_cmd = f"cp -r {obj_model_root}/sparse_aligned {obj_model_root}/sparse"
                else:
                    print("Warning: Sim3 is skipped and no sparse_aligned found, gsplat trained on unaligned data!")
                    copy_cmd = f"cp -r {obj_model_root}/sparse_ba {obj_model_root}/sparse"
                run_command(copy_cmd, env_cfg['conda_env'], dirs['rename_script_dir'], log_file=os.path.join(log_dir, "06_copy_ba_for_gsplat.log"), cuda_visible=env_cfg['cuda_devices'])
        #else:
        #    obj_model_root = os.path.join(obj_model_root, "sparse_aligned")
        train_cmd = (
            f"python simple_trainer.py default "
            f"--data_dir  {obj_model_root} "
            f"--data_factor {m['data_factor']} "
            f"--result_dir {root}/{p['object_result_dir']}_iou_{m['iou_threshold']}_obj_{m['object_index']}_{suffix} "
            f"--pose_opt "
            f"--max_steps {m['max_steps']} "
            f"--wandb_name {wandb_name} "
            f"--wandb_project {wandb_project}"
        )

        run_command(
            train_cmd,
            env_cfg['conda_env'],
            dirs['trainer_script_dir'],
            log_file=os.path.join(log_dir, "07_gsplat_trainer.log"),
            cuda_visible=env_cfg['cuda_devices'],
            extra_env=wandb_env
        )

        # --- Task: Interpolate Frames (Using Aligned Path) ---
        use_smooth = m.get('smooth_interp', True)
        interp_script = "interpolate_poses_smooth.py" if use_smooth else "interpolate_frames_with_outlier_detection.py"
        interp_out_npz = f"{obj_model_root}/obj_poses_interpolated{'_smooth' if use_smooth else ''}.npz"
        interp_cmd = (
            f"python3 {interp_script} "
            f"--data_dir {obj_model_root} "
            f"--il_start_end_frames_path {root}/{m['global_json']} "
            f"--out_npz {interp_out_npz} "
            f"--k {outlier_k} "
            f"--perc {outlier_perc}"
        )

        run_command(
            interp_cmd,
            env_cfg['conda_env'],
            dirs['interpolate_script_dir'],
            log_file=os.path.join(log_dir, "08_interpolate.log"),
            cuda_visible=env_cfg['cuda_devices']
        )

if __name__ == "__main__":
    main()