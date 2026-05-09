"""YAML + CLI config loaders for pipeline scripts."""

import argparse
import os
import yaml


def load_config_and_args():
    """Load YAML config then override with any explicitly provided CLI args."""
    parser = argparse.ArgumentParser(
        description="Camera-delta NVS: scene + object (+ robot) at perturbed camera poses."
    )
    parser.add_argument("--config", required=True, help="Path to YAML config file")

    # All config fields as optional CLI overrides
    parser.add_argument("--scene_checkpoint",  default=None)
    parser.add_argument("--scene_colmap_dir",  default=None)
    parser.add_argument("--scene_images_dir",  default=None)
    parser.add_argument("--scene_poses",       default=None)
    parser.add_argument("--object_ckpt",       default=None)
    parser.add_argument("--object_data_dir",   default=None)
    parser.add_argument("--object_poses",      default=None)
    parser.add_argument("--cam_deltas_json",   default=None)
    parser.add_argument("--delta_scale", type=float, default=None)
    parser.add_argument("--robot_dir",         default=None)
    parser.add_argument("--start_stop_json",   default=None)
    parser.add_argument("--out_dir",           default=None)
    parser.add_argument("--efs_out_dir",       default=None,
                        help="Final output dir (e.g. on EFS); results are moved here after generation")
    parser.add_argument("--demo_names", nargs="+", default=None)
    parser.add_argument("--sample_rate", type=int, default=None)
    parser.add_argument("--skip_initial_frames", type=int, default=None)
    parser.add_argument("--obj_alpha",   type=float, default=None)
    parser.add_argument("--robot_alpha", type=float, default=None)
    parser.add_argument("--depth_scale", type=float, default=None)
    parser.add_argument("--no_depth",    action="store_true", default=False)
    parser.add_argument("--fps",         type=int,   default=None)
    parser.add_argument("--save_frames", action="store_true", default=None)
    parser.add_argument("--save_videos", action="store_true", default=None)
    parser.add_argument("--save_depth_npy", action="store_true", default=None,
                        help="Save raw composed depth maps per frame as .npy")
    parser.add_argument("--save_h5",     action="store_true", default=None)
    parser.add_argument("--source_h5_dir", default=None,
                        help="Dir with source demo_*.h5 (required when --save_h5)")
    parser.add_argument("--h5_out_dir",  default=None,
                        help="Output dir for h5 files (default: out_dir/h5_saved)")
    parser.add_argument("--overwrite_h5", action="store_true", default=False)

    # IK pipeline args
    parser.add_argument("--render_robot", action="store_true", default=False,
                        help="Call IK pipeline before synthesis to render robot images")
    parser.add_argument("--use_rpc", action="store_true", default=False,
                        help="Use ik_pipeline_rpc.py (RPC) instead of ik_pipeline.py (local)")
    parser.add_argument("--ik_root_out_dir", default=None,
                        help="Output dir for IK pipeline robot images; defaults to out_dir/robot_renderings")
    parser.add_argument("--ik_start_end_json", default=None,
                        help="Path to start_end_frames JSON (3-value format) passed to ik_pipeline")

    # Delta subsampling
    parser.add_argument("--max_deltas", type=int, default=None,
                        help="Max deltas per demo (evenly subsample if more)")

    # Wandb logging
    parser.add_argument("--wandb_project", default=None,
                        help="Wandb project name (set to enable logging)")
    parser.add_argument("--wandb_run_name", default=None,
                        help="Wandb run name (default: basename of out_dir)")
    parser.add_argument("--wandb_run_id", default=None,
                        help="Wandb run ID for resuming/sharing a run across instances")
    parser.add_argument("--wandb_group", default=None,
                        help="Wandb group name to group related runs together")
    parser.add_argument("--wandb_job_type", default=None,
                        help="Wandb job type for filtering (e.g. rendering)")

    cli = parser.parse_args()

    with open(cli.config) as f:
        cfg = yaml.safe_load(f)

    # Stash absolute config path so downstream subprocesses (e.g. unified IK)
    # can re-load the same YAML.
    cfg["__config_path__"] = os.path.abspath(cli.config)

    # Apply CLI overrides
    for key in ["scene_checkpoint", "scene_colmap_dir", "scene_images_dir", "scene_poses",
                "object_ckpt", "object_data_dir", "object_poses", "cam_deltas_json",
                "delta_scale", "robot_dir", "start_stop_json", "out_dir", "demo_names",
                "sample_rate", "skip_initial_frames", "obj_alpha", "robot_alpha",
                "depth_scale", "fps"]:
        val = getattr(cli, key)
        if val is not None:
            cfg[key] = val
    if cli.efs_out_dir is not None:
        cfg["efs_out_dir"] = cli.efs_out_dir
    if cli.save_frames:
        cfg["save_frames"] = True
    if cli.save_videos:
        cfg["save_videos"] = True
    if cli.save_depth_npy:
        cfg["save_depth_npy"] = True
    if cli.save_h5:
        cfg["save_h5"] = True
    if cli.source_h5_dir is not None:
        cfg["source_h5_dir"] = cli.source_h5_dir
    if cli.h5_out_dir is not None:
        cfg["h5_out_dir"] = cli.h5_out_dir
    if cli.overwrite_h5:
        cfg["overwrite_h5"] = True
    if cli.no_depth:
        cfg["use_depth"] = False
    if cli.render_robot:
        cfg["render_robot"] = True
    if cli.use_rpc:
        cfg["use_rpc"] = True
    if cli.ik_root_out_dir is not None:
        cfg["ik_root_out_dir"] = cli.ik_root_out_dir
    if cli.ik_start_end_json is not None:
        cfg["ik_start_end_json"] = cli.ik_start_end_json
    if cli.max_deltas is not None:
        cfg["max_deltas"] = cli.max_deltas
    if cli.wandb_project is not None:
        cfg["wandb_project"] = cli.wandb_project
    if cli.wandb_run_name is not None:
        cfg["wandb_run_name"] = cli.wandb_run_name
    if cli.wandb_run_id is not None:
        cfg["wandb_run_id"] = cli.wandb_run_id
    if cli.wandb_group is not None:
        cfg["wandb_group"] = cli.wandb_group
    if cli.wandb_job_type is not None:
        cfg["wandb_job_type"] = cli.wandb_job_type

    # Defaults
    cfg.setdefault("delta_scale", 19.6)
    cfg.setdefault("robot_dir", None)
    cfg.setdefault("demo_names", [])
    cfg.setdefault("sample_rate", 1)
    cfg.setdefault("skip_initial_frames", 0)
    cfg.setdefault("obj_alpha", 1.0)
    cfg.setdefault("robot_alpha", 0.8)
    cfg.setdefault("depth_scale", 14.0)
    cfg.setdefault("use_depth", True)
    cfg.setdefault("fps", 4)
    cfg.setdefault("efs_out_dir", None)
    cfg.setdefault("save_frames", False)
    cfg.setdefault("save_videos", True)
    cfg.setdefault("save_depth_npy", False)
    cfg.setdefault("save_h5", False)
    cfg.setdefault("source_h5_dir", None)
    cfg.setdefault("h5_out_dir", None)
    cfg.setdefault("overwrite_h5", False)
    cfg.setdefault("scene_images_dir", None)

    # IK pipeline defaults
    cfg.setdefault("render_robot", False)
    cfg.setdefault("use_rpc", True)
    cfg.setdefault("ik_conda_env", None)
    cfg.setdefault("ik_data_dir", None)
    cfg.setdefault("ik_original_rgb_path", None)
    cfg.setdefault("ik_root_out_dir", None)
    cfg.setdefault("ik_cam_deltas_out", None)
    cfg.setdefault("cam_extrinsics_json", None)
    cfg.setdefault("cam_offset_json", None)
    cfg.setdefault("ik_scale", 1.0)
    cfg.setdefault("ik_save_images", True)
    cfg.setdefault("ik_save_every", 1)
    cfg.setdefault("ik_use_depth_start_index", 120)
    cfg.setdefault("ik_start_index_offset", 0)
    cfg.setdefault("ik_debug", False)
    cfg.setdefault("ik_step", None)
    cfg.setdefault("ik_overwrite", False)
    cfg.setdefault("ik_single_frame", False)
    cfg.setdefault("ik_start_end_json", None)
    cfg.setdefault("ik_host", "127.0.0.1")
    cfg.setdefault("ik_port", 5556)
    cfg.setdefault("ik_connect_retry_interval", 5.0)
    cfg.setdefault("ik_real_scene", False)
    cfg.setdefault("ik_resolution", 1080)
    cfg.setdefault("ik_start_end_json", None)

    # Delta subsampling default
    cfg.setdefault("max_deltas", None)

    # Wandb defaults
    cfg.setdefault("wandb_project", None)
    cfg.setdefault("wandb_run_name", None)
    cfg.setdefault("wandb_run_id", None)
    cfg.setdefault("wandb_group", None)
    cfg.setdefault("wandb_job_type", None)

    return cfg


# ---------------------------------------------------------------------------
# Composed NVS config loader
# ---------------------------------------------------------------------------

_ORBIT_AXIS_CHOICES = [
    "camera_up", "camera_right", "camera_fwd",
    "world_x", "world_y", "world_z",
]


def load_composed_nvs_config():
    """Load YAML config then override with any explicitly provided CLI args
    for test_composed_novel_view_synthesis.py."""
    parser = argparse.ArgumentParser(
        description="Composed NVS: orbit and offset videos with scene + object rendered together."
    )
    parser.add_argument("--config", required=True, help="Path to YAML config file")

    # All config fields as optional CLI overrides
    # Scene inputs
    parser.add_argument("--scene_checkpoint", default=None)
    parser.add_argument("--scene_colmap_dir", default=None)
    parser.add_argument("--scene_images_dir", default=None)
    parser.add_argument("--scene_poses", default=None)

    # Object inputs
    parser.add_argument("--object_ckpt", default=None)
    parser.add_argument("--object_data_dir", default=None)
    parser.add_argument("--object_poses", default=None)

    # Demo selection
    parser.add_argument("--start_stop_json", default=None)
    parser.add_argument("--demo_names", nargs="+", default=None)

    # Output
    parser.add_argument("--out_dir", default=None)

    # Orbit options
    parser.add_argument("--orbit_frames", type=int, default=None)
    parser.add_argument("--orbit_radius", type=float, default=None)
    parser.add_argument("--orbit_angle", type=float, default=None)
    parser.add_argument("--orbit_axis", default=None, choices=_ORBIT_AXIS_CHOICES)

    # Offset options
    parser.add_argument("--offset_frames", type=int, default=None)
    parser.add_argument("--offset_horiz", type=float, default=None)
    parser.add_argument("--offset_vert", type=float, default=None)

    # Video options
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument("--save_frames", action="store_true", default=False)
    parser.add_argument("--no_collage", action="store_true", default=False)

    # Reconstruction options
    parser.add_argument("--reconstruction", action="store_true", default=False)
    parser.add_argument("--recon_sample_rate", type=int, default=None)

    # Wandb
    parser.add_argument("--wandb_project", default=None)
    parser.add_argument("--wandb_run_name", default=None)
    parser.add_argument("--log_wandb", action="store_true", default=False)

    cli = parser.parse_args()

    with open(cli.config) as f:
        cfg = yaml.safe_load(f)

    # Apply CLI overrides (non-None values only)
    for key in ["scene_checkpoint", "scene_colmap_dir", "scene_images_dir", "scene_poses",
                "object_ckpt", "object_data_dir", "object_poses",
                "start_stop_json", "demo_names", "out_dir",
                "orbit_frames", "orbit_radius", "orbit_angle", "orbit_axis",
                "offset_frames", "offset_horiz", "offset_vert",
                "fps", "recon_sample_rate",
                "wandb_project", "wandb_run_name"]:
        val = getattr(cli, key)
        if val is not None:
            cfg[key] = val
    # Boolean flags — only override when explicitly set on CLI
    if cli.save_frames:
        cfg["save_frames"] = True
    if cli.no_collage:
        cfg["no_collage"] = True
    if cli.reconstruction:
        cfg["reconstruction"] = True
    if cli.log_wandb:
        cfg["log_wandb"] = True

    # Defaults
    cfg.setdefault("scene_images_dir", None)
    cfg.setdefault("scene_poses", None)
    cfg.setdefault("demo_names", [])
    cfg.setdefault("orbit_frames", 30)
    cfg.setdefault("orbit_radius", 3.0)
    cfg.setdefault("orbit_angle", 15.0)
    cfg.setdefault("orbit_axis", "world_y")
    cfg.setdefault("offset_frames", 30)
    cfg.setdefault("offset_horiz", 1.0)
    cfg.setdefault("offset_vert", 0.5)
    cfg.setdefault("fps", 5)
    cfg.setdefault("save_frames", False)
    cfg.setdefault("no_collage", False)
    cfg.setdefault("reconstruction", False)
    cfg.setdefault("recon_sample_rate", 10)
    cfg.setdefault("wandb_project", "3dmoma_pipeline")
    cfg.setdefault("wandb_run_name", None)
    cfg.setdefault("log_wandb", False)

    return cfg
