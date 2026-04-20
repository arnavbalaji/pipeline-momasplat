"""
Utility for calling the IK pipeline (ik_pipeline.py or ik_pipeline_rpc.py) as a subprocess.
"""

import os
import subprocess

IK_BASE_DIR = "/home/ec2-user/3dmoma-action-generation"


def call_ik_pipeline(cfg, demo_names):
    """Run the IK pipeline as a subprocess using the given config.

    Reads cfg["cam_deltas_json"] (with base_deltas) as poses_json.
    Renders robot images to cfg["ik_root_out_dir"].
    Expected to write a cam_deltas.json under ik_root_out_dir upon completion.

    Args:
        cfg: config dict (from render_cam_delta_nvs load_config_and_args)
        demo_names: list of demo names to process
    """
    script = "ik_pipeline_rpc.py" if cfg.get("use_rpc", True) else "ik_pipeline.py"
    script_path = os.path.join(IK_BASE_DIR, script)

    cmd = [
        "/home/ec2-user/miniconda3/bin/conda", "run", "--no-capture-output", "-n", cfg["ik_conda_env"],
        "python", script_path,
        "--data_dir", cfg["ik_data_dir"],
        "--root_out_dir", cfg["ik_root_out_dir"],
        "--poses_json", cfg["cam_deltas_json"],
        "--demo_name", ",".join(demo_names) if demo_names else "",
        "--scale", str(cfg["ik_scale"]),
        "--save_every", str(cfg["ik_save_every"]),
        "--use_depth_start_index", str(cfg["ik_use_depth_start_index"]),
        "--start_index_offset", str(cfg["ik_start_index_offset"]),
        # start_end_json is passed only if cfg["ik_start_end_json"] is explicitly set.
        # (The pipeline-scripts start_stop_json uses a 4-value format incompatible with ik_pipeline.)
    ]

    if cfg.get("ik_start_end_json"):
        cmd += ["--start_end_json", cfg["ik_start_end_json"]]
    if cfg.get("ik_original_rgb_path"):
        cmd += ["--original_rgb_path", cfg["ik_original_rgb_path"]]
    if cfg.get("cam_extrinsics_json"):
        cmd += ["--cam_extrinsics_json", cfg["cam_extrinsics_json"]]
    if cfg.get("cam_offset_json"):
        cmd += ["--cam_offset_json", cfg["cam_offset_json"]]
    if cfg.get("ik_save_images", True):
        cmd.append("--save_images")
    if cfg.get("ik_debug", False):
        cmd.append("--debug")
    if cfg.get("ik_step") is not None:
        cmd += ["--debug_step", str(cfg["ik_step"])]
    if cfg.get("ik_overwrite", False):
        cmd.append("--overwrite")
    if cfg.get("ik_single_frame", False):
        cmd.append("--single_frame")

    # Pass the EFS mirror of ik_root_out_dir so ik_pipeline can skip poses
    # whose outputs were migrated to EFS by a prior orchestrator run.
    efs_out_dir = cfg.get("efs_out_dir")
    out_dir = cfg.get("out_dir")
    if efs_out_dir and out_dir and efs_out_dir != out_dir:
        rel = os.path.relpath(cfg["ik_root_out_dir"], out_dir)
        cmd += ["--efs_root_out_dir", os.path.join(efs_out_dir, rel)]

    if cfg.get("use_rpc", True):
        cmd += [
            "--host", str(cfg.get("ik_host", "127.0.0.1")),
            "--port", str(cfg.get("ik_port", 5556)),
            "--connect_retry_interval", str(cfg.get("ik_connect_retry_interval", 5.0)),
        ]
    else:
        if cfg.get("ik_real_scene", False):
            cmd.append("--real_scene")
        cmd += ["--resolution", str(cfg.get("ik_resolution", 1080))]

    log_dir = os.path.join(cfg["ik_root_out_dir"], "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "ik_subprocess.log")

    print(f"[INFO] Calling IK pipeline: {' '.join(cmd)}", flush=True)
    print(f"[INFO] IK subprocess log -> {log_path}", flush=True)

    # Strip conda/python env vars so conda run -n <env> starts clean
    clean_env = {k: v for k, v in os.environ.items()
                 if not k.startswith(("CONDA_", "VIRTUAL_ENV"))
                 and k not in ("PYTHONPATH", "PYTHONHOME")}
    clean_env["PATH"] = os.environ.get("PATH", "")

    with open(log_path, "a") as log_f:
        log_f.write(f"\n=== IK call: {' '.join(cmd)} ===\n")
        log_f.flush()
        subprocess.run(
            cmd,
            check=True,
            cwd=IK_BASE_DIR,
            stdout=log_f,
            stderr=log_f,
            env=clean_env,
        )
