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
    ik_variant = str(cfg.get("ik_variant", "rpc" if cfg.get("use_rpc", True) else "classic")).lower()
    if ik_variant == "unified":
        _call_ik_pipeline_unified(cfg, demo_names)
        return

    if cfg.get("use_rpc", True):
        script = cfg.get("ik_rpc_script", "ik_pipeline_rpc.py")
    else:
        script = "ik_pipeline.py"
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
        # Local ik_pipeline.py uses --debug_step; RPC variants use --step.
        step_flag = "--step" if script.startswith("ik_pipeline_rpc") else "--debug_step"
        cmd += [step_flag, str(cfg["ik_step"])]
    if cfg.get("ik_overwrite", False):
        cmd.append("--overwrite")
    if cfg.get("ik_single_frame", False):
        cmd.append("--single_frame")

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


def _call_ik_pipeline_unified(cfg, demo_names):
    """Invoke the unified sampler+IK script (sample_and_ik_unified.py).

    The unified script consumes the renderer's own YAML via --config and does
    its own sampling, so it does not take --poses_json.
    """
    script = cfg.get("ik_unified_script", "sample_and_ik_unified.py")
    script_path = os.path.join(IK_BASE_DIR, script)

    config_path = cfg.get("ik_unified_config") or cfg.get("__config_path__")
    if not config_path:
        raise RuntimeError(
            "ik_variant=unified requires the renderer's config path; "
            "set ik_unified_config or invoke via render_cam_delta_nvs.py "
            "(which stashes __config_path__)."
        )

    cmd = [
        "/home/ec2-user/miniconda3/bin/conda", "run", "--no-capture-output", "-n", cfg["ik_conda_env"],
        "python", script_path,
        "--config", config_path,
        "--ik_root_out_dir", cfg["ik_root_out_dir"],
    ]
    if demo_names:
        cmd += ["--demo_names", *demo_names]
    if cfg.get("ik_overwrite", False):
        cmd.append("--ik_overwrite")
    if cfg.get("ik_single_frame", False):
        cmd.append("--ik_single_frame")
    if cfg.get("cam_deltas_post_process", True) is False:
        cmd.append("--no_post_process")
    if cfg.get("head_practical_h1_range") is not None:
        cmd += ["--head_practical_h1_range", *[str(x) for x in cfg["head_practical_h1_range"]]]
    if cfg.get("head_practical_h2_range") is not None:
        cmd += ["--head_practical_h2_range", *[str(x) for x in cfg["head_practical_h2_range"]]]

    log_dir = os.path.join(cfg["ik_root_out_dir"], "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "ik_subprocess.log")

    print(f"[INFO] Calling unified IK pipeline: {' '.join(cmd)}", flush=True)
    print(f"[INFO] Unified IK subprocess log -> {log_path}", flush=True)

    clean_env = {k: v for k, v in os.environ.items()
                 if not k.startswith(("CONDA_", "VIRTUAL_ENV"))
                 and k not in ("PYTHONPATH", "PYTHONHOME")}
    clean_env["PATH"] = os.environ.get("PATH", "")

    with open(log_path, "a") as log_f:
        log_f.write(f"\n=== Unified IK call: {' '.join(cmd)} ===\n")
        log_f.flush()
        subprocess.run(
            cmd,
            check=True,
            cwd=IK_BASE_DIR,
            stdout=log_f,
            stderr=log_f,
            env=clean_env,
        )
