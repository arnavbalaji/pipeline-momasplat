"""
Utility for calling the IK pipeline (ik_pipeline.py or ik_pipeline_rpc.py) as a subprocess.
"""

import os
import shutil
import subprocess


def _sibling(name, legacy):
    """A sibling repository, resolved from THIS file rather than from a home directory.

    In a momasplat-release checkout every repo is a submodule under third_party/, so the
    sibling is two levels up from processing_utils/. The old absolute path is kept as a
    fallback for a standalone clone, but it is no longer what makes this work: hardcoded it
    meant generation could only run on one machine.
    """
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # pipeline-momasplat
    cand = os.path.join(os.path.dirname(here), name)
    return cand if os.path.isdir(cand) else legacy


IK_BASE_DIR = _sibling("3dmoma-action-generation",
                       "/data-local/arnavb21/3dmoma-action-generation")


def _conda(cfg):
    """The conda binary to launch the IK environment with.

    `conda_bin` is resolved to an absolute path by momasplat/config.py before the run config is
    written, so the normal case is one dictionary lookup. This used to be a hardcoded path
    under one person's home, which is the whole of why generation did not run elsewhere.
    """
    c = cfg.get("conda_bin")
    if c and os.path.exists(c):
        return c
    for c in (os.environ.get("MOMASPLAT_CONDA"), os.environ.get("CONDA_EXE"),
              shutil.which("conda"),
              os.path.join(os.environ.get("CONDA_PREFIX", ""), "..", "..", "bin", "conda")):
        if c and os.path.exists(c):
            return c
    raise SystemExit(
        "ik_utils: cannot find conda, which is needed to launch the IK environment "
        f"({cfg.get('ik_conda_env')}).\n"
        "  Set `conda_bin` in configs/base.yaml, or export MOMASPLAT_CONDA=/path/to/bin/conda.")


def call_ik_pipeline(cfg, demo_names):
    ik_variant = str(cfg.get("ik_variant", "rpc" if cfg.get("use_rpc", True) else "classic")).lower()
    if ik_variant == "unified":
        return _call_unified_ik(cfg, demo_names)
    cfg = dict(cfg)
    cfg["_demo_names_for_log"] = demo_names

    if cfg.get("use_rpc", True):
        script = cfg.get("ik_rpc_script", "ik_pipeline_rpc.py")
    else:
        script = "ik_pipeline.py"
    script_path = os.path.join(IK_BASE_DIR, script)

    cmd = [
        _conda(cfg), "run", "--no-capture-output", "-n", cfg["ik_conda_env"],
        "python", script_path,
        "--data_dir", cfg["ik_data_dir"],
        "--root_out_dir", cfg["ik_root_out_dir"],
        "--poses_json", cfg["cam_deltas_json"],
        "--demo_name", ",".join(demo_names) if demo_names else "",
        "--scale", str(cfg["ik_scale"]),
        "--save_every", str(cfg["ik_save_every"]),
        "--use_depth_start_index", str(cfg["ik_use_depth_start_index"]),
        "--start_index_offset", str(cfg["ik_start_index_offset"]),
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

    _run_ik_cmd(cfg, cmd)


def _call_unified_ik(cfg, demo_names):
    script_path = os.path.join(IK_BASE_DIR, "sample_and_ik_unified.py")
    config_path = cfg.get("ik_unified_config") or cfg.get("__config_path__", "")
    cfg = dict(cfg)
    cfg["_demo_names_for_log"] = demo_names

    cmd = [
        _conda(cfg), "run", "--no-capture-output", "-n", cfg["ik_conda_env"],
        "python", script_path,
        "--config", config_path,
    ]
    if demo_names:
        cmd += ["--demo_names"] + list(demo_names)
    if cfg.get("ik_overwrite", False):
        cmd.append("--ik_overwrite")
    if cfg.get("ik_single_frame", False):
        cmd.append("--ik_single_frame")
    if cfg.get("num_samples") is not None:
        cmd += ["--num_samples", str(cfg["num_samples"])]
    if cfg.get("ik_root_out_dir"):
        cmd += ["--ik_root_out_dir", cfg["ik_root_out_dir"]]

    _run_ik_cmd(cfg, cmd)


def _run_ik_cmd(cfg, cmd):
    log_dir = os.path.join(cfg["ik_root_out_dir"], "logs")
    os.makedirs(log_dir, exist_ok=True)
    # Per-demo log path: when many instances share a single ik_root_out_dir
    # on EFS (e.g. parallel-launched demos for the same phase), all of them
    # writing the IK subprocess's stdout/stderr to a single
    # ik_subprocess.log over NFS serializes on EFS metadata and can stall
    # writes long enough that IsaacSim's internal processes die while the
    # parent subprocess still exits 0 — leaving the renderer to crash on a
    # missing cam_deltas.json. Suffix the log file by demo so each instance
    # writes to its own file.
    demo_names = cfg.get("_demo_names_for_log") or []
    suffix = "_" + "_".join(demo_names) if demo_names else ""
    log_path = os.path.join(log_dir, f"ik_subprocess{suffix}.log")

    cmd_str = " ".join(cmd)
    print(f"[INFO] Calling IK pipeline: {cmd_str}", flush=True)
    print(f"[INFO] IK subprocess log -> {log_path}", flush=True)

    clean_env = {k: v for k, v in os.environ.items()
                 if not k.startswith(("CONDA_", "VIRTUAL_ENV"))
                 and k not in ("PYTHONPATH", "PYTHONHOME")}
    clean_env["PATH"] = os.environ.get("PATH", "")

    with open(log_path, "a") as log_f:
        log_f.write(f"\n=== IK call: {cmd_str} ===\n")
        log_f.flush()
        subprocess.run(
            cmd,
            check=True,
            cwd=IK_BASE_DIR,
            stdout=log_f,
            stderr=log_f,
            env=clean_env,
        )
