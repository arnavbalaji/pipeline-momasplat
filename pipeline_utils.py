"""
Shared utilities for the 3D-MoMa pipeline scripts.
"""
import yaml
import subprocess
import os
import sys
from copy import deepcopy


def deep_merge(base, override):
    """Recursively merge override into a copy of base (override wins on conflicts)."""
    result = deepcopy(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = deep_merge(result[k], v)
        else:
            result[k] = deepcopy(v)
    return result


def load_config(config_path):
    """
    Load a config YAML. If it contains a base-config key, load the base first
    and deep-merge this config on top, so only changed keys need to be
    specified in the thin config.
    """
    config_path = os.path.abspath(config_path)
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    base_key = None
    if 'base_config' in cfg:
        base_key = 'base_config'
    elif 'base' in cfg:
        base_key = 'base'

    if base_key is not None:
        base_path = cfg.pop(base_key)
        if not os.path.isabs(base_path):
            base_path = os.path.join(os.path.dirname(config_path), base_path)
        base_path = os.path.abspath(base_path)
        base_cfg = load_config(base_path)   # supports chaining
        cfg = deep_merge(base_cfg, cfg)

    return cfg


def resolve_conda_bin(conda_bin=None):
    """Return an explicit conda executable path or fall back to `conda` from PATH."""
    return conda_bin or "conda"


def build_conda_run_command(cmd, env_name, cuda_visible="0", conda_bin=None):
    """Build the shell command used to launch a subprocess inside a Conda env."""
    conda_exe = resolve_conda_bin(conda_bin)
    conda_run = f"{conda_exe} run --no-capture-output -n {env_name} {cmd}"
    if str(cuda_visible) == "-1":
        return conda_run
    return f"CUDA_VISIBLE_DEVICES={cuda_visible} {conda_run}"


def repo_path(*parts):
    """Resolve a path relative to this repository checkout."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), *parts)


def run_command(cmd, env_name, work_dir, log_file=None, cuda_visible="0", extra_env_vars=None, conda_bin=None, fatal=True):
    """
    Executes command with specific CUDA devices, directory, and optional extra env vars.
    """
    full_cmd = build_conda_run_command(
        cmd,
        env_name,
        cuda_visible=cuda_visible,
        conda_bin=conda_bin,
    )

    print(f"\n>>> Executing in [{env_name}] @ {work_dir}")
    print(f"Command: {cmd}")
    print(f"Full command: {full_cmd}")

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    # Ensure conda is in PATH for subprocess calls. Derived from the conda binary we were
    # actually given: this used to be a hardcoded condabin under one person's home, so on any
    # other machine it prepended a directory that does not exist and did nothing at all.
    _cdir = os.path.dirname(os.path.abspath(conda_bin)) if conda_bin else ""
    if _cdir and os.path.isdir(_cdir) and _cdir not in env.get("PATH", "").split(os.pathsep):
        env["PATH"] = f"{_cdir}{os.pathsep}{env.get('PATH', '')}"
    if extra_env_vars:
        env.update(extra_env_vars)

    if log_file:
        print(f"Logging output to: {log_file}\n")
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        try:
            with open(log_file, "w") as f:
                subprocess.run(full_cmd, shell=True, check=True, cwd=work_dir, stdout=f, stderr=subprocess.STDOUT, env=env)
        except subprocess.CalledProcessError:
            print(f"Command failed! Check log file for details: {log_file}")
            if fatal:
                sys.exit(1)
            print("[run_command] non-fatal step failed; continuing.")
    else:
        print("\n")
        try:
            subprocess.run(full_cmd, shell=True, check=True, cwd=work_dir, env=env)
        except subprocess.CalledProcessError as e:
            print(f"Command failed with error: {e}")
            if fatal:
                sys.exit(1)
            print("[run_command] non-fatal step failed; continuing.")


def log_skip(log_file, message):
    """Write a skip notice to a log file and print it."""
    print(f"\n>>> {message}")
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    with open(log_file, "w") as f:
        f.write(message + "\n")


def get_video_longside(video_path):
    """Return the length of the longer dimension of a video using ffprobe."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=s=x:p=0", video_path],
        capture_output=True, text=True, check=True
    )
    w, h = map(int, result.stdout.strip().split("x"))
    return max(w, h)
