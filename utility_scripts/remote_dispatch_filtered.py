#!/usr/bin/env python3
"""
Dispatch pre-filtered grid-search configs to EC2 instances in parallel.

Workflow per config:
  1. Launch one g6e.xlarge from the obj-gsplat-template (custom user-data
     overriding the LT default — installs our pubkey from EFS, mounts EFS,
     idles. Does NOT run the full pipeline.)
  2. Wait for SSH-ready.
  3. rsync the pre-existing local filter output dir to the instance.
  4. rsync small scaffolding (metadata, scene_colmap, intrinsics, etc.).
  5. Ship the repo via `git archive` over SSH (no github access on instance).
  6. SSH and run `run_object_gsplat.py --config <pushed.yaml>` with
     skip="filter gsplat" so only VGGT + Sim3 + viz run.
  7. rsync the resulting output dir back to the local --root-dir.
  8. Terminate the instance (scoped to the exact instance-id we launched).

Designed to run as the second phase of grid_search_obj_gsplat.py --remote:
the orchestrator pre-runs filter locally, then hands a list of (config,
output-dir) tuples to this script for the GPU-bound stages.

CLI:
  python utility_scripts/remote_dispatch_filtered.py \\
      --root-dir /data/sateesh/3D-moma/man_drawer_merged_processed \\
      --filtered-pairs <json file with [{"config_path": ..., "filtered_dir": ..., "output_root": ...}, ...]> \\
      --max-concurrent 16

The pairs JSON tells the dispatcher exactly what to ship and where outputs
land. It is produced by the orchestrator's --remote planner.
"""
import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

LT_ID_DEFAULT = "lt-0183dacfe2757e7ff"
EFS_PUBKEY_DEFAULT = "/mnt/efs/.ssh_keys/grid_search_authorized_keys"
SSH_KEY_DEFAULT = str(Path.home() / ".ssh" / "id_ed25519")
SSH_OPTS = [
    "-o", "StrictHostKeyChecking=no",
    "-o", "UserKnownHostsFile=/dev/null",
    "-o", "LogLevel=ERROR",
    "-o", "ConnectTimeout=10",
]
WANDB_API_KEY_PATH_REMOTE = "/mnt/efs/.secrets/wandb_api_key"

# Custom user-data: install our pubkey, mount EFS, idle. Does NOT clone repo
# or run any pipeline (we ship + drive everything from this host).
USER_DATA = r"""#!/bin/bash
set -euxo pipefail
exec > >(tee /var/log/dispatch_userdata.log) 2>&1

EFS_ID="fs-01f9555447f7bce09"
PUBKEY_SRC="/mnt/efs/.ssh_keys/grid_search_authorized_keys"

yum -y install amazon-efs-utils awscli rsync || dnf -y install amazon-efs-utils awscli rsync

mkdir -p /mnt/efs
for i in $(seq 1 30); do
  mountpoint -q /mnt/efs && break
  mount -t efs -o tls "${EFS_ID}:/" /mnt/efs || true
  sleep 2
done
mountpoint -q /mnt/efs

mkdir -p /home/ec2-user/.ssh
chmod 700 /home/ec2-user/.ssh
if [ -f "$PUBKEY_SRC" ]; then
  cat "$PUBKEY_SRC" >> /home/ec2-user/.ssh/authorized_keys
fi
chmod 600 /home/ec2-user/.ssh/authorized_keys
chown -R ec2-user:ec2-user /home/ec2-user/.ssh

mkdir -p /data/run
chown -R ec2-user:ec2-user /data/run

touch /tmp/dispatch_ready
"""


def log(msg, prefix=""):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {prefix}{msg}", flush=True)


def aws_run(args, region):
    full = ["aws", "--region", region] + args
    res = subprocess.run(full, capture_output=True, text=True, timeout=120)
    if res.returncode != 0:
        raise RuntimeError(f"aws {' '.join(args[:3])}... failed: {res.stderr.strip()}")
    return res.stdout


def launch_instance(lt_id, region, batch, tag_name, user_data_path):
    spec = (
        f"ResourceType=instance,Tags=["
        f"{{Key=ManagedBy,Value=remote_dispatch_filtered}},"
        f"{{Key=DispatchBatch,Value={batch}}},"
        f"{{Key=Name,Value={tag_name}}}"
        f"]"
    )
    out = aws_run([
        "ec2", "run-instances",
        "--launch-template", f"LaunchTemplateId={lt_id},Version=$Latest",
        "--user-data", f"file://{user_data_path}",
        "--tag-specifications", spec,
        "--output", "json",
    ], region)
    iid = json.loads(out)["Instances"][0]["InstanceId"]
    return iid


def wait_for_private_ip(iid, region, timeout=300):
    deadline = time.time() + timeout
    while time.time() < deadline:
        out = aws_run([
            "ec2", "describe-instances",
            "--instance-ids", iid,
            "--query", "Reservations[0].Instances[0].PrivateIpAddress",
            "--output", "text",
        ], region)
        ip = out.strip()
        if ip and ip != "None":
            return ip
        time.sleep(5)
    raise TimeoutError(f"private IP never assigned for {iid}")


def ssh_run(ssh_key, host, cmd, timeout=60, capture=True):
    full = ["ssh", "-i", ssh_key] + SSH_OPTS + [f"ec2-user@{host}", cmd]
    if capture:
        return subprocess.run(full, capture_output=True, text=True, timeout=timeout)
    return subprocess.run(full, timeout=timeout)


def wait_for_ssh(ssh_key, host, sentinel="/tmp/dispatch_ready", timeout=600):
    """Poll SSH every 8s up to `timeout` seconds.

    Treats the inner subprocess.TimeoutExpired (instance still booting,
    SSH server not yet up) as "not ready, retry" — it is NOT a hard
    failure. The outer `timeout` budget is the only termination cause.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            res = ssh_run(ssh_key, host, f"test -f {sentinel}", timeout=15)
            if res.returncode == 0:
                return
        except subprocess.TimeoutExpired:
            pass  # SSH attempt hung — instance not ready yet, keep polling
        except Exception:
            pass  # any other transient ssh error — keep polling
        time.sleep(8)
    raise TimeoutError(f"SSH never came up on {host} after {timeout}s")


def rsync_to(ssh_key, host, src, dst):
    """rsync src (local path or trailing-slash dir) to ec2-user@host:dst."""
    cmd = [
        "rsync",
        "-e", f"ssh -i {ssh_key} {' '.join(SSH_OPTS)}",
        "-aHAX",
        src,
        f"ec2-user@{host}:{dst}",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if res.returncode != 0:
        raise RuntimeError(f"rsync to {host} failed: src={src} dst={dst}\n{res.stderr.strip()}")


def rsync_from(ssh_key, host, src, dst):
    cmd = [
        "rsync",
        "-e", f"ssh -i {ssh_key} {' '.join(SSH_OPTS)}",
        "-aHAX",
        f"ec2-user@{host}:{src}",
        dst,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if res.returncode != 0:
        raise RuntimeError(f"rsync from {host} failed: src={src} dst={dst}\n{res.stderr.strip()}")


def ship_repo(ssh_key, host, repo_root):
    """Send the repo's tracked files to /home/ec2-user/pipeline-momasplat on host
    via `git archive | tar -x`. Avoids github access on instance + skips
    untracked heavy dirs (_wandb_runtime_old, etc.)."""
    ssh_run(ssh_key, host,
            "rm -rf /home/ec2-user/pipeline-momasplat && mkdir -p /home/ec2-user/pipeline-momasplat",
            timeout=30)
    archive = subprocess.Popen(
        ["git", "-C", str(repo_root), "archive", "--format=tar", "HEAD"],
        stdout=subprocess.PIPE,
    )
    extract = subprocess.Popen(
        ["ssh", "-i", ssh_key] + SSH_OPTS + [
            f"ec2-user@{host}",
            "tar -x -C /home/ec2-user/pipeline-momasplat",
        ],
        stdin=archive.stdout,
    )
    archive.stdout.close()
    extract.wait(timeout=180)
    if extract.returncode != 0:
        raise RuntimeError(f"git archive ship to {host} failed (exit {extract.returncode})")


def terminate_instance(iid, region):
    try:
        aws_run(["ec2", "terminate-instances", "--instance-ids", iid], region)
    except Exception as e:
        log(f"WARN: terminate-instance {iid} failed: {e}")


def dispatch_one(pair, args, batch, ud_path):
    """Run the full per-config remote workflow for one filtered subset."""
    cfg_path     = Path(pair["config_path"]).resolve()
    filtered_dir = Path(pair["filtered_dir"]).resolve()
    output_root  = Path(pair["output_root"]).resolve()
    name         = filtered_dir.name  # e.g. filtered_obj_0_view1_r3_..._all_0.92
    tag_name     = f"dispatch-{name[:50]}"
    log_prefix   = f"[{name}] "

    log(f"launching instance...", log_prefix)
    iid = launch_instance(args.launch_template_id, args.region, batch, tag_name, ud_path)
    log(f"instance: {iid}", log_prefix)

    try:
        ip = wait_for_private_ip(iid, args.region)
        log(f"private IP: {ip}", log_prefix)
        wait_for_ssh(args.ssh_key, ip)
        log(f"ssh up", log_prefix)

        # Stage workspace
        ssh_run(args.ssh_key, ip,
                f"mkdir -p /data/run/configs /data/run/scene_colmap/colmap/sparse "
                f"/data/run/{name}",
                timeout=30)

        # Push filter output (just the images/ + minimal artifacts)
        log(f"rsync filter output ({filtered_dir.name})...", log_prefix)
        # Push the directory itself (the contents of filter output: images/, offsets.json,
        # inliers_per_image.npy, pipeline_logs/01_filter_frames.log, etc.)
        rsync_to(args.ssh_key, ip, str(filtered_dir) + "/", f"/data/run/{name}/")

        # Push scaffolding (small JSONs + scene_colmap/sparse + base config)
        root = Path(args.root_dir)
        for f in ("metadata.json", "intrinsics.json", "skip_demos.json",
                  "global_start_end_frames.json", "start_end_frames.json"):
            src = root / f
            if src.exists():
                rsync_to(args.ssh_key, ip, str(src), f"/data/run/{f}")
        rsync_to(args.ssh_key, ip, str(root / "scene_colmap" / "colmap" / "sparse") + "/",
                 "/data/run/scene_colmap/colmap/sparse/")
        base_cfg = root / "configs" / "base_obj_config.yaml"
        if base_cfg.exists():
            rsync_to(args.ssh_key, ip, str(base_cfg), "/data/run/configs/base_obj_config.yaml")

        # Push the vggt_demo_names JSON referenced by the config
        # Read the config, find demo_names_vggt
        cfg_data = open(cfg_path).read()
        import re
        m = re.search(r'demo_names_vggt:\s*([^\s]+)', cfg_data)
        if m:
            vp_json = m.group(1).strip().strip('"').strip("'")
            src = root / vp_json
            if src.exists():
                rsync_to(args.ssh_key, ip, str(src), f"/data/run/{vp_json}")

        # Push a remote-rooted version of the config (root_dir = /data/run, skip = filter gsplat).
        with open(cfg_path) as f:
            import yaml
            cfg = yaml.safe_load(f)
        cfg.setdefault("paths", {})["root_dir"] = "/data/run"
        params = cfg.setdefault("params", {})
        # Remote pipeline runs VGGT + Sim3 only. Filter output is pre-staged
        # at /data/run/<filter_dir>/, gsplat trainer is reserved for the
        # final-pick stage. REPLACE skip — earlier code did a union with
        # the input config's skip tokens, which broke when the orchestrator
        # passed a filter-only config (skip="vggt sim3 gsplat"). The union
        # then carried "vggt sim3" into the remote run too, no-op'ing it.
        params["skip"] = "filter gsplat"
        params["wandb_project"] = params.get("wandb_project") or "drawer_obj_gsplat_grid_remote"
        # OVERRIDE cuda_devices to "0" — EC2 g6e.xlarge has only one GPU
        # (index 0). The orchestrator's gpu_packing_remote round-robins
        # local GPU IDs (0,1,2,3) for filter-phase tmux pinning; those IDs
        # leak into the config and crash here ("No CUDA GPUs are available")
        # when they're 1/2/3 because the EC2 instance only sees index 0.
        cfg.setdefault("env", {})["cuda_devices"] = "0"
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as tmp:
            yaml.safe_dump(cfg, tmp, sort_keys=False, default_flow_style=False)
            remote_cfg_path = tmp.name
        rsync_to(args.ssh_key, ip, remote_cfg_path, f"/data/run/configs/{cfg_path.name}")
        os.unlink(remote_cfg_path)

        # Ship the repo (only tracked files — no wandb runtime, no data, no .git)
        log(f"shipping repo...", log_prefix)
        ship_repo(args.ssh_key, ip, REPO_ROOT)

        # Run the remote pipeline
        log(f"running remote VGGT+sim3...", log_prefix)
        remote_cmd = (
            "set -e; source /home/ec2-user/miniconda3/etc/profile.d/conda.sh; "
            "conda activate fastvggt; "
            f"if [ -f {WANDB_API_KEY_PATH_REMOTE} ]; then "
            f"  export WANDB_API_KEY=$(cat {WANDB_API_KEY_PATH_REMOTE}); fi; "
            "export WANDB_DIR=/tmp/wandb_dispatch; mkdir -p $WANDB_DIR; "
            f"cd /home/ec2-user/pipeline-momasplat && "
            f"python run_object_gsplat.py --config /data/run/configs/{cfg_path.name}"
        )
        res = ssh_run(args.ssh_key, ip, remote_cmd, timeout=args.run_timeout, capture=False)
        if res.returncode != 0:
            raise RuntimeError(f"remote pipeline exit code {res.returncode}")

        # Pull outputs back to local output_root
        log(f"rsync outputs back to {output_root}...", log_prefix)
        output_root.mkdir(parents=True, exist_ok=True)
        rsync_from(args.ssh_key, ip, f"/data/run/{name}/", str(output_root) + "/")

        log(f"DONE", log_prefix)
        return {"name": name, "status": "ok"}

    except Exception as e:
        log(f"FAILED: {e}", log_prefix)
        return {"name": name, "status": "fail", "error": str(e)}
    finally:
        terminate_instance(iid, args.region)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root-dir", required=True)
    p.add_argument("--filtered-pairs", required=True,
                   help="JSON file: list of {config_path, filtered_dir, output_root}")
    p.add_argument("--max-concurrent", type=int, default=16)
    p.add_argument("--launch-template-id", default=LT_ID_DEFAULT)
    p.add_argument("--region", default=os.environ.get("AWS_REGION", "us-east-1"))
    p.add_argument("--ssh-key", default=SSH_KEY_DEFAULT)
    p.add_argument("--run-timeout", type=int, default=3600,
                   help="Seconds before killing a remote pipeline run.")
    args = p.parse_args()

    pairs = json.loads(Path(args.filtered_pairs).read_text())
    log(f"loaded {len(pairs)} pair(s) from {args.filtered_pairs}")

    # Write user-data to a temp file once (reused across launches)
    ud_path = tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False).name
    Path(ud_path).write_text(USER_DATA)

    batch = datetime.utcnow().strftime("%Y%m%d-%H%M%S")
    log(f"batch={batch}  max_concurrent={args.max_concurrent}")

    results = []
    with cf.ThreadPoolExecutor(max_workers=args.max_concurrent) as ex:
        futs = {ex.submit(dispatch_one, pair, args, batch, ud_path): pair for pair in pairs}
        for fut in cf.as_completed(futs):
            results.append(fut.result())

    n_ok = sum(1 for r in results if r["status"] == "ok")
    log(f"=== batch {batch}: {n_ok}/{len(results)} ok ===")
    for r in results:
        if r["status"] != "ok":
            log(f"  FAIL {r['name']}: {r.get('error')}")

    os.unlink(ud_path)
    sys.exit(0 if n_ok == len(results) else 1)


if __name__ == "__main__":
    main()
