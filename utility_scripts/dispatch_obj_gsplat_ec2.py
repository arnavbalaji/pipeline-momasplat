#!/usr/bin/env python3
"""Concurrent EC2 dispatcher for run_object_gsplat.

For each `obj_config_*.yaml` under --configs-dir, launches one EC2 instance from
the obj-gsplat launch template, tagged with this run's DispatchBatch UUID.
Each instance reads its own ConfigPath tag, stages inputs, runs the pipeline,
rsyncs outputs back to EFS, drops a sentinel under <configs-dir>/.done/ and
self-terminates.

The dispatcher itself never calls terminate-instances. Use --abort-batch
(separate invocation) to scope-terminate THIS batch's still-pending/running
instances.

Concurrency is throttled via describe-instances filtered on
tag:DispatchBatch=<this-run-uuid>.
"""

import argparse
import datetime as dt
import json
import os
import shlex
import subprocess
import sys
import time
import uuid
from glob import glob
from pathlib import Path

DEFAULT_LT_FILE = Path.home() / ".config" / "obj_gsplat" / "launch_template_id"
TAG_MANAGED_BY = "dispatch_obj_gsplat_ec2"


def aws(args, region, capture=True):
    cmd = ["aws", "--region", region, "ec2", *args]
    res = subprocess.run(cmd, capture_output=capture, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"aws failed: {' '.join(shlex.quote(c) for c in cmd)}\n{res.stderr}")
    return res.stdout


def discover_configs(configs_dir, glob_pat, sentinel_dir, force):
    cfgs = sorted(glob(str(Path(configs_dir) / glob_pat)))
    if not force:
        cfgs = [c for c in cfgs if not (sentinel_dir / f"{Path(c).stem}.ok").exists()]
    return cfgs


def running_count(batch, region):
    out = aws([
        "describe-instances",
        "--filters",
        f"Name=tag:DispatchBatch,Values={batch}",
        f"Name=tag:ManagedBy,Values={TAG_MANAGED_BY}",
        "Name=instance-state-name,Values=pending,running,stopping,shutting-down",
        "--query", "Reservations[].Instances[].InstanceId",
        "--output", "json",
    ], region)
    return len(json.loads(out))


def launch_one(cfg_path, batch, lt_id, region, dry_run):
    cfg_basename = Path(cfg_path).stem
    tag_specs = (
        "ResourceType=instance,Tags=["
        f"{{Key=ConfigPath,Value={cfg_path}}},"
        f"{{Key=DispatchBatch,Value={batch}}},"
        f"{{Key=ManagedBy,Value={TAG_MANAGED_BY}}},"
        f"{{Key=Name,Value=objgsplat-{cfg_basename}}}"
        "]"
    )
    args = [
        "run-instances",
        "--launch-template", f"LaunchTemplateId={lt_id},Version=$Default",
        "--count", "1",
        "--tag-specifications", tag_specs,
        "--query", "Instances[0].InstanceId",
        "--output", "text",
    ]
    if dry_run:
        print(f"[DRY-RUN] aws ec2 {' '.join(shlex.quote(a) for a in args)}")
        return f"i-DRYRUN-{cfg_basename[:12]}"
    iid = aws(args, region).strip()
    return iid


def wait_for_slot(batch, region, max_concurrent, poll_sec):
    while True:
        n = running_count(batch, region)
        if n < max_concurrent:
            return n
        print(f"  [{dt.datetime.now().isoformat(timespec='seconds')}] {n}/{max_concurrent} in flight, waiting {poll_sec}s")
        time.sleep(poll_sec)


def poll_completions(cfgs, sentinel_dir, poll_sec, timeout_sec):
    pending = {Path(c).stem for c in cfgs}
    start = time.time()
    last_report = 0
    results = {}
    while pending:
        for stem in list(pending):
            ok = sentinel_dir / f"{stem}.ok"
            fail = sentinel_dir / f"{stem}.fail"
            if ok.exists():
                results[stem] = ("ok", ok)
                pending.discard(stem)
            elif fail.exists():
                results[stem] = ("fail", fail)
                pending.discard(stem)
        now = time.time()
        if pending and now - last_report > 30:
            print(f"  [{dt.datetime.now().isoformat(timespec='seconds')}] waiting on {len(pending)} configs: {sorted(pending)[:4]}{'...' if len(pending)>4 else ''}")
            last_report = now
        if not pending:
            break
        if timeout_sec and (now - start) > timeout_sec:
            print(f"  TIMEOUT after {timeout_sec}s; {len(pending)} still pending")
            for stem in pending:
                results[stem] = ("timeout", None)
            break
        time.sleep(poll_sec)
    return results


def cmd_dispatch(args):
    configs_dir = Path(args.configs_dir).resolve()
    sentinel_dir = configs_dir / ".done"
    sentinel_dir.mkdir(parents=True, exist_ok=True)

    lt_id = args.launch_template_id
    if not lt_id:
        if not DEFAULT_LT_FILE.exists():
            sys.exit(f"--launch-template-id not given and {DEFAULT_LT_FILE} does not exist. "
                     f"Run create_obj_gsplat_launch_template.sh first.")
        lt_id = DEFAULT_LT_FILE.read_text().strip()

    cfgs = discover_configs(configs_dir, args.config_glob, sentinel_dir, args.force)
    if not cfgs:
        print(f"No configs match {args.config_glob} in {configs_dir} (or all already .ok). Use --force to re-run.")
        return

    batch = uuid.uuid4().hex[:12]
    print(f"Batch: {batch}")
    print(f"Launch template: {lt_id}")
    print(f"Region: {args.region}")
    print(f"Configs: {len(cfgs)}  Max concurrent: {args.max_concurrent}")
    if args.dry_run:
        print("(DRY-RUN — no instances will be launched)")

    # Manifest of (cfg, instance_id) for this batch.
    manifest = {"batch": batch, "launch_template_id": lt_id, "region": args.region,
                "started_at": dt.datetime.now().isoformat(timespec="seconds"),
                "configs": []}
    manifest_path = sentinel_dir / f".batch_{batch}.json"

    for i, cfg in enumerate(cfgs, 1):
        if not args.dry_run:
            wait_for_slot(batch, args.region, args.max_concurrent, args.poll_sec)
        iid = launch_one(cfg, batch, lt_id, args.region, args.dry_run)
        print(f"[{i}/{len(cfgs)}] launched {iid} for {Path(cfg).name}")
        manifest["configs"].append({"config": cfg, "instance_id": iid})
        manifest_path.write_text(json.dumps(manifest, indent=2))
        time.sleep(args.stagger_sec)

    if args.dry_run:
        print("\nDry-run complete. Manifest at:", manifest_path)
        return

    print(f"\nAll {len(cfgs)} instances launched. Polling for completion...")
    results = poll_completions(cfgs, sentinel_dir, args.poll_sec, args.timeout_sec)

    print("\n=== Final status ===")
    ok = fail = other = 0
    for stem in sorted(Path(c).stem for c in cfgs):
        status, sentinel = results.get(stem, ("unknown", None))
        line = f"  {status:<8} {stem}"
        if status == "fail" and sentinel:
            line += f"   ({sentinel})"
        print(line)
        if status == "ok":
            ok += 1
        elif status == "fail":
            fail += 1
        else:
            other += 1
    print(f"\nOK: {ok}   FAIL: {fail}   OTHER: {other}")
    print(f"Batch manifest: {manifest_path}")


def cmd_abort(args):
    """Terminate still-running instances belonging to a specific batch.

    Strictly scoped: requires both DispatchBatch=<id> AND ManagedBy tag match.
    """
    out = aws([
        "describe-instances",
        "--filters",
        f"Name=tag:DispatchBatch,Values={args.batch}",
        f"Name=tag:ManagedBy,Values={TAG_MANAGED_BY}",
        "Name=instance-state-name,Values=pending,running,stopping",
        "--query", "Reservations[].Instances[].InstanceId",
        "--output", "json",
    ], args.region)
    iids = json.loads(out)
    if not iids:
        print(f"No live instances found for batch {args.batch}.")
        return
    print(f"Will terminate {len(iids)} instance(s) in batch {args.batch}:")
    for i in iids:
        print(f"  {i}")
    if not args.yes:
        ans = input("Proceed? [y/N] ").strip().lower()
        if ans != "y":
            print("Aborted.")
            return
    aws(["terminate-instances", "--instance-ids", *iids,
         "--query", "TerminatingInstances[].InstanceId", "--output", "text"], args.region)
    print("Terminate request sent.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=False)

    # default subcommand: dispatch
    p.add_argument("--configs-dir", help="Absolute path to dir containing obj_config_*.yaml (on EFS).")
    p.add_argument("--config-glob", default="obj_config_*.yaml")
    p.add_argument("--launch-template-id", default=None)
    p.add_argument("--max-concurrent", type=int, default=8)
    p.add_argument("--region", default=os.environ.get("AWS_REGION", "us-east-1"))
    p.add_argument("--poll-sec", type=int, default=30)
    p.add_argument("--stagger-sec", type=int, default=3)
    p.add_argument("--timeout-sec", type=int, default=0,
                   help="Wall-clock timeout for completion polling (0 = no timeout).")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force", action="store_true",
                   help="Re-run configs that already have a .ok sentinel.")

    abort = sub.add_parser("abort-batch", help="Terminate still-running instances for a given batch.")
    abort.add_argument("--batch", required=True)
    abort.add_argument("--region", default=os.environ.get("AWS_REGION", "us-east-1"))
    abort.add_argument("--yes", action="store_true")

    args = p.parse_args()

    if args.cmd == "abort-batch":
        cmd_abort(args)
        return
    if not args.configs_dir:
        p.error("--configs-dir is required (or use `abort-batch` subcommand)")
    cmd_dispatch(args)


if __name__ == "__main__":
    main()
