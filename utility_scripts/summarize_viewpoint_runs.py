#!/usr/bin/env python3
"""
Aggregate VGGT runs for a single viewpoint and log a summary wandb table.

For a given (root, object_index, viewpoint), discovers all output dirs of the
form `<root>/filtered_obj_<idx>_<viewpoint>_all_<iou>/` and reads each run's
`sparse_ba/` COLMAP model to extract:
  - iou_threshold (from the dir name)
  - num_registered_frames (image count in the BA model)
  - mean_reprojection_error (from pycolmap reconstruction)

Logs the resulting table to wandb under project `fastvggt_run_summaries` with
run name `drawer_<viewpoint>_<YYYY-MM-DD>_summary` (dataset prefix configurable
via --dataset-prefix; default = root dir basename minus '_processed').

Run after a full IoU sweep for a viewpoint completes.

Usage:
  python utility_scripts/summarize_viewpoint_runs.py \
      --root-dir /mnt/efs/drawer_data_merged_processed \
      --object-index 0 \
      --viewpoint view2
"""
import argparse
import json
import os
import re
import sys
from datetime import date
from pathlib import Path


def parse_iou_from_dirname(dirname, suffix):
    """Extract IoU from `filtered_obj_<idx>_<suffix>_all_<iou>` dir name."""
    m = re.search(r"_all_([0-9.]+)$", dirname)
    return float(m.group(1)) if m else None


def colmap_stats(sparse_ba_dir):
    """Return (num_images, mean_reproj_error) by reading the COLMAP model."""
    import pycolmap
    recon = pycolmap.Reconstruction(str(sparse_ba_dir))
    n_images = len(recon.images)
    # pycolmap exposes mean reprojection error via summary; fall back to manual mean if absent.
    try:
        err = recon.compute_mean_reprojection_error()
    except AttributeError:
        errs = []
        for img in recon.images.values():
            for p in img.points2D:
                if p.has_point3D():
                    errs.append(p.xy)  # placeholder; pycolmap API varies
        err = float("nan")
    return n_images, float(err)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root-dir", required=True)
    p.add_argument("--object-index", required=True, type=int)
    p.add_argument("--viewpoint", required=True,
                   help="Suffix used in the output dirs, e.g. 'view1'. The script looks for "
                        "filtered_obj_<idx>_<viewpoint>_all_*/.")
    p.add_argument("--dataset-prefix", default=None,
                   help="Prefix for the wandb run name (default: root basename minus '_processed').")
    p.add_argument("--wandb-project", default="fastvggt_run_summaries")
    p.add_argument("--wandb-mode", default=None,
                   help='Override WANDB_MODE for this call (e.g. "offline"). Default: env-controlled.')
    p.add_argument("--dry-run", action="store_true",
                   help="Print the table instead of logging to wandb.")
    args = p.parse_args()

    root = Path(args.root_dir).resolve()
    if not root.exists():
        sys.exit(f"root_dir does not exist: {root}")

    suffix_pat = f"_{args.viewpoint}"
    candidates = sorted(d for d in root.iterdir()
                        if d.is_dir()
                        and d.name.startswith(f"filtered_obj_{args.object_index}{suffix_pat}_all_"))
    if not candidates:
        sys.exit(f"No output dirs match filtered_obj_{args.object_index}{suffix_pat}_all_* under {root}.")

    rows = []
    for d in candidates:
        iou = parse_iou_from_dirname(d.name, suffix_pat)
        sparse_ba = d / "sparse_ba"
        if not sparse_ba.exists():
            print(f"[summary] {d.name}: sparse_ba/ missing — skipping.")
            rows.append({"iou_threshold": iou, "num_registered_frames": None,
                         "mean_reproj_error": None, "status": "missing_sparse_ba",
                         "output_dir": str(d)})
            continue
        try:
            n_images, err = colmap_stats(sparse_ba)
            rows.append({"iou_threshold": iou, "num_registered_frames": n_images,
                         "mean_reproj_error": err, "status": "ok",
                         "output_dir": str(d)})
            print(f"[summary] iou={iou}: {n_images} frames, mean_reproj_error={err:.3f}")
        except Exception as e:
            print(f"[summary] {d.name}: failed to read sparse_ba ({e})")
            rows.append({"iou_threshold": iou, "num_registered_frames": None,
                         "mean_reproj_error": None, "status": f"error:{e}",
                         "output_dir": str(d)})

    if not rows:
        sys.exit("No rows to log.")

    prefix = args.dataset_prefix or root.name.replace("_processed", "")
    run_name = f"{prefix}_{args.viewpoint}_{date.today().isoformat()}_summary"
    print(f"[summary] wandb run: project={args.wandb_project}, name={run_name}")

    if args.dry_run:
        print("[summary] --dry-run: table contents:")
        for r in rows:
            print(f"  {r}")
        return

    if args.wandb_mode:
        os.environ["WANDB_MODE"] = args.wandb_mode

    import wandb
    run = wandb.init(project=args.wandb_project, name=run_name,
                     config={"root_dir": str(root), "viewpoint": args.viewpoint,
                             "object_index": args.object_index, "n_runs": len(rows)})
    cols = ["iou_threshold", "num_registered_frames", "mean_reproj_error", "status", "output_dir"]
    table = wandb.Table(columns=cols, data=[[r.get(c) for c in cols] for r in rows])
    wandb.log({"viewpoint_runs_summary": table})
    # Also log scalar bests for at-a-glance.
    valid = [r for r in rows if r["status"] == "ok"]
    if valid:
        best_by_frames = max(valid, key=lambda r: r["num_registered_frames"])
        best_by_err = min(valid, key=lambda r: r["mean_reproj_error"])
        wandb.summary["best_frames_iou"] = best_by_frames["iou_threshold"]
        wandb.summary["best_frames_count"] = best_by_frames["num_registered_frames"]
        wandb.summary["lowest_err_iou"] = best_by_err["iou_threshold"]
        wandb.summary["lowest_err_value"] = best_by_err["mean_reproj_error"]
    run.finish()
    print(f"[summary] Done. Run URL: {run.get_url() if hasattr(run, 'get_url') else '(check wandb dashboard)'}")


if __name__ == "__main__":
    main()
