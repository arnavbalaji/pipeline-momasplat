#!/usr/bin/env python3
"""Aggregate every obj-gsplat run under <root> into one cross-config summary.

For each `<root>/filtered_obj_<idx>_*_all_<iou>/` dir, extracts:
  - filter input frame count (`images/`)
  - registered camera count + mean reprojection error from `sparse_ba/`
  - Sim3 alignment metrics from `pipeline_logs/05_estimate_sim3.log`
    (scale, camera-center error mean/median/max, point error RMS/mean/n_pairs)
  - Final trainer PSNR/SSIM/LPIPS from `pipeline_logs/07_gsplat_trainer.log`
    (last "Eval Stats" line)
  - Final wandb run id from VGGT log (so you can deep-link the row)

Emits to stdout as a markdown table and (optionally) logs a wandb Table to a
summary project so you have a sortable cross-run dashboard.

Usage:
  python utility_scripts/summarize_sweep.py \
      --root-dir /data/sateesh/3D-moma/<dataset>_processed \
      --object-index 0 \
      [--match-glob '*subset*'] \
      [--csv /tmp/summary.csv] \
      [--wandb] [--wandb-project <name>]

Without --wandb the summary is print-only.
"""
import argparse
import csv
import glob
import json
import os
import re
import sys
from datetime import date
from pathlib import Path


REPROJ_RE = re.compile(r"RMS:\s+([\d.eE+-]+)\s+Mean:\s+([\d.eE+-]+)\s+Median:\s+([\d.eE+-]+)")
PCD_HEADER_RE = re.compile(r"Model Fidelity \((\d+) 3D point pairs\)")


def parse_sim3_log(path):
    out = {}
    if not os.path.isfile(path):
        return out
    txt = open(path).read()
    for k, pat in [
        ("scale", r"Scale:\s+([\d.eE+-]+)"),
        ("cam_err_mean", r"Mean Camera Center Error:\s+([\d.eE+-]+)"),
        ("cam_err_median", r"Median Camera Center Error:\s+([\d.eE+-]+)"),
    ]:
        m = re.search(pat, txt)
        if m:
            out[k] = float(m.group(1))
    m = REPROJ_RE.search(txt)
    if m:
        out["pcd_rms"] = float(m.group(1))
        out["pcd_mean"] = float(m.group(2))
        out["pcd_median"] = float(m.group(3))
    m = PCD_HEADER_RE.search(txt)
    if m:
        out["n_point_pairs"] = int(m.group(1))
    return out


def parse_trainer_log(path):
    """Extract final PSNR/SSIM/LPIPS from the last eval line of the trainer log."""
    out = {}
    if not os.path.isfile(path):
        return out
    # "PSNR: 21.930, SSIM: 0.8224, LPIPS: 0.204 Time: 0.002s/image Number of GS: 141445"
    psnr_re = re.compile(r"PSNR:\s+([\d.]+),\s+SSIM:\s+([\d.]+),\s+LPIPS:\s+([\d.]+)[^N]*Number of GS:\s+(\d+)")
    last = None
    for line in open(path, errors="ignore"):
        m = psnr_re.search(line)
        if m:
            last = m
    if last:
        out["psnr"] = float(last.group(1))
        out["ssim"] = float(last.group(2))
        out["lpips"] = float(last.group(3))
        out["n_gs"] = int(last.group(4))
    return out


def parse_wandb_run_id(path):
    if not os.path.isfile(path):
        return None
    for line in open(path, errors="ignore"):
        m = re.search(r"runs/([a-z0-9]+)", line)
        if m:
            return m.group(1)
    return None


def n_align_frames(sim3_dir):
    """Number of camera poses sim3 actually used for alignment (= len of names in
    object_cameras_transformed_sim3_pose_only.npz). Returns None if the npz is
    missing (sim3 stage didn't run or failed)."""
    npz = os.path.join(sim3_dir, "object_cameras_transformed_sim3_pose_only.npz")
    if not os.path.isfile(npz):
        return None
    try:
        import numpy as np
        d = np.load(npz, allow_pickle=False)
        return int(d["centers"].shape[0])
    except Exception:
        return None


def colmap_stats(sparse_ba):
    try:
        import pycolmap
    except ImportError:
        return None, None
    try:
        rec = pycolmap.Reconstruction(str(sparse_ba))
        n = len(rec.images)
        try:
            err = rec.compute_mean_reprojection_error()
        except Exception:
            err = None
        return n, (None if err is None or err != err else float(err))
    except Exception:
        return None, None


def collect_rows(root, object_index, match_glob):
    pattern = f"filtered_obj_{object_index}_*_all_*"
    rows = []
    for d in sorted(glob.glob(str(root / pattern))):
        name = os.path.basename(d)
        m = re.match(rf"filtered_obj_{object_index}_(.+)_all_([\d.]+)$", name)
        if not m:
            continue
        suffix, iou = m.group(1), float(m.group(2))
        if match_glob and not Path(name).match(match_glob):
            continue

        images = os.path.join(d, "images")
        n_in = len(os.listdir(images)) if os.path.isdir(images) else 0
        sparse_ba = os.path.join(d, "sparse_ba")
        n_reg, mean_reproj = (None, None)
        if os.path.isdir(sparse_ba) and os.listdir(sparse_ba):
            n_reg, mean_reproj = colmap_stats(sparse_ba)

        sim3 = parse_sim3_log(os.path.join(d, "pipeline_logs", "05_estimate_sim3.log"))
        n_align = n_align_frames(os.path.join(d, "sim3_results"))
        trainer = parse_trainer_log(os.path.join(d, "pipeline_logs", "07_gsplat_trainer.log"))
        run_id = parse_wandb_run_id(os.path.join(d, "pipeline_logs", "02_vggt_colmap.log"))

        # Status: completed if interpolate output exists
        interp_exists = bool(glob.glob(os.path.join(d, "obj_poses_interpolated*.npz")))
        status = "completed" if interp_exists else (
            "trainer-incomplete" if trainer else
            "sim3-completed" if sim3 else
            "vggt-completed" if n_reg else
            "filter-completed" if n_in else
            "unknown"
        )

        rows.append({
            "config": suffix, "iou": iou,
            "filter_in": n_in, "n_registered": n_reg, "mean_reproj_err": mean_reproj,
            "n_align_frames": n_align,
            "scale": sim3.get("scale"),
            "cam_err_mean": sim3.get("cam_err_mean"), "cam_err_median": sim3.get("cam_err_median"),
            "pcd_rms": sim3.get("pcd_rms"), "pcd_mean": sim3.get("pcd_mean"),
            "n_point_pairs": sim3.get("n_point_pairs"),
            "psnr": trainer.get("psnr"), "ssim": trainer.get("ssim"),
            "lpips": trainer.get("lpips"), "n_gs": trainer.get("n_gs"),
            "wandb_run_id": run_id, "status": status,
            "output_dir": d,
        })
    return rows


def fmt_cell(v, dec=3):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{dec}f}"
    return str(v)


def print_markdown(rows, columns):
    print("| " + " | ".join(columns) + " |")
    print("| " + " | ".join(["---"] * len(columns)) + " |")
    for r in rows:
        print("| " + " | ".join(fmt_cell(r.get(c)) for c in columns) + " |")


def write_csv(rows, columns, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns)
        for r in rows:
            w.writerow([r.get(c) for c in columns])


def log_wandb_table(rows, columns, project, name):
    import wandb
    run = wandb.init(project=project, name=name,
                     config={"n_runs": len(rows)})
    table = wandb.Table(columns=columns,
                        data=[[r.get(c) for c in columns] for r in rows])
    wandb.log({"sweep_summary": table})
    # Scalar bests for at-a-glance
    valid = [r for r in rows if r.get("n_registered") and r.get("status") == "completed"]
    if valid:
        for metric, picker in [
            ("max_registered", lambda rs: max(rs, key=lambda r: r["n_registered"])),
            ("min_cam_err_mean", lambda rs: min((r for r in rs if r.get("cam_err_mean") is not None),
                                                key=lambda r: r["cam_err_mean"], default=None)),
            ("min_pcd_rms", lambda rs: min((r for r in rs if r.get("pcd_rms") is not None),
                                            key=lambda r: r["pcd_rms"], default=None)),
            ("max_psnr", lambda rs: max((r for r in rs if r.get("psnr") is not None),
                                         key=lambda r: r["psnr"], default=None)),
        ]:
            best = picker(valid)
            if best:
                wandb.summary[f"best_{metric}_config"] = f"{best['config']}_iou{best['iou']}"
                wandb.summary[f"best_{metric}_value"] = best.get(metric.split("_", 1)[1].rsplit("_", 1)[0]) or \
                                                          best.get(metric.replace("max_", "").replace("min_", ""))
    print(f"[summary] wandb run: {run.get_url() if hasattr(run, 'get_url') else 'check dashboard'}")
    run.finish()


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root-dir", required=True)
    p.add_argument("--object-index", required=True, type=int)
    p.add_argument("--match-glob", default=None,
                   help="Optional fnmatch-style filter on output dir names "
                        "(e.g. '*with_reference_frame_v2*' to limit to one sweep).")
    p.add_argument("--csv", default=None, help="Write a CSV to this path.")
    p.add_argument("--wandb", action="store_true",
                   help="Also log a wandb summary run with a sortable Table.")
    p.add_argument("--wandb-project", default=None,
                   help="Project for the summary run (default: <root_basename>_obj_gsplat_summaries).")
    p.add_argument("--columns", nargs="+", default=None,
                   help="Override columns to display. Default = all available.")
    args = p.parse_args()

    root = Path(args.root_dir).resolve()
    if not root.exists():
        sys.exit(f"root_dir does not exist: {root}")

    rows = collect_rows(root, args.object_index, args.match_glob)
    if not rows:
        sys.exit(f"No filtered_obj_{args.object_index}_*_all_* dirs matched under {root}.")

    rows.sort(key=lambda r: (r["config"], r["iou"]))

    default_cols = [
        "config", "iou", "status", "filter_in", "n_registered", "n_align_frames",
        "cam_err_mean", "pcd_rms", "n_point_pairs",
        "psnr", "ssim", "lpips", "n_gs", "wandb_run_id",
    ]
    columns = args.columns or default_cols

    print(f"[summary] {len(rows)} run dir(s) under {root}")
    print()
    print_markdown(rows, columns)

    if args.csv:
        write_csv(rows, default_cols + ["mean_reproj_err", "scale", "cam_err_median", "pcd_mean", "output_dir"], args.csv)
        print(f"\n[summary] wrote {args.csv}")

    if args.wandb:
        project = args.wandb_project or f"{root.name.replace('_processed', '')}_obj_gsplat_summaries"
        run_name = f"{root.name}_obj{args.object_index}_{date.today().isoformat()}_summary"
        log_wandb_table(rows, columns, project, run_name)


if __name__ == "__main__":
    main()
