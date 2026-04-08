"""
Compute the depth_scale that converts gsplat-rendered depths to metric (mm).

Convention: metric_depth_mm = rendered_depth / depth_scale
(matches render_cam_delta_nvs.py and reconstruct_scene_object_robot.py)

Usage:
    conda run -n gsplat_wg_og python compute_depth_scale.py
"""

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np
from tqdm import tqdm
from nerfbaselines import load_checkpoint
from wildgaussians.datasets.colmap import load_colmap_dataset

from processing_utils.scene_render_utils import _find_sparse_path, make_camera, render_frame


DEPTH_DEMOS = [
    "demo_4", "demo_5",
    "demo_11", "demo_12", "demo_13", "demo_14", "demo_15",
    "demo_16", "demo_17", "demo_18", "demo_19", "demo_20",
]


def parse_args():
    p = argparse.ArgumentParser(description="Compute colmap-to-metric depth scale")
    p.add_argument("--colmap_dir", default="/mnt/efs/27th_feb_exp3_processed/scene_colmap/colmap")
    p.add_argument("--images_dir", default="/mnt/efs/27th_feb_exp3_processed/scene_colmap/frames")
    p.add_argument("--checkpoint", default="/mnt/efs/27th_feb_exp3_processed/gsplat_scene/checkpoint-50000")
    p.add_argument("--h5_dir", default="/mnt/efs/27th_feb_exp3/")
    p.add_argument("--start_end_json", default="/mnt/efs/27th_feb_exp3_processed/global_start_end_frames.json")
    p.add_argument("--depth_key", default="obs/tiago_head_depth")
    p.add_argument("--max_frames", type=int, default=0, help="Cap total frames (0=all)")
    p.add_argument("--output_json", default=None, help="Optional path to save results JSON")
    return p.parse_args()


def build_colmap_frame_index(dataset):
    """Map global frame index -> camera index in the dataset."""
    frame_to_cam = {}
    for i, path in enumerate(dataset["image_paths"]):
        stem = os.path.splitext(os.path.basename(path))[0]
        global_idx = int(stem)
        frame_to_cam[global_idx] = i
    return frame_to_cam


def find_common_frames(start_end, h5_dir, depth_key, colmap_frames):
    """Find frames that have both metric depth and COLMAP registration.

    Returns: dict {demo_name: [(local_idx, global_idx, cam_idx), ...]}
    """
    common = {}
    for demo in DEPTH_DEMOS:
        if demo not in start_end:
            print(f"  [SKIP] {demo}: not in start_end_json")
            continue

        h5_path = os.path.join(h5_dir, f"{demo}.h5")
        if not os.path.isfile(h5_path):
            print(f"  [SKIP] {demo}: h5 file not found")
            continue

        man_start = start_end[demo][0]
        with h5py.File(h5_path, "r") as f:
            if depth_key not in f:
                print(f"  [SKIP] {demo}: no {depth_key} in h5")
                continue
            n_frames = f[depth_key].shape[0]

        frames = []
        for local_i in range(n_frames):
            global_i = man_start + local_i
            if global_i in colmap_frames:
                frames.append((local_i, global_i, colmap_frames[global_i]))

        if frames:
            common[demo] = frames
            print(f"  {demo}: {len(frames)} common frames (of {n_frames} total)")
        else:
            print(f"  {demo}: 0 common frames")

    return common


def main():
    args = parse_args()

    # Step 1: Load COLMAP dataset
    print("Loading COLMAP dataset...", flush=True)
    dataset = load_colmap_dataset(
        Path(args.colmap_dir),
        colmap_path=_find_sparse_path(args.colmap_dir),
        images_path=Path(args.images_dir) if args.images_dir else None,
    )
    colmap_frames = build_colmap_frame_index(dataset)
    print(f"  {len(colmap_frames)} registered images in COLMAP")

    # Step 2: Find common frames
    print("\nFinding common frames...", flush=True)
    with open(args.start_end_json) as f:
        start_end = json.load(f)
    common = find_common_frames(start_end, args.h5_dir, args.depth_key, colmap_frames)

    total_frames = sum(len(v) for v in common.values())
    if total_frames == 0:
        print("ERROR: No common frames found. Cannot compute scale.")
        sys.exit(1)
    print(f"\nTotal common frames: {total_frames}")

    if args.max_frames > 0 and total_frames > args.max_frames:
        print(f"Capping to {args.max_frames} frames")

    # Step 3 & 4: Render depth and compute ratios
    cameras = dataset["cameras"]
    all_ratios = []
    per_demo_stats = {}
    frames_used = 0

    print("\nLoading gsplat checkpoint and computing depth ratios...", flush=True)
    with load_checkpoint(args.checkpoint, backend="python") as (method, _):
        for demo, frame_list in common.items():
            h5_path = os.path.join(args.h5_dir, f"{demo}.h5")
            demo_ratios = []

            with h5py.File(h5_path, "r") as f:
                depth_dset = f[args.depth_key]
                depth_h, depth_w = depth_dset.shape[1], depth_dset.shape[2]
                needs_upsample = (depth_h != 1080 or depth_w != 1920)

                for local_i, global_i, cam_i in tqdm(
                    frame_list, desc=f"{demo}", leave=False
                ):
                    if args.max_frames > 0 and frames_used >= args.max_frames:
                        break

                    # Load metric depth
                    metric_raw = depth_dset[local_i, :, :, 0].astype(np.float32)
                    if needs_upsample:
                        metric_raw = cv2.resize(
                            metric_raw, (1920, 1080),
                            interpolation=cv2.INTER_NEAREST
                        )

                    # Render gsplat depth
                    cam = cameras[cam_i]
                    camera = make_camera(
                        cam.poses, cam.intrinsics,
                        cam.image_sizes, cam.camera_models
                    )
                    rendered_depth = render_frame(
                        method, camera, outputs=("depth",)
                    )["depth"]  # [H, W] float32

                    # Valid mask
                    mask = (metric_raw > 0) & (metric_raw < 9000) & (rendered_depth > 0)
                    n_valid = mask.sum()
                    if n_valid < 1000:
                        continue

                    ratios = rendered_depth[mask] / metric_raw[mask]
                    frame_median = float(np.median(ratios))
                    demo_ratios.append(frame_median)
                    frames_used += 1

            if demo_ratios:
                med = float(np.median(demo_ratios))
                std = float(np.std(demo_ratios))
                per_demo_stats[demo] = {
                    "n_frames": len(demo_ratios),
                    "median_ratio": round(med, 6),
                    "std": round(std, 6),
                }
                all_ratios.extend(demo_ratios)
                print(f"  {demo}: n={len(demo_ratios)}, median={med:.6f}, std={std:.6f}")

            if args.max_frames > 0 and frames_used >= args.max_frames:
                break

    if not all_ratios:
        print("ERROR: No valid frames after filtering. Cannot compute scale.")
        sys.exit(1)

    # Step 5: Final result
    depth_scale = float(np.median(all_ratios))
    mean_scale = float(np.mean(all_ratios))
    std_scale = float(np.std(all_ratios))

    print(f"\n{'='*50}")
    print(f"depth_scale (median) = {depth_scale:.6f}")
    print(f"depth_scale (mean)   = {mean_scale:.6f}")
    print(f"depth_scale (std)    = {std_scale:.6f}")
    print(f"Total frames used    = {len(all_ratios)}")
    print(f"{'='*50}")
    print(f"\nConvention: metric_depth_mm = rendered_depth / {depth_scale:.6f}")

    if args.output_json:
        result = {
            "depth_scale": round(depth_scale, 6),
            "depth_scale_mean": round(mean_scale, 6),
            "depth_scale_std": round(std_scale, 6),
            "total_frames": len(all_ratios),
            "per_demo": per_demo_stats,
        }
        with open(args.output_json, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\nResults saved to {args.output_json}")


if __name__ == "__main__":
    main()
