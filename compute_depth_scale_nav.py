"""
Compute gsplat-render-depth -> metric depth_scale using nav demos that have
tiago_head_depth in their source h5. Generalizes compute_depth_scale.py — no
hardcoded DEPTH_DEMOS list; nav demos auto-discovered from metadata.json.

Conventions:
  - h5 stores tiago_head_depth as int16 millimetres; this script converts to
    METRES before computing the ratio so the resulting depth_scale matches
    reconstruct_scene_object_robot.py / render_cam_delta_nvs.py's
    "metric_depth_m = rendered_depth / depth_scale" convention (default 14).
  - mapping: global_merged_idx = true_start[demo] + local_h5_idx,
    where true_start[demo] = prev_demo.span_hi + 1 (or 0 for the first demo).
  - source h5 files resolved via metadata.json -> demos[demo].source/source_demo.

Usage:
    conda run -n gsplat_wg python compute_depth_scale_nav.py \\
        --root <preprocessed_dataset_dir> \\
        --checkpoint <root>/gsplat_scene/checkpoint-<N> \\
        --output_json <root>/depth_scale.json
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # repo root
from pathlib import Path

import cv2, h5py, numpy as np
from tqdm import tqdm
from nerfbaselines import load_checkpoint
from wildgaussians.datasets.colmap import load_colmap_dataset
from processing_utils.scene_render_utils import _find_sparse_path, make_camera, render_frame


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--depth_key", default="obs/tiago_head_depth")
    p.add_argument("--max_frames", type=int, default=0)
    p.add_argument("--output_json", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    root = args.root

    md = json.load(open(f"{root}/metadata.json"))["demos"]
    gse = json.load(open(f"{root}/global_start_end_frames.json"))

    ordered = sorted(gse.items(), key=lambda kv: kv[1][3])
    true_start, prev_hi = {}, -1
    for d, e in ordered:
        true_start[d] = prev_hi + 1
        prev_hi = e[3]

    nav_demos = [d for d, info in md.items() if info["task_type"] == "nav"]
    print(f"nav demos: {nav_demos}")

    print("loading colmap dataset...", flush=True)
    colmap_dir = f"{root}/scene_colmap/colmap"
    images_dir = f"{root}/shared_frames_merged"
    dataset = load_colmap_dataset(
        Path(colmap_dir),
        colmap_path=_find_sparse_path(colmap_dir),
        images_path=Path(images_dir),
    )
    frame_to_cam = {int(os.path.splitext(os.path.basename(p))[0]): i
                    for i, p in enumerate(dataset["image_paths"])}
    print(f"  {len(frame_to_cam)} registered images")

    common = {}
    for d in nav_demos:
        info = md[d]
        h5_path = os.path.join(info["source"], f"{info['source_demo']}.h5")
        if not os.path.isfile(h5_path):
            print(f"  [SKIP] {d}: missing {h5_path}"); continue
        with h5py.File(h5_path, "r") as f:
            if args.depth_key not in f:
                print(f"  [SKIP] {d}: no {args.depth_key}"); continue
            n = f[args.depth_key].shape[0]
        ts = true_start[d]
        frames = [(li, ts + li, frame_to_cam[ts + li])
                  for li in range(n) if (ts + li) in frame_to_cam]
        if frames:
            common[d] = (h5_path, frames)
            print(f"  {d} -> {h5_path}: {len(frames)}/{n} registered")
        else:
            print(f"  {d}: 0 registered overlap")

    total = sum(len(v[1]) for v in common.values())
    if total == 0:
        print("ERROR: no overlap"); sys.exit(1)
    print(f"\ntotal common frames: {total}")
    if args.max_frames > 0:
        print(f"capping at {args.max_frames}")

    cameras = dataset["cameras"]
    all_ratios, per_demo = [], {}
    used = 0

    print("\nloading gsplat checkpoint + rendering...", flush=True)
    with load_checkpoint(args.checkpoint, backend="python") as (method, _):
        for d, (h5_path, frames) in common.items():
            ratios = []
            with h5py.File(h5_path, "r") as f:
                ds = f[args.depth_key]
                dh, dw = ds.shape[1], ds.shape[2]
                upsample = (dh != 1080 or dw != 1920)
                for li, gi, ci in tqdm(frames, desc=d, leave=False):
                    if args.max_frames > 0 and used >= args.max_frames: break
                    metric_mm = ds[li, :, :, 0].astype(np.float32)
                    if upsample:
                        metric_mm = cv2.resize(metric_mm, (1920, 1080), interpolation=cv2.INTER_NEAREST)
                    metric = metric_mm / 1000.0  # mm -> m so depth_scale matches the meters convention
                    cam = cameras[ci]
                    camera = make_camera(cam.poses, cam.intrinsics, cam.image_sizes, cam.camera_models)
                    rendered = render_frame(method, camera, outputs=("depth",))["depth"]
                    mask = (metric > 0) & (metric < 9.0) & (rendered > 0)
                    if mask.sum() < 1000: continue
                    r = rendered[mask] / metric[mask]
                    ratios.append(float(np.median(r)))
                    used += 1
            if ratios:
                med, std = float(np.median(ratios)), float(np.std(ratios))
                per_demo[d] = {"n_frames": len(ratios), "median_ratio": round(med, 6), "std": round(std, 6)}
                all_ratios.extend(ratios)
                print(f"  {d}: n={len(ratios)} median={med:.6f} std={std:.6f}")
            if args.max_frames > 0 and used >= args.max_frames: break

    if not all_ratios:
        print("ERROR: no valid frames after filtering"); sys.exit(1)

    ds_med = float(np.median(all_ratios))
    ds_mean = float(np.mean(all_ratios))
    ds_std = float(np.std(all_ratios))
    print("\n" + "=" * 50)
    print(f"depth_scale (median) = {ds_med:.6f}")
    print(f"depth_scale (mean)   = {ds_mean:.6f}")
    print(f"depth_scale (std)    = {ds_std:.6f}")
    print(f"frames used          = {len(all_ratios)}")
    print("=" * 50)
    print(f"\nConvention: metric_depth_mm = rendered_depth / {ds_med:.6f}")

    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump({
                "depth_scale": round(ds_med, 6),
                "depth_scale_mean": round(ds_mean, 6),
                "depth_scale_std": round(ds_std, 6),
                "total_frames": len(all_ratios),
                "checkpoint": args.checkpoint,
                "per_demo": per_demo,
            }, f, indent=2)
        print(f"\nresults -> {args.output_json}")


if __name__ == "__main__":
    main()
