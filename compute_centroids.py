"""
compute_centroids.py — Object centroid computation via gsplat depth + segmentation masks.

For each demo, renders object depth via the object gsplat model, loads the
segmentation mask, back-projects masked pixels to 3D, and outputs the centroid
in both COLMAP-world and sim-world coordinates.

Runs in gsplat_wg env (requires CUDA).  Called as a subprocess by
circular_trajectory_sampler.py (behavior env).

Output:
  {out_dir}/centroids.json
  {out_dir}/visualizations/{demo}_centroid_vis.png

Usage:
    CUDA_HOME=/lusr/cuda-12.1.1 PATH=/lusr/cuda-12.1.1/bin:$PATH \\
      /data/sateesh/miniconda3/bin/conda run -n gsplat_wg \\
      python compute_centroids.py --config configs/circular_traj_config.yaml \\
        [--demo_names demo_21] [--out_dir ...]
"""

import argparse
import json
import os

import cv2
import numpy as np
import yaml

from processing_utils.gsplat_path_utils import configure_vendored_gsplat_paths

configure_vendored_gsplat_paths()

import sim3_io

from processing_utils.object_render_utils import (
    load_runner,
    get_intrinsics,
    render_single_pose_raw,
)


# Inlined from compose_utils to avoid transitive nerfbaselines import
def compute_T_WO(T_WC, T_OC):
    """T_WC @ inv(T_OC) — object-to-scene-world transform."""
    return T_WC @ np.linalg.inv(T_OC)

def derive_object_pose(T_WO, T_WC_new):
    """inv(T_WO) @ T_WC_new — object cam-to-world for perturbed scene camera."""
    return np.linalg.inv(T_WO) @ T_WC_new

def build_pose_dict(npz_path):
    """Load interpolated poses NPZ → {frame_idx(int): c2w(4,4)}."""
    data = np.load(npz_path, allow_pickle=True)
    return {int(fi): c2w for fi, c2w in zip(data["frame_indices"], data["camtoworld"])}

def _render_object_depth(runner, cfg_gsplat, K, obj_h, obj_w, scene_c2w_44, obj_c2w_44):
    """Render object rgb, depth, and alpha at the scene camera pose."""
    T_WO = compute_T_WO(scene_c2w_44, obj_c2w_44)
    T_OC = derive_object_pose(T_WO, scene_c2w_44)
    obj_rgb, obj_alpha, obj_depth = render_single_pose_raw(
        runner, cfg_gsplat, K, obj_h, obj_w, T_OC,
    )
    return obj_depth, obj_alpha, obj_rgb


def _load_mask(il_frames_dir, demo_name, local_frame=0):
    """Load segmentation mask from il_frames_padded/{demo}/masks_0/{local_frame:06d}.png.

    Returns (mask_array, mask_available). If the file is missing, returns (None, False)
    and the caller should fall back to using gsplat alpha only.
    """
    mask_path = os.path.join(il_frames_dir, demo_name, "masks_0", f"{local_frame:06d}.png")
    mask_img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask_img is None:
        return None, False
    return mask_img > 127, True


def _backproject_centroid(mask, depth, alpha, c2w_44, fx, fy, cx, cy, obj_h, obj_w):
    """Back-project masked object pixels to 3D and return the mean world point.

    If mask is None, uses gsplat alpha > 0.5 alone to identify object pixels.
    """
    alpha_2d = alpha[:, :, 0]
    if mask is None:
        valid = (alpha_2d > 0.5) & (depth > 0)
    else:
        if mask.shape[:2] != (obj_h, obj_w):
            mask_resized = cv2.resize(
                mask.astype(np.uint8), (obj_w, obj_h),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
        else:
            mask_resized = mask
        valid = mask_resized & (alpha_2d > 0.5) & (depth > 0)
    ys, xs = np.where(valid)
    if len(xs) == 0:
        raise ValueError("No valid pixels — mask and gsplat alpha have no overlap")

    z = depth[ys, xs].astype(np.float64)
    x_cam = (xs.astype(np.float64) - cx) / fx * z
    y_cam = (ys.astype(np.float64) - cy) / fy * z
    z_cam = z

    p_cam_mean = np.array([x_cam.mean(), y_cam.mean(), z_cam.mean()])
    R_wc = c2w_44[:3, :3].astype(np.float64)
    t_wc = c2w_44[:3, 3].astype(np.float64)
    centroid_world = t_wc + R_wc @ p_cam_mean

    print(f"    Centroid: {centroid_world.tolist()}, "
          f"valid pixels: {len(xs)}, mean depth: {z.mean():.3f}", flush=True)
    return centroid_world


def _project_centroid_to_2d(centroid_world, c2w_44, fx, fy, cx, cy):
    """Project 3D centroid to 2D pixel coords (gsplat render resolution)."""
    w2c = np.linalg.inv(c2w_44.astype(np.float64))
    p_cam = w2c[:3, :3] @ centroid_world + w2c[:3, 3]
    u = fx * p_cam[0] / p_cam[2] + cx
    v = fy * p_cam[1] / p_cam[2] + cy
    return float(u), float(v)


def _save_visualization(mask, centroid_world, c2w_44, demo_name, out_dir,
                        il_frames_dir, fx, fy, cx, cy, obj_h, obj_w, local_frame=0,
                        obj_rgb=None, obj_alpha=None):
    """Save centroid dot overlaid on original RGB (or mask, or object gsplat render)."""
    u_obj, v_obj = _project_centroid_to_2d(centroid_world, c2w_44, fx, fy, cx, cy)

    # Scale from render resolution to image resolution
    ref_h = mask.shape[0] if mask is not None else obj_h
    ref_w = mask.shape[1] if mask is not None else obj_w
    u_vis = u_obj * (ref_w / obj_w)
    v_vis = v_obj * (ref_h / obj_h)
    center = (int(round(u_vis)), int(round(v_vis)))

    vis_dir = os.path.join(out_dir, "visualizations")
    os.makedirs(vis_dir, exist_ok=True)
    vis_path = os.path.join(vis_dir, f"{demo_name}_centroid_vis.png")

    # Priority: il_frames RGB > segmentation mask > object gsplat render.
    rgb_path = os.path.join(il_frames_dir, demo_name, "rgb", f"{local_frame:06d}.png")
    if os.path.exists(rgb_path):
        base_bgr = cv2.imread(rgb_path)
        source = "RGB"
    elif mask is not None:
        base_bgr = cv2.cvtColor(mask.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)
        source = "mask"
    elif obj_rgb is not None:
        # obj_rgb is already uint8 RGB [H, W, 3]; composite over a gray bg so
        # the transparent region isn't just black.
        base_bgr = cv2.cvtColor(obj_rgb, cv2.COLOR_RGB2BGR)
        if obj_alpha is not None:
            bg = np.full_like(base_bgr, 128)
            a = obj_alpha[..., :1]  # [H, W, 1]
            base_bgr = (a * base_bgr + (1.0 - a) * bg).astype(np.uint8)
        source = "obj gsplat"
    else:
        print(f"  [WARN] {demo_name}: no RGB/mask/obj render available — skipping viz",
              flush=True)
        return

    cv2.circle(base_bgr, center, 10, (0, 0, 255), -1)
    cv2.circle(base_bgr, center, 12, (0, 255, 255), 2)
    cv2.imwrite(vis_path, base_bgr)
    print(f"    Saved centroid on {source}: {vis_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Compute object centroids via gsplat")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--demo_names", nargs="+", default=None)
    parser.add_argument("--all_demos", action="store_true",
                        help="Process every demo in start_stop_json, ignoring config demo_names")
    cli = parser.parse_args()

    with open(cli.config) as f:
        config = yaml.safe_load(f)

    if cli.out_dir is not None:
        config["out_dir"] = cli.out_dir
    if cli.demo_names is not None:
        config["demo_names"] = cli.demo_names
    if cli.all_demos:
        config["demo_names"] = []

    config.setdefault("demo_names", [])

    if "sim3_json" not in config:
        raise SystemExit(
            "config is missing `sim3_json`. Add the path to the dataset's "
            "fitted Sim3 JSON (e.g. `sim3_json: <processed_root>/sim3.json`)."
        )
    sim3_io.set_active(config["sim3_json"])
    print(f"[INFO] Sim3 loaded from {config['sim3_json']}", flush=True)

    # Normalize object sources: prefer `object_sources: [...]`, fall back to the
    # flat `object_ckpt` / `object_data_dir` / `object_poses` scalars. Each demo
    # will be routed to the first source whose pose npz covers its ref frame.
    if config.get("object_sources"):
        object_sources = list(config["object_sources"])
    else:
        object_sources = [{
            "object_ckpt":     config["object_ckpt"],
            "object_data_dir": config["object_data_dir"],
            "object_poses":    config["object_poses"],
        }]
    print(f"[INFO] {len(object_sources)} object source(s) configured", flush=True)

    # Load ALL object pose dicts up front (needed for per-demo source routing).
    obj_pose_dicts = [build_pose_dict(s["object_poses"]) for s in object_sources]
    for i, pd in enumerate(obj_pose_dicts):
        print(f"[INFO]   obj[{i}] {len(pd)} frames ({object_sources[i]['object_poses']})",
              flush=True)

    # Lazy-load runners + intrinsics per source (same caching pattern as
    # render_cam_delta_nvs.py / render_sample_viz.py).
    runner_cache = {}

    def _get_runner(idx):
        if idx not in runner_cache:
            s = object_sources[idx]
            print(f"[INFO] Loading object runner[{idx}] ckpt={s['object_ckpt']}",
                  flush=True)
            r, cg = load_runner(s["object_ckpt"], s["object_data_dir"],
                                config["out_dir"])
            K_i, h_i, w_i = get_intrinsics(r)
            K_np_i = K_i.squeeze(0).cpu().numpy()
            fx_i = float(K_np_i[0, 0])
            fy_i = float(K_np_i[1, 1])
            cx_i = float(config.get("calib_cx", K_np_i[0, 2]))
            cy_i = float(config.get("calib_cy", K_np_i[1, 2]))
            runner_cache[idx] = (r, cg, K_i, h_i, w_i, fx_i, fy_i, cx_i, cy_i)
            print(f"[INFO] Object[{idx}] render size: {w_i}x{h_i} "
                  f"intr fx={fx_i:.2f} fy={fy_i:.2f} cx={cx_i:.2f} cy={cy_i:.2f}",
                  flush=True)
        return runner_cache[idx]

    # Load scene poses
    print("[INFO] Loading scene poses...", flush=True)
    scene_pose_dict = build_pose_dict(config["scene_poses"])
    print(f"[INFO] Scene poses: {len(scene_pose_dict)} frames", flush=True)

    with open(config["start_stop_json"]) as f:
        start_stop = json.load(f)

    # Local start_end_frames for correct mask frame indexing
    local_start_end_path = os.path.join(os.path.dirname(config["il_frames_dir"]), "start_end_frames.json")
    local_start_end = {}
    if os.path.exists(local_start_end_path):
        with open(local_start_end_path) as f:
            local_start_end = json.load(f)
        print(f"[INFO] Loaded local start_end_frames: {local_start_end_path}", flush=True)
    else:
        print(f"[WARN] No start_end_frames.json found at {local_start_end_path}, "
              "mask will use frame 0", flush=True)

    delta_scale = float(config.get("delta_scale", 1.0))

    demo_names = config["demo_names"]
    if not demo_names:
        demo_names = sorted(start_stop.keys(), key=lambda k: start_stop[k][0])

    results = {}
    for demo_name in demo_names:
        if demo_name not in start_stop:
            print(f"[WARN] {demo_name} not in start_stop_json, skipping", flush=True)
            continue

        man_start = int(start_stop[demo_name][0])
        demo_start = int(start_stop[demo_name][2])
        demo_end = int(start_stop[demo_name][3])
        print(f"[INFO] Processing {demo_name} (man_start={man_start})...", flush=True)

        # Pick the first source whose pose npz has man_start; prefer man_start
        # itself but fall back to any frame in [demo_start, man_start) so demos
        # that start in the pre-manipulation window can still be centroided.
        src_idx = None
        first_frame = None
        for idx, opd in enumerate(obj_pose_dicts):
            if man_start in opd and man_start in scene_pose_dict:
                src_idx, first_frame = idx, man_start
                break
        if src_idx is None:
            for f in range(man_start - 1, demo_start - 1, -1):
                if f not in scene_pose_dict:
                    continue
                for idx, opd in enumerate(obj_pose_dicts):
                    if f in opd:
                        src_idx, first_frame = idx, f
                        break
                if src_idx is not None:
                    break
        if src_idx is None:
            forward_end = min(man_start + 100, demo_end)
            for f in range(man_start + 1, forward_end + 1):
                if f not in scene_pose_dict:
                    continue
                for idx, opd in enumerate(obj_pose_dicts):
                    if f in opd:
                        src_idx, first_frame = idx, f
                        break
                if src_idx is not None:
                    break
        if src_idx is None:
            print(f"  [SKIP] {demo_name}: no source covers a frame in "
                  f"[{demo_start}, {min(man_start + 100, demo_end)}] with scene+obj poses", flush=True)
            continue
        if first_frame != man_start:
            print(f"  [INFO] {demo_name}: man_start={man_start} uncovered; "
                  f"fallback ref_frame={first_frame}", flush=True)
        print(f"  [INFO] {demo_name}: using object_sources[{src_idx}] at "
              f"frame {first_frame}", flush=True)

        obj_pose_dict = obj_pose_dicts[src_idx]
        runner, cfg_gsplat, K, obj_h, obj_w, fx, fy, cx, cy = _get_runner(src_idx)

        scene_c2w = scene_pose_dict[first_frame]
        obj_c2w = obj_pose_dict[first_frame]

        # 1. Render object depth
        obj_depth, obj_alpha, obj_rgb = _render_object_depth(
            runner, cfg_gsplat, K, obj_h, obj_w, scene_c2w, obj_c2w
        )

        # 2. Load segmentation mask (optional — falls back to gsplat alpha if missing)
        local_man_start = int(local_start_end[demo_name][0]) if demo_name in local_start_end else 0
        mask, mask_available = _load_mask(config["il_frames_dir"], demo_name, local_frame=local_man_start)
        if not mask_available:
            print(f"  [INFO] {demo_name}: no mask found at local frame {local_man_start}, "
                  "using gsplat alpha only", flush=True)

        # 3. Back-project centroid
        try:
            centroid_world = _backproject_centroid(
                mask, obj_depth, obj_alpha, scene_c2w,
                fx, fy, cx, cy, obj_h, obj_w,
            )
        except ValueError as e:
            print(f"  [SKIP] {demo_name}: {e}", flush=True)
            continue

        # 4. Convert to sim world
        s3 = sim3_io.get_active()
        # ★ USE THE SCALE THAT WAS FITTED, NOT THE ONE IN THE CONFIG (2026-10-19).
        #   `delta_scale` above comes from config.get("delta_scale", 1.0); the Sim(3) JSON carries
        #   the value Umeyama actually solved for. On the real bottle capture these DISAGREE --
        #   config 1.0 vs fitted 1.0898 -- so ~9% of every distance was silently dropped, with
        #   nothing printed. Sim is unaffected: its splat is metric and both are 1.0.
        _scale = float(getattr(s3, "scale", delta_scale) or delta_scale)
        if abs(_scale - delta_scale) > 1e-6:
            print(f"[WARN] delta_scale disagreement: config={delta_scale:.6f} "
                  f"fitted={_scale:.6f} ({sim3_io.get_active_path()}). Using the FITTED value.",
                  flush=True)
        centroid_sim = s3.R.T @ (centroid_world - s3.T) / _scale

        # 5. Project to 2D
        u_2d, v_2d = _project_centroid_to_2d(centroid_world, scene_c2w, fx, fy, cx, cy)

        # 6. Save visualization
        _save_visualization(
            mask, centroid_world, scene_c2w, demo_name, config["out_dir"],
            config["il_frames_dir"], fx, fy, cx, cy, obj_h, obj_w,
            local_frame=local_man_start,
            obj_rgb=obj_rgb, obj_alpha=obj_alpha,
        )

        results[demo_name] = {
            "centroid_world": centroid_world.tolist(),
            "centroid_sim": centroid_sim.tolist(),
            "centroid_2d": [u_2d, v_2d],
            "first_frame": first_frame,
            "src_idx": src_idx,
        }

    # Save results
    os.makedirs(config["out_dir"], exist_ok=True)
    out_path = os.path.join(config["out_dir"], "centroids.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[DONE] Saved centroids for {len(results)} demos to {out_path}", flush=True)

    # Per-source median centroid: project on first demo of that group.
    by_src = {}
    for demo, r in results.items():
        by_src.setdefault(r["src_idx"], []).append((demo, r))
    median_summary = {}
    print("\n[MEDIAN] Per-source (per-view) median centroid (world, sim):", flush=True)
    for src_idx in sorted(by_src.keys()):
        group = by_src[src_idx]
        worlds = np.array([r["centroid_world"] for _, r in group])
        sims = np.array([r["centroid_sim"] for _, r in group])
        med_world = np.median(worlds, axis=0)
        med_sim = np.median(sims, axis=0)
        n = len(group)
        print(f"  src[{src_idx}] (n={n}): world={med_world.tolist()}  "
              f"sim={med_sim.tolist()}", flush=True)
        median_summary[src_idx] = {
            "n_demos": n,
            "median_world": med_world.tolist(),
            "median_sim": med_sim.tolist(),
            "demos": [d for d, _ in group],
        }

        # Pick a representative demo (first in group) to render the median on.
        rep_demo, rep_r = group[0]
        rep_frame = rep_r["first_frame"]
        rep_scene_c2w = scene_pose_dict[rep_frame]
        _, _, _, rep_h, rep_w, rep_fx, rep_fy, rep_cx, rep_cy = _get_runner(src_idx)
        rep_local_man_start = (
            int(local_start_end[rep_demo][0]) if rep_demo in local_start_end else 0
        )
        rep_mask, _ = _load_mask(
            config["il_frames_dir"], rep_demo, local_frame=rep_local_man_start
        )

        # Build base image (RGB > mask > skip).
        rgb_path = os.path.join(
            config["il_frames_dir"], rep_demo, "rgb",
            f"{rep_local_man_start:06d}.png",
        )
        if os.path.exists(rgb_path):
            base_bgr = cv2.imread(rgb_path)
            ref_h, ref_w = base_bgr.shape[:2]
            source = "RGB"
        elif rep_mask is not None:
            base_bgr = cv2.cvtColor(rep_mask.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)
            ref_h, ref_w = base_bgr.shape[:2]
            source = "mask"
        else:
            print(f"  [WARN] src[{src_idx}]: no base image for {rep_demo}, "
                  "skipping median viz", flush=True)
            continue

        # Project + scale to image resolution (gsplat render res → image res).
        u, v = _project_centroid_to_2d(
            med_world, rep_scene_c2w, rep_fx, rep_fy, rep_cx, rep_cy
        )
        u_vis = u * (ref_w / rep_w)
        v_vis = v * (ref_h / rep_h)
        center = (int(round(u_vis)), int(round(v_vis)))
        cv2.circle(base_bgr, center, 14, (0, 0, 255), -1)
        cv2.circle(base_bgr, center, 16, (0, 255, 255), 2)
        cv2.putText(
            base_bgr, f"src[{src_idx}] median (n={n})",
            (max(10, center[0] - 100), max(30, center[1] - 25)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
        )

        vis_dir = os.path.join(config["out_dir"], "visualizations")
        os.makedirs(vis_dir, exist_ok=True)
        med_path = os.path.join(vis_dir, f"median_src{src_idx}_on_{rep_demo}.png")
        cv2.imwrite(med_path, base_bgr)
        print(f"    Saved median viz on {source}: {med_path}", flush=True)

    med_path = os.path.join(config["out_dir"], "centroid_medians.json")
    with open(med_path, "w") as f:
        json.dump(median_summary, f, indent=2)
    print(f"[DONE] Saved per-source medians to {med_path}", flush=True)


if __name__ == "__main__":
    main()
