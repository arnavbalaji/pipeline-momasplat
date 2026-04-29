"""
compute_centroids.py — Object centroid computation via gsplat depth + segmentation masks.

For each demo, renders object depth via the object gsplat model, loads the
segmentation mask, back-projects masked pixels to 3D, and outputs the centroid
in both COLMAP-world and sim-world coordinates.

Runs in gsplat3 env (requires CUDA).  Called as a subprocess by
circular_trajectory_sampler.py (behavior env).

Output:
  {out_dir}/centroids.json
  {out_dir}/visualizations/{demo}_centroid_vis.png

Usage:
    CUDA_HOME=/lusr/cuda-12.1.1 PATH=/lusr/cuda-12.1.1/bin:$PATH \\
      /data/sateesh/miniconda3/bin/conda run -n gsplat3 \\
      python compute_centroids.py --config configs/circular_traj_config.yaml \\
        [--demo_names demo_21] [--out_dir ...]
"""

import sys
sys.path.insert(0, "/data/sateesh/3D-moma/gsplat/examples")
sys.path.insert(0, "/home/ec2-user/object-gsplat/examples")

import argparse
import json
import os

import cv2
import numpy as np
import yaml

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
    """Load interpolated poses NPZ → {frame_idx(int): c2w(4,4)}.

    Accepts a single path (str) or a list of paths; in the list case, pose
    dicts are merged in order (later entries override earlier on conflicting
    frame indices). Useful when demos span multiple capture sessions with
    separate obj_poses npz files.
    """
    if isinstance(npz_path, (list, tuple)):
        merged = {}
        for p in npz_path:
            data = np.load(p, allow_pickle=True)
            merged.update({int(fi): c2w for fi, c2w
                           in zip(data["frame_indices"], data["camtoworld"])})
        return merged
    data = np.load(npz_path, allow_pickle=True)
    return {int(fi): c2w for fi, c2w in zip(data["frame_indices"], data["camtoworld"])}

# Sim-to-COLMAP coordinate transform (from demo_21 first frame).
R_SIM_TO_COLMAP = np.array([
    [ 0.25604732,  0.96658476,  0.02269505],
    [ 0.29472547, -0.05537003, -0.95386098],
    [-0.92080067,  0.25098735, -0.29913949],
])
T_SIM_TO_COLMAP = np.array([-2.74985498, 4.91813076, 7.84760498])


def _render_object_depth(runner, cfg_gsplat, K, obj_h, obj_w, scene_c2w_44, obj_c2w_44):
    """Render object depth and alpha at the scene camera pose."""
    T_WO = compute_T_WO(scene_c2w_44, obj_c2w_44)
    T_OC = derive_object_pose(T_WO, scene_c2w_44)
    _, obj_alpha, obj_depth = render_single_pose_raw(
        runner, cfg_gsplat, K, obj_h, obj_w, T_OC,
    )
    return obj_depth, obj_alpha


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
                        il_frames_dir, fx, fy, cx, cy, obj_h, obj_w, local_frame=0):
    """Save centroid dot overlaid on original RGB image (or alpha mask if no RGB/mask)."""
    u_obj, v_obj = _project_centroid_to_2d(centroid_world, c2w_44, fx, fy, cx, cy)

    # Scale from render resolution to image resolution
    ref_h = mask.shape[0] if mask is not None else obj_h
    ref_w = mask.shape[1] if mask is not None else obj_w
    u_vis = u_obj * (ref_w / obj_w)
    v_vis = v_obj * (ref_h / obj_h)
    center = (int(round(u_vis)), int(round(v_vis)))

    vis_dir = os.path.join(out_dir, "visualizations")
    os.makedirs(vis_dir, exist_ok=True)

    # Overlay on original RGB
    rgb_path = os.path.join(il_frames_dir, demo_name, "rgb", f"{local_frame:06d}.png")
    if os.path.exists(rgb_path):
        rgb_img = cv2.imread(rgb_path)
        cv2.circle(rgb_img, center, 10, (0, 0, 255), -1)
        cv2.circle(rgb_img, center, 12, (0, 255, 255), 2)
        vis_path = os.path.join(vis_dir, f"{demo_name}_centroid_vis.png")
        cv2.imwrite(vis_path, rgb_img)
        print(f"    Saved centroid on RGB: {vis_path}", flush=True)
    elif mask is not None:
        # Fallback: overlay on segmentation mask
        vis = (mask.astype(np.uint8) * 255)
        vis_bgr = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
        cv2.circle(vis_bgr, center, 10, (0, 0, 255), -1)
        cv2.circle(vis_bgr, center, 12, (0, 255, 255), 2)
        vis_path = os.path.join(vis_dir, f"{demo_name}_centroid_vis.png")
        cv2.imwrite(vis_path, vis_bgr)
        print(f"    Saved centroid on mask (no RGB found): {vis_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Compute object centroids via gsplat")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--demo_names", nargs="+", default=None)
    cli = parser.parse_args()

    with open(cli.config) as f:
        config = yaml.safe_load(f)

    if cli.out_dir is not None:
        config["out_dir"] = cli.out_dir
    if cli.demo_names is not None:
        config["demo_names"] = cli.demo_names

    config.setdefault("demo_names", [])

    # Resolve object sources (multi-source schema with single-source backcompat).
    # Each source is {object_ckpt, object_data_dir, object_poses}; per-demo routing
    # selects the source whose obj_pose_dict contains the demo's first_frame.
    if "object_sources" in config:
        sources_cfg = config["object_sources"]
    else:
        sources_cfg = [{
            "object_ckpt": config["object_ckpt"],
            "object_data_dir": config["object_data_dir"],
            "object_poses": config["object_poses"],
        }]

    print(f"[INFO] Loading {len(sources_cfg)} object gsplat source(s)...", flush=True)
    sources = []
    fx = fy = cx = cy = None
    obj_h = obj_w = None
    for i, src in enumerate(sources_cfg):
        print(f"[INFO]  source[{i}] ckpt={src['object_ckpt']}", flush=True)
        runner_i, cfg_i = load_runner(
            src["object_ckpt"], src["object_data_dir"], config["out_dir"]
        )
        K_i, h_i, w_i = get_intrinsics(runner_i)
        K_np = K_i.squeeze(0).cpu().numpy()
        fx_i = float(K_np[0, 0]); fy_i = float(K_np[1, 1])
        cx_i = float(config.get("calib_cx", K_np[0, 2]))
        cy_i = float(config.get("calib_cy", K_np[1, 2]))
        pose_dict_i = build_pose_dict(src["object_poses"])
        print(f"[INFO]  source[{i}] render={w_i}x{h_i} poses={len(pose_dict_i)} frames",
              flush=True)
        sources.append({
            "runner": runner_i, "cfg": cfg_i, "K": K_i,
            "h": h_i, "w": w_i,
            "fx": fx_i, "fy": fy_i, "cx": cx_i, "cy": cy_i,
            "pose_dict": pose_dict_i,
        })
        if fx is None:
            fx, fy, cx, cy = fx_i, fy_i, cx_i, cy_i
            obj_h, obj_w = h_i, w_i
    print(f"[INFO] Back-projection intrinsics (source[0]): fx={fx:.2f} fy={fy:.2f} "
          f"cx={cx:.2f} cy={cy:.2f}", flush=True)

    # Load scene poses (shared)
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
    # Non-list sentinels (e.g. "from_centroids" used by the sampler) mean
    # "process every demo in start_stop" — compute_centroids is the source of
    # truth that decides which demos have object_source coverage.
    if not demo_names or not isinstance(demo_names, list):
        demo_names = sorted(start_stop.keys(), key=lambda k: start_stop[k][0])

    results = {}
    for demo_name in demo_names:
        if demo_name not in start_stop:
            print(f"[WARN] {demo_name} not in start_stop_json, skipping", flush=True)
            continue

        first_frame = int(start_stop[demo_name][0])
        print(f"[INFO] Processing {demo_name} (frame {first_frame})...", flush=True)

        if first_frame not in scene_pose_dict:
            print(f"  [SKIP] {demo_name}: frame {first_frame} not in scene poses", flush=True)
            continue

        # Route demo to the object source containing this first_frame.
        matched = [i for i, s in enumerate(sources) if first_frame in s["pose_dict"]]
        if not matched:
            print(f"  [SKIP] {demo_name}: frame {first_frame} not in any object source",
                  flush=True)
            continue
        if len(matched) > 1:
            print(f"  [WARN] {demo_name}: frame {first_frame} present in sources "
                  f"{matched}; using source[{matched[0]}]", flush=True)
        src = sources[matched[0]]
        runner = src["runner"]; cfg_gsplat = src["cfg"]; K = src["K"]
        obj_h, obj_w = src["h"], src["w"]
        fx, fy, cx, cy = src["fx"], src["fy"], src["cx"], src["cy"]

        scene_c2w = scene_pose_dict[first_frame]
        obj_c2w = src["pose_dict"][first_frame]

        # 1. Render object depth
        obj_depth, obj_alpha = _render_object_depth(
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
        centroid_sim = R_SIM_TO_COLMAP.T @ (centroid_world - T_SIM_TO_COLMAP) / delta_scale

        # 5. Project to 2D
        u_2d, v_2d = _project_centroid_to_2d(centroid_world, scene_c2w, fx, fy, cx, cy)

        # 6. Save visualization
        _save_visualization(
            mask, centroid_world, scene_c2w, demo_name, config["out_dir"],
            config["il_frames_dir"], fx, fy, cx, cy, obj_h, obj_w,
            local_frame=local_man_start,
        )

        results[demo_name] = {
            "centroid_world": centroid_world.tolist(),
            "centroid_sim": centroid_sim.tolist(),
            "centroid_2d": [u_2d, v_2d],
            "first_frame": first_frame,
        }

    # Save results
    os.makedirs(config["out_dir"], exist_ok=True)
    out_path = os.path.join(config["out_dir"], "centroids.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[DONE] Saved centroids for {len(results)} demos to {out_path}", flush=True)


if __name__ == "__main__":
    main()
