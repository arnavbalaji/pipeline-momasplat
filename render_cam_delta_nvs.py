"""
Camera-delta novel view synthesis: scene + object (+ optional robot) at perturbed camera poses.

For each demo's frames (or a sampled subset), applies each camera delta from a JSON
file to the scene camera pose, renders the composed scene + object, and optionally
composites the robot layer. Outputs per-frame images, composed depth maps (.npy),
and per-delta videos.

Output structure:
  frames/<demo>/<delta_I>/XXXXXX.png          — composed BGR image
  frames/<demo>/<delta_I>/XXXXXX_depth.npy    — composed depth map (float32)
  videos/<demo>/<demo>_delta_I.mp4            — per-delta video
  cam_deltas/<demo>/cam_deltas.npy            — applied deltas

Camera delta conventions (auto-detected by length):

  4-element [dx, dy, dz, yaw] (yaw-only, matches render_scene_images.py):
  - Translation [dx, dy, dz] in camera-local optical frame, scaled by delta_scale
  - Yaw (radians) rotates about camera Y axis
  - Math: t_new = t_wc + R_wc @ (delta[:3] * scale), R_new = R_wc @ R_y(yaw)

  6-element [tx, ty, tz, rx, ry, rz] (full rotation):
  - Translation [tx, ty, tz] in camera-local optical frame, scaled by delta_scale
  - Rotation [rx, ry, rz] Euler xyz angles in degrees (optical frame)
  - Math: t_new = t_wc + R_wc @ (delta[:3] * scale), R_new = R_wc @ R_euler(rx,ry,rz)

Usage:
    CUDA_HOME=/lusr/cuda-12.1.1 PATH=/lusr/cuda-12.1.1/bin:$PATH \\
      /data/sateesh/miniconda3/bin/conda run -n gsplat3 \\
      python render_cam_delta_nvs.py --config config_cam_delta_nvs.yaml

    # Override config values via CLI:
    python render_cam_delta_nvs.py --config config_cam_delta_nvs.yaml \\
        --out_dir /tmp/delta_test --sample_rate 10
"""

import sys
sys.path.insert(0, "/data/sateesh/3D-moma/gsplat/examples")

import argparse
import json
import os

import cv2
import numpy as np
import yaml
from PIL import Image
from scipy.spatial.transform import Rotation
from tqdm import tqdm
from nerfbaselines import load_checkpoint

from processing_utils.scene_render_utils import load_colmap_cameras, make_camera, render_frame
from processing_utils.object_render_utils import (
    load_runner,
    get_intrinsics,
    render_single_pose_raw,
    composite_frame,
    save_mp4_and_frames,
)
from processing_utils.compose_utils import (
    compute_T_WO,
    derive_object_pose,
    render_composed_frame_with_depth,
    build_pose_dict,
    get_robot_frames,
    composite_robot,
    composite_with_depth,
)


# ---------------------------------------------------------------------------
# Config loading (YAML + CLI overrides, same pattern as reconstruct_scene_object_robot.py)
# ---------------------------------------------------------------------------

def load_config_and_args():
    """Load YAML config then override with any explicitly provided CLI args."""
    parser = argparse.ArgumentParser(
        description="Camera-delta NVS: scene + object (+ robot) at perturbed camera poses."
    )
    parser.add_argument("--config", required=True, help="Path to YAML config file")

    # All config fields as optional CLI overrides
    parser.add_argument("--scene_checkpoint",  default=None)
    parser.add_argument("--scene_colmap_dir",  default=None)
    parser.add_argument("--scene_images_dir",  default=None)
    parser.add_argument("--scene_poses",       default=None)
    parser.add_argument("--object_ckpt",       default=None)
    parser.add_argument("--object_data_dir",   default=None)
    parser.add_argument("--object_poses",      default=None)
    parser.add_argument("--cam_deltas_json",   default=None)
    parser.add_argument("--delta_scale", type=float, default=None)
    parser.add_argument("--robot_dir",         default=None)
    parser.add_argument("--start_stop_json",   default=None)
    parser.add_argument("--out_dir",           default=None)
    parser.add_argument("--demo_names", nargs="+", default=None)
    parser.add_argument("--sample_rate", type=int, default=None)
    parser.add_argument("--skip_initial_frames", type=int, default=None)
    parser.add_argument("--obj_alpha",   type=float, default=None)
    parser.add_argument("--robot_alpha", type=float, default=None)
    parser.add_argument("--depth_scale", type=float, default=None)
    parser.add_argument("--no_depth",    action="store_true", default=False)
    parser.add_argument("--fps",         type=int,   default=None)
    parser.add_argument("--save_frames", action="store_true", default=None)
    parser.add_argument("--save_videos", action="store_true", default=None)

    cli = parser.parse_args()

    with open(cli.config) as f:
        cfg = yaml.safe_load(f)

    # Apply CLI overrides
    for key in ["scene_checkpoint", "scene_colmap_dir", "scene_images_dir", "scene_poses",
                "object_ckpt", "object_data_dir", "object_poses", "cam_deltas_json",
                "delta_scale", "robot_dir", "start_stop_json", "out_dir", "demo_names",
                "sample_rate", "skip_initial_frames", "obj_alpha", "robot_alpha",
                "depth_scale", "fps"]:
        val = getattr(cli, key)
        if val is not None:
            cfg[key] = val
    if cli.save_frames:
        cfg["save_frames"] = True
    if cli.save_videos:
        cfg["save_videos"] = True
    if cli.no_depth:
        cfg["use_depth"] = False

    # Defaults
    cfg.setdefault("delta_scale", 19.6)
    cfg.setdefault("robot_dir", None)
    cfg.setdefault("demo_names", [])
    cfg.setdefault("sample_rate", 1)
    cfg.setdefault("skip_initial_frames", 0)
    cfg.setdefault("obj_alpha", 1.0)
    cfg.setdefault("robot_alpha", 0.8)
    cfg.setdefault("depth_scale", 14.0)
    cfg.setdefault("use_depth", True)
    cfg.setdefault("fps", 4)
    cfg.setdefault("save_frames", True)
    cfg.setdefault("save_videos", True)
    cfg.setdefault("scene_images_dir", None)

    return cfg


# ---------------------------------------------------------------------------
# Utility: format delta as label
# ---------------------------------------------------------------------------

def format_delta_label(delta):
    """Format a delta [dx, dy, dz, yaw] as a string label.

    Example: [0.1, 0.0, 0.0, 0.2] -> "0.1_0_0_0.2"
    """
    parts = []
    for v in delta:
        v = round(v, 4)
        if v == 0:
            v = 0.0          # canonicalize -0.0 → 0.0
        parts.append(str(int(v)) if v == int(v) else str(v))
    return "_".join(parts)


def find_robot_delta_dir(robot_demo_dir, base_delta, tol=1e-3):
    """Find the matching robot subdir by exact name, then fuzzy numeric match."""
    if base_delta is None or robot_demo_dir is None:
        return None
    label = format_delta_label(base_delta)
    exact = os.path.join(robot_demo_dir, label)
    if os.path.isdir(exact):
        return exact
    # Fuzzy: parse existing dirs as float vectors and pick closest
    target = np.array(base_delta, dtype=float)
    best_dir, best_dist = None, float("inf")
    try:
        for entry in os.scandir(robot_demo_dir):
            if not entry.is_dir():
                continue
            parts = entry.name.split("_")
            if len(parts) != len(target):
                continue
            try:
                vec = np.array([float(p) for p in parts])
            except ValueError:
                continue
            dist = np.max(np.abs(vec - target))
            if dist < best_dist:
                best_dist, best_dir = dist, entry.path
    except OSError:
        pass
    if best_dir is not None and best_dist <= tol:
        return best_dir
    return None



# ---------------------------------------------------------------------------
# Camera delta application
# ---------------------------------------------------------------------------

def apply_cam_delta(pose34, delta, scale=1.0):
    """Apply [dx, dy, dz, yaw] delta to a 3x4 c2w pose.

    Camera-frame convention (from render_scene_images.py):
      - Translation [dx,dy,dz]*scale applied in camera-local frame using original rotation
      - Yaw (radians) applied as post-multiply rotation about camera Y axis
      - Order: translate first (in original frame), then rotate

    Args:
        pose34: [3, 4] cam-to-world matrix
        delta: [dx, dy, dz, yaw] camera delta
        scale: multiplier for translation components (not yaw)

    Returns:
        [3, 4] perturbed cam-to-world matrix
    """
    dx, dy, dz, yaw = delta
    R_wc = pose34[:3, :3].astype(np.float32)
    t_wc = pose34[:3, 3].astype(np.float32)

    # 1. Translate in camera-local frame (using original R)
    delta_cam = np.array([dx, dy, dz], dtype=np.float32) * scale
    t_new = t_wc + R_wc @ delta_cam

    # 2. Rotate: post-multiply yaw about camera Y
    R_delta = Rotation.from_euler('y', yaw, degrees=False).as_matrix().astype(np.float32)
    R_new = R_wc @ R_delta

    pose_new = np.zeros((3, 4), dtype=np.float32)
    pose_new[:3, :3] = R_new
    pose_new[:3, 3] = t_new
    return pose_new


def apply_cam_delta_full_rotation(pose34, delta, scale=1.0):
    """Apply [tx, ty, tz, rx, ry, rz] delta to a 3x4 c2w pose.

    Full-rotation variant: instead of yaw-only, applies a full 3-axis rotation.

    Delta components (all in camera-local optical frame):
      - Translation [tx, ty, tz] scaled by `scale`, applied in camera-local frame
      - Rotation [rx, ry, rz] Euler xyz angles in **degrees**, not scaled

    The rotation was computed as:
      R_delta_opt = USD_TO_OPT @ (R_before.inv() * R_after) @ USD_TO_OPT.T
      euler_opt   = Rotation.from_matrix(R_delta_opt).as_euler('xyz', degrees=True)

    Args:
        pose34: [3, 4] cam-to-world matrix
        delta: [tx, ty, tz, rx, ry, rz] camera delta
        scale: multiplier for translation components (not rotation)

    Returns:
        [3, 4] perturbed cam-to-world matrix
    """
    tx, ty, tz, rx, ry, rz = delta
    R_wc = pose34[:3, :3].astype(np.float32)
    t_wc = pose34[:3, 3].astype(np.float32)

    # 1. Translate in camera-local frame (using original R)
    delta_cam = np.array([tx, ty, tz], dtype=np.float32) * scale
    t_new = t_wc + R_wc @ delta_cam

    # 2. Full rotation: post-multiply in camera frame
    R_delta = Rotation.from_euler('xyz', [rx, ry, rz], degrees=True).as_matrix().astype(np.float32)
    R_new = R_wc @ R_delta

    pose_new = np.zeros((3, 4), dtype=np.float32)
    pose_new[:3, :3] = R_new
    pose_new[:3, 3] = t_new
    return pose_new


# ---------------------------------------------------------------------------
# Per-demo processing
# ---------------------------------------------------------------------------

def process_demo(demo_name, common_frames, scene_pose_dict, obj_pose_dict,
                 cam_deltas, base_deltas, method, ref_cam,
                 runner, cfg_gsplat, K, height, width,
                 robot_demo_dir, robot_offset, has_robot,
                 frames_dir, videos_dir,
                 delta_scale, obj_alpha, robot_alpha, depth_scale,
                 use_depth, save_frames, save_videos, fps):
    """Render composed frames at camera-delta perturbed poses for one demo.

    For each camera delta, iterates over all sampled frames, applies the delta,
    renders scene+object (+ optional robot), and saves images/videos.
    Base deltas are used for output directory naming.
    """
    if save_videos:
        demo_videos_dir = os.path.join(videos_dir, demo_name)
        os.makedirs(demo_videos_dir, exist_ok=True)

    for delta_i, cam_delta in enumerate(cam_deltas):
        # Use base_delta values for labeling, camera delta for rendering
        base_delta = base_deltas[delta_i] if delta_i < len(base_deltas) else None
        delta_label = format_delta_label(base_delta) if base_delta is not None else f"delta_{delta_i}"
        frames_pil = []

        if save_frames:
            delta_frames_dir = os.path.join(frames_dir, demo_name, delta_label)
            os.makedirs(delta_frames_dir, exist_ok=True)

        # Locate per-delta robot subdir (e.g., rendered_robot/demo_X/<dx_dy_dz>/)
        robot_delta_dir = None
        robot_delta_frames = set()
        if has_robot and robot_demo_dir is not None:
            robot_delta_dir = find_robot_delta_dir(robot_demo_dir, base_delta)
            if robot_delta_dir is not None:
                robot_delta_frames = get_robot_frames(robot_delta_dir)

        # When robot_dir exists, only render frames that are in robot_dir.
        # Skip delta entirely if no robot subdir or no matching frames.
        if has_robot:
            if not robot_delta_frames:
                print(f"  [SKIP] {demo_name} {delta_label}: no robot dir/frames, skipping delta", flush=True)
                continue
            delta_frames = sorted(
                robot_offset + i for i in robot_delta_frames
                if robot_offset + i in scene_pose_dict
                and robot_offset + i in obj_pose_dict
            )
            if not delta_frames:
                print(f"  [SKIP] {demo_name} {delta_label}: no frames with pose coverage", flush=True)
                continue
        else:
            delta_frames = common_frames

        for frame_idx in tqdm(delta_frames, desc=f"  {demo_name} {delta_label}", leave=False):
            # Get original poses
            scene_c2w = scene_pose_dict[frame_idx]
            obj_c2w = obj_pose_dict[frame_idx]

            # Compute T_WO from original (unperturbed) poses
            T_WC = np.eye(4)
            T_WC[:3, :] = scene_c2w[:3, :]
            T_OC = obj_c2w.astype(np.float64)
            T_WO = compute_T_WO(T_WC, T_OC)

            # Apply camera delta to scene pose
            if len(cam_delta) == 6:
                perturbed_pose34 = apply_cam_delta_full_rotation(scene_c2w[:3, :], cam_delta, delta_scale)
            else:
                perturbed_pose34 = apply_cam_delta(scene_c2w[:3, :], cam_delta, delta_scale)

            # Always render with depth for composed depth map
            scene_bgr, scene_depth, obj_rgb, obj_alpha_arr, obj_depth = \
                render_composed_frame_with_depth(
                    method, ref_cam, perturbed_pose34,
                    runner, cfg_gsplat, K, height, width, T_WO)

            scene_depth_scaled = scene_depth / depth_scale
            obj_depth_scaled = obj_depth / depth_scale
           # import pdb; pdb.set_trace()
            # Render composed frame (with or without robot)
            if has_robot and robot_delta_dir is not None:
                # Check if robot frame exists for this delta
                local_robot_idx = frame_idx - robot_offset
                robot_bgr = None
                if local_robot_idx in robot_delta_frames:
                    robot_path = os.path.join(robot_delta_dir, f"{local_robot_idx:06d}.png")
                    robot_bgr = cv2.imread(robot_path)

                if robot_bgr is not None and use_depth:
                    # Depth-aware compositing
                    mask_path = os.path.join(robot_delta_dir, f"{local_robot_idx:06d}_robot_mask.npy")
                    robot_mask = np.load(mask_path)
                    depth_path = os.path.join(robot_delta_dir, f"{local_robot_idx:06d}_depth.npy")
                    robot_depth = np.load(depth_path)

                    result_bgr, composed_depth = composite_with_depth(
                        scene_bgr, scene_depth_scaled,
                        obj_rgb, obj_alpha_arr, obj_depth_scaled,
                        robot_bgr, robot_mask, robot_depth,
                        obj_alpha, robot_alpha)

                elif robot_bgr is not None:
                    # Naive compositing (no depth test for robot)
                    merged_bgr = composite_frame(obj_rgb, obj_alpha_arr, scene_bgr)
                    mask_path = os.path.join(robot_delta_dir, f"{local_robot_idx:06d}_robot_mask.npy")
                    robot_mask = np.load(mask_path)
                    result_bgr = composite_robot(merged_bgr, robot_bgr, robot_alpha, robot_mask)

                    # Compose depth: object over scene
                    alpha_2d = obj_alpha_arr[..., 0]
                    composed_depth = np.where(alpha_2d > 0, obj_depth_scaled, scene_depth_scaled)
                else:
                    # Robot frame missing, render without
                    result_bgr = composite_frame(obj_rgb, obj_alpha_arr, scene_bgr)
                    alpha_2d = obj_alpha_arr[..., 0]
                    composed_depth = np.where(alpha_2d > 0, obj_depth_scaled, scene_depth_scaled)
            else:
                # No robot
                result_bgr = composite_frame(obj_rgb, obj_alpha_arr, scene_bgr)
                alpha_2d = obj_alpha_arr[..., 0]
                composed_depth = np.where(alpha_2d > 0, obj_depth_scaled, scene_depth_scaled)

            # Save frame and depth (using local frame index within demo)
            if save_frames:
                local_idx = frame_idx - robot_offset
                cv2.imwrite(os.path.join(delta_frames_dir, f"{local_idx:06d}.png"), result_bgr)
                np.save(os.path.join(delta_frames_dir, f"{local_idx:06d}_depth.npy"), composed_depth)

            # Collect for video (BGR → RGB → PIL)
            frames_pil.append(Image.fromarray(result_bgr[:, :, ::-1]))

        # Save per-delta video
        if save_videos and frames_pil:
            mp4_path = save_mp4_and_frames(
                frames_pil, demo_videos_dir, demo_name, delta_label,
                save_frames=False, fps=fps)
            print(f"  [INFO] Saved {mp4_path}", flush=True)

    # Save which deltas were used
    deltas_dir = os.path.join(os.path.dirname(frames_dir), "cam_deltas", demo_name)
    os.makedirs(deltas_dir, exist_ok=True)
    np.save(os.path.join(deltas_dir, "cam_deltas.npy"), np.array(cam_deltas))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    cfg = load_config_and_args()

    print("[INFO] Config:", flush=True)
    for k, v in cfg.items():
        print(f"  {k}: {v}", flush=True)

    # Load camera deltas and base deltas
    with open(cfg["cam_deltas_json"]) as f:
        deltas_data = json.load(f)
    cam_deltas = np.array(deltas_data["cam_deltas"])
    base_deltas = np.array(deltas_data.get("base_deltas", []))
    print(f"[INFO] Loaded {len(cam_deltas)} camera deltas and {len(base_deltas)} base deltas", flush=True)

    # Load demo frame boundaries
    with open(cfg["start_stop_json"]) as f:
        start_stop = json.load(f)

    demo_names = cfg["demo_names"] if cfg["demo_names"] else list(start_stop.keys())

    # Build per-frame pose dicts
    print("[INFO] Loading scene poses...", flush=True)
    scene_pose_dict = build_pose_dict(cfg["scene_poses"])
    print(f"[INFO] Scene poses: {len(scene_pose_dict)} frames", flush=True)

    print("[INFO] Loading object poses...", flush=True)
    obj_pose_dict = build_pose_dict(cfg["object_poses"])
    print(f"[INFO] Object poses: {len(obj_pose_dict)} frames", flush=True)

    # Load COLMAP cameras (for intrinsics)
    print("[INFO] Loading COLMAP cameras...", flush=True)
    dataset = load_colmap_cameras(
        cfg["scene_colmap_dir"],
        images_dir=cfg["scene_images_dir"],
    )
    ref_cam = dataset["cameras"][0]

    # Output directories
    out_dir = cfg["out_dir"]
    frames_dir = os.path.join(out_dir, "frames")
    videos_dir = os.path.join(out_dir, "videos")
    os.makedirs(out_dir, exist_ok=True)
    if cfg["save_frames"]:
        os.makedirs(frames_dir, exist_ok=True)
    if cfg["save_videos"]:
        os.makedirs(videos_dir, exist_ok=True)

    # Check robot availability
    has_robot_global = cfg["robot_dir"] is not None and os.path.isdir(cfg.get("robot_dir", ""))

    # Compute robot_offset per demo (same logic as reconstruct_scene_object_robot.py).
    # Always built so frame naming uses local (demo-relative) indices matching robot files.
    sorted_demos = sorted(start_stop.keys(), key=lambda k: start_stop[k][0])
    robot_offset = {}
    prev_end = 0
    for demo in sorted_demos:
        robot_offset[demo] = prev_end
        prev_end = int(start_stop[demo][3])

    # Load models
    print("[INFO] Loading scene checkpoint...", flush=True)
    with load_checkpoint(cfg["scene_checkpoint"], backend="python") as (method, _):
        print("[INFO] Loading object runner...", flush=True)
        runner, cfg_gsplat = load_runner(cfg["object_ckpt"], cfg["object_data_dir"], out_dir)
        K, height, width = get_intrinsics(runner)
        print(f"[INFO] Object render size: {width}x{height}", flush=True)
        
        demos_processed = 0
        for demo_name in tqdm(demo_names, desc="Demos"):
            if demo_name not in start_stop:
                print(f"[WARN] {demo_name} not in start_stop_json, skipping.", flush=True)
                continue

            man_start = int(start_stop[demo_name][0])
            end_exclusive = int(start_stop[demo_name][3])

            # Find common frames with both scene + object poses
            scene_frames = {f for f in scene_pose_dict if man_start <= f < end_exclusive}
            obj_frames = {f for f in obj_pose_dict if man_start <= f < end_exclusive}
            common_frames = sorted(scene_frames & obj_frames)

            # Check robot availability for this demo
            has_robot = False
            robot_demo_dir = None
            offset = robot_offset.get(demo_name, 0)
            if has_robot_global:
                candidate = os.path.join(cfg["robot_dir"], demo_name)
                if os.path.isdir(candidate):
                    robot_demo_dir = candidate
                    has_robot = True

            if not common_frames:
                print(f"[SKIP] {demo_name}: no common frames in range "
                      f"[{man_start}, {end_exclusive})", flush=True)
                continue

            # Skip initial frames
            skip_n = cfg["skip_initial_frames"]
            if skip_n > 0:
                common_frames = common_frames[skip_n:]

            # Sample frames
            sample_rate = cfg["sample_rate"]
            if sample_rate > 1:
                common_frames = common_frames[::sample_rate]

            if not common_frames:
                print(f"[SKIP] {demo_name}: no frames after sampling", flush=True)
                continue

            print(f"[INFO] {demo_name}: {len(common_frames)} frames, "
                  f"{len(cam_deltas)} deltas, robot={'yes' if has_robot else 'no'}", flush=True)

            process_demo(
                demo_name, common_frames, scene_pose_dict, obj_pose_dict,
                cam_deltas, base_deltas, method, ref_cam,
                runner, cfg_gsplat, K, height, width,
                robot_demo_dir, offset, has_robot,
                frames_dir, videos_dir,
                delta_scale=cfg["delta_scale"],
                obj_alpha=cfg["obj_alpha"],
                robot_alpha=cfg["robot_alpha"],
                depth_scale=cfg["depth_scale"],
                use_depth=cfg["use_depth"],
                save_frames=cfg["save_frames"],
                save_videos=cfg["save_videos"],
                fps=cfg["fps"],
            )
            demos_processed += 1

    print(f"[DONE] Processed {demos_processed} demos. Output: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
