"""
Reconstruct per-demo videos compositing scene + object + robot layers.

Compositing stack (bottom to top):
  1. Scene gsplat render (background)
  2. Object gsplat alpha-blended onto scene (no depth test vs scene)
  3. Robot image depth-tested against scene+object and blended where visible

When --use_depth (default): robot pixels are shown only where their depth is
less than the composed scene+object depth. Object pixels are always shown on
top of the scene regardless of depth.

When --no_depth: falls back to original naive alpha-blend/mask compositing.

Object/scene gsplat depths are divided by --depth_scale (default 14) to match
the robot depth scale.

Usage:
    CUDA_HOME=/lusr/cuda-12.1.1 PATH=/lusr/cuda-12.1.1/bin:$PATH \\
      conda run -n gsplat_wg \\
      python reconstruct_scene_object_robot.py --config config_reconstruct.yaml

    # Override config values via CLI:
    python reconstruct_scene_object_robot.py --config config_reconstruct.yaml \\
        --out_dir /tmp/recon_test --robot_alpha 0.9 --save_frames
"""

import sys
sys.path.insert(0, "/data/sateesh/3D-moma/gsplat/examples")

import argparse
import json
import os

import cv2
import imageio
import numpy as np
import yaml
from tqdm import tqdm
from nerfbaselines import load_checkpoint

from processing_utils.scene_render_utils import load_colmap_cameras, make_camera, render_frame
from processing_utils.object_render_utils import (
    load_runner,
    get_intrinsics,
    render_single_pose_raw,
    composite_frame,
)


def load_config_and_args():
    """Load YAML config then override with any explicitly provided CLI args."""
    parser = argparse.ArgumentParser(
        description="Reconstruct per-demo scene+object+robot composite videos."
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
    parser.add_argument("--robot_dir",         default=None)
    parser.add_argument("--start_stop_json",   default=None)
    parser.add_argument("--out_dir",           default=None)
    parser.add_argument("--robot_alpha", type=float, default=None,
                        help="Blending weight for robot layer (0=invisible, 1=fully opaque; default: 0.8)")
    parser.add_argument("--obj_alpha",   type=float, default=None,
                        help="Blending weight for object layer (default: 1.0)")
    parser.add_argument("--depth_scale", type=float, default=None,
                        help="Divisor to scale scene/object gsplat depth into robot depth space (default: 14.0)")
    parser.add_argument("--fps",         type=int,   default=None)
    parser.add_argument("--save_frames", action="store_true", default=None,
                        help="Save individual composite PNGs alongside videos")
    parser.add_argument("--no_depth",    action="store_true", default=False,
                        help="Disable depth-based compositing (use naive alpha blend)")
    parser.add_argument("--skip_initial_frames", type=int, default=None,
                        help="Skip the first N frames of each demo (default: 0)")

    cli = parser.parse_args()

    with open(cli.config) as f:
        cfg = yaml.safe_load(f)

    # Apply CLI overrides for any explicitly provided values
    for key in ["scene_checkpoint", "scene_colmap_dir", "scene_images_dir", "scene_poses",
                "object_ckpt", "object_data_dir", "object_poses", "robot_dir",
                "start_stop_json", "out_dir", "robot_alpha", "obj_alpha", "depth_scale", "fps",
                "skip_initial_frames"]:
        val = getattr(cli, key)
        if val is not None:
            cfg[key] = val
    if cli.save_frames:
        cfg["save_frames"] = True
    if cli.no_depth:
        cfg["use_depth"] = False

    # Defaults for optional fields
    cfg.setdefault("robot_alpha", 0.8)
    cfg.setdefault("obj_alpha",   1.0)
    cfg.setdefault("depth_scale", 14.0)
    cfg.setdefault("fps",         5)
    cfg.setdefault("save_frames", False)
    cfg.setdefault("use_depth",   True)
    cfg.setdefault("skip_initial_frames", 0)

    return cfg


def build_pose_dict(npz_path):
    """Load an interpolated poses NPZ and return {frame_idx(int): c2w(4,4)}."""
    data = np.load(npz_path, allow_pickle=True)
    frame_indices = data["frame_indices"]   # (N,) int32
    camtoworlds   = data["camtoworld"]      # (N, 4, 4)
    return {int(fi): c2w for fi, c2w in zip(frame_indices, camtoworlds)}


def get_robot_frames(robot_demo_dir):
    """Return set of integer frame indices available as PNGs in robot_demo_dir."""
    frames = set()
    for fname in os.listdir(robot_demo_dir):
        if fname.endswith(".png"):
            try:
                frames.add(int(os.path.splitext(fname)[0]))
            except ValueError:
                pass
    return frames


def composite_robot(scene_obj_bgr, robot_bgr, robot_alpha, robot_mask):
    """Alpha-blend robot onto scene+object only where robot_mask == 1.

    robot_mask: (H, W) binary array; pixels where mask=0 are taken from scene_obj_bgr unchanged.
    """
    blended = (robot_alpha * robot_bgr.astype(np.float32) +
               (1.0 - robot_alpha) * scene_obj_bgr.astype(np.float32)).astype(np.uint8)
    mask3 = (robot_mask[..., None] > 0)  # (H, W, 1) bool
    return np.where(mask3, blended, scene_obj_bgr)


def composite_with_depth(scene_bgr, scene_depth, obj_rgb, obj_alpha, obj_depth,
                          robot_bgr, robot_mask, robot_depth,
                          obj_alpha_blend, robot_alpha_blend):
    """Depth-aware compositing: object and robot always on top of scene.

    Object pixels (alpha > 0) are always overlaid on scene (no depth test vs scene).
    Robot pixels (mask > 0) are depth-tested only against the object: robot is shown
    where robot_depth < obj_depth, and always shown over bare scene pixels.
    Scene depth is used only for the saved composed depth map, not for visibility gating.

    Returns:
        result_bgr: [H, W, 3] uint8 BGR
        composed_depth: [H, W] float32 merged depth (scene + object + robot)
    """
    result = scene_bgr.astype(np.float32)
    # Composed depth starts from scene; overwritten by object/robot for the saved map
    composed_depth = scene_depth.copy()
    # Visibility baseline: inf so robot is always shown over bare scene pixels
    visibility_depth = np.full(scene_depth.shape, np.inf, dtype=np.float32)

    # Object: no depth test vs scene — always overlay where alpha > 0
    alpha_2d = obj_alpha[..., 0]  # [H, W]
    eff_alpha_2d = alpha_2d * obj_alpha_blend  # effective per-pixel opacity
    obj_visible = alpha_2d > 0
    if obj_visible.any():
        obj_bgr = obj_rgb[:, :, ::-1].astype(np.float32)
        blended = eff_alpha_2d[..., None] * obj_bgr + (1.0 - eff_alpha_2d[..., None]) * result
        result = np.where(obj_visible[..., None], blended, result)
        composed_depth = np.where(obj_visible, obj_depth, composed_depth)
        # Only treat object pixels as occluding the robot when they are
        # sufficiently opaque (eff_alpha >= 0.5).  Semi-transparent edges
        # (splat fringe) leave visibility_depth at inf so the robot shows through.
        obj_solid = eff_alpha_2d >= 0.5
        visibility_depth = np.where(obj_solid, obj_depth, visibility_depth)

    # Robot: depth test vs object only — always shown over bare scene pixels
    robot_visible = (robot_mask > 0) & (robot_depth < visibility_depth)
    if robot_visible.any():
        robot_f = robot_bgr.astype(np.float32)
        blended = robot_alpha_blend * robot_f + (1.0 - robot_alpha_blend) * result
        result = np.where(robot_visible[..., None], blended, result)
        composed_depth = np.where(robot_visible, robot_depth, composed_depth)

    return result.astype(np.uint8), composed_depth


def reconstruct_demo(demo_name, common_frames, scene_pose_dict, obj_pose_dict,
                     robot_demo_dir, robot_offset, method, ref_cam,
                     runner, cfg_gsplat, K, height, width,
                     videos_dir, frames_dir, depth_dir, fps,
                     obj_alpha, robot_alpha, depth_scale, use_depth, save_frames):
    """Render and composite all frames for one demo; write MP4.

    robot_offset: global frame index corresponding to robot local frame 0.
                  local_robot_idx = global_frame_idx - robot_offset
    """
    mp4_path = os.path.join(videos_dir, f"{demo_name}.mp4")
    writer = imageio.get_writer(mp4_path, fps=fps, codec="libx264", quality=8)

    if save_frames:
        demo_frames_dir = os.path.join(frames_dir, demo_name)
        os.makedirs(demo_frames_dir, exist_ok=True)
        if use_depth:
            demo_depth_dir = os.path.join(depth_dir, demo_name)
            os.makedirs(demo_depth_dir, exist_ok=True)
        else:
            demo_depth_dir = None
    else:
        demo_frames_dir = None
        demo_depth_dir = None

    skipped = 0
    for frame_idx in tqdm(common_frames, desc=demo_name):
        # 1. Render scene (with depth if use_depth)
        camera = make_camera(
            scene_pose_dict[frame_idx][:3, :],
            ref_cam.intrinsics,
            ref_cam.image_sizes,
            ref_cam.camera_models,
        )
        if use_depth:
            scene_outputs = render_frame(method, camera, outputs=("color", "depth"))
            scene_bgr = scene_outputs["color"][:, :, ::-1]  # RGB uint8 → BGR
            scene_depth = scene_outputs["depth"] / depth_scale  # [H, W] float32
        else:
            scene_outputs = render_frame(method, camera)
            scene_bgr = scene_outputs["color"][:, :, ::-1]

        # 2. Render object
        obj_rgb, alpha, obj_depth_raw = render_single_pose_raw(
            runner, cfg_gsplat, K, height, width, obj_pose_dict[frame_idx]
        )

        # 3. Load robot image + mask (locally indexed: local_idx = global - robot_offset)
        local_robot_idx = frame_idx - robot_offset
        robot_path = os.path.join(robot_demo_dir, f"{local_robot_idx:06d}.png")
        robot_bgr = cv2.imread(robot_path)
        if robot_bgr is None:
            print(f"[WARNING] Robot image not found: {robot_path}, skipping frame.", flush=True)
            skipped += 1
            continue
        mask_path = os.path.join(robot_demo_dir, f"{local_robot_idx:06d}_robot_mask.npy")
        robot_mask = np.load(mask_path)

        # 4. Composite
        if use_depth:
            obj_depth = obj_depth_raw / depth_scale  # [H, W] float32
            depth_path = os.path.join(robot_demo_dir, f"{local_robot_idx:06d}_depth.npy")
            robot_depth = np.load(depth_path)  # [H, W] float32
            result_bgr, composed_depth = composite_with_depth(
                scene_bgr, scene_depth,
                obj_rgb, alpha, obj_depth,
                robot_bgr, robot_mask, robot_depth,
                obj_alpha, robot_alpha,
            )
        else:
            scene_obj_bgr = composite_frame(obj_rgb, alpha, scene_bgr, blend_alpha=obj_alpha)
            result_bgr = composite_robot(scene_obj_bgr, robot_bgr, robot_alpha, robot_mask)

        writer.append_data(result_bgr[:, :, ::-1])  # imageio expects RGB

        if save_frames:
            cv2.imwrite(os.path.join(demo_frames_dir, f"{frame_idx:06d}.png"), result_bgr)
            if use_depth:
                np.save(os.path.join(demo_depth_dir, f"{frame_idx:06d}_depth.npy"), composed_depth)
                # Normalize to [0, 255] and save as PNG for visualization
                d_min, d_max = composed_depth.min(), composed_depth.max()
                if d_max > d_min:
                    depth_vis = ((composed_depth - d_min) / (d_max - d_min) * 255).astype(np.uint8)
                else:
                    depth_vis = np.zeros_like(composed_depth, dtype=np.uint8)
                cv2.imwrite(os.path.join(demo_depth_dir, f"{frame_idx:06d}_depth.png"), depth_vis)

    writer.close()
    if skipped:
        print(f"[WARNING] {demo_name}: {skipped} frames skipped (missing robot image).", flush=True)
    print(f"[INFO] Saved {mp4_path}", flush=True)


def main():
    cfg = load_config_and_args()

    print("[INFO] Config:")
    for k, v in cfg.items():
        print(f"  {k}: {v}", flush=True)

    # Load demo frame boundaries
    with open(cfg["start_stop_json"]) as f:
        start_stop = json.load(f)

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
    )
    ref_cam = dataset["cameras"][0]

    # Output directories
    videos_dir = os.path.join(cfg["out_dir"], "videos")
    frames_dir = os.path.join(cfg["out_dir"], "frames")
    depth_dir  = os.path.join(cfg["out_dir"], "depth_maps")
    os.makedirs(videos_dir, exist_ok=True)
    if cfg["save_frames"]:
        os.makedirs(frames_dir, exist_ok=True)
        if cfg["use_depth"]:
            os.makedirs(depth_dir, exist_ok=True)

    # Load models
    print("[INFO] Loading scene checkpoint...", flush=True)
    with load_checkpoint(cfg["scene_checkpoint"], backend="python") as (method, _):
        print("[INFO] Loading object runner...", flush=True)
        runner, cfg_gsplat = load_runner(cfg["object_ckpt"], cfg["object_data_dir"], cfg["out_dir"])
        K, height, width = get_intrinsics(runner)
        print(f"[INFO] Object render size: {width}x{height}", flush=True)
        print(f"[INFO] Depth compositing: {'enabled (depth_scale=' + str(cfg['depth_scale']) + ')' if cfg['use_depth'] else 'disabled (naive blend)'}", flush=True)

        # Compute robot_offset per demo: robot local frame 0 = global frame robot_offset[demo].
        # Offset = end_exclusive of the previous demo (0 for the first demo).
        sorted_demos = sorted(start_stop.keys(), key=lambda k: start_stop[k][0])
        robot_offset = {}
        prev_end = 0
        for demo in sorted_demos:
            robot_offset[demo] = prev_end
            prev_end = int(start_stop[demo][3])

        # Per-demo loop
        demos_processed = 0
        for demo_name in sorted_demos:
            robot_demo_dir = os.path.join(cfg["robot_dir"], demo_name)
            if not os.path.isdir(robot_demo_dir):
                print(f"[SKIP] {demo_name}: no robot dir at {robot_demo_dir}", flush=True)
                continue

            # Robot files are locally indexed (000000.png = first frame of demo).
            robot_local_frames = get_robot_frames(robot_demo_dir)
            if not robot_local_frames:
                print(f"[SKIP] {demo_name}: no robot PNG frames found", flush=True)
                continue

            # Convert local robot indices to global frame indices.
            offset = robot_offset[demo_name]
            robot_global_set = {offset + i for i in robot_local_frames}

            man_start     = int(start_stop[demo_name][0])
            end_exclusive = int(start_stop[demo_name][3])

            scene_frames  = {f for f in scene_pose_dict if man_start <= f < end_exclusive}
            obj_frames    = {f for f in obj_pose_dict   if man_start <= f < end_exclusive}
            common_frames = sorted(scene_frames & obj_frames & robot_global_set)

            if not common_frames:
                print(f"[SKIP] {demo_name}: no frames with all three (scene/object/robot) in range "
                      f"[{man_start}, {end_exclusive})", flush=True)
                continue

            skip_n = cfg["skip_initial_frames"]
            if skip_n > 0:
                common_frames = common_frames[skip_n:]
                if not common_frames:
                    print(f"[SKIP] {demo_name}: no frames remaining after skipping {skip_n}", flush=True)
                    continue

            print(f"[INFO] {demo_name}: {len(common_frames)} frames "
                  f"(range [{man_start}, {end_exclusive}), robot_offset={offset}"
                  f"{f', skipped first {skip_n}' if skip_n else ''})", flush=True)

            reconstruct_demo(
                demo_name, common_frames,
                scene_pose_dict, obj_pose_dict,
                robot_demo_dir, offset, method, ref_cam,
                runner, cfg_gsplat, K, height, width,
                videos_dir, frames_dir, depth_dir,
                fps=cfg["fps"],
                obj_alpha=cfg["obj_alpha"],
                robot_alpha=cfg["robot_alpha"],
                depth_scale=cfg["depth_scale"],
                use_depth=cfg["use_depth"],
                save_frames=cfg["save_frames"],
            )
            demos_processed += 1

    print(f"[INFO] Done. Processed {demos_processed} demos. Output: {cfg['out_dir']}", flush=True)


if __name__ == "__main__":
    main()
