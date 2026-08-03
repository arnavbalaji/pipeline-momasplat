"""
Composed Novel View Synthesis: scene + object rendered together at novel viewpoints.

For the first frame of each manipulation demo (where both scene and object poses are
available), this script generates orbit and offset NVS videos by:
  1. Re-rendering the scene at each novel camera pose (nerfbaselines)
  2. Deriving the corresponding object camera pose and rendering it (gsplat)
  3. Alpha-compositing the object onto the scene background

The orbit sweeps the camera around a focal point `radius` units along the forward axis
(identical to render_scene_train_set.py — horizontal scene orbit, not object-centric).
The offset translates the camera laterally (left/right + up/down).

Usage:
    CUDA_HOME=/lusr/cuda-12.1.1 PATH=/lusr/cuda-12.1.1/bin:$PATH \\
      /data/sateesh/miniconda3/bin/conda run -n gsplat_wg \\
      python test_composed_novel_view_synthesis.py \\
        --config configs/config_composed_nvs_example.yaml

    CLI args can override any config value, e.g.:
      python test_composed_novel_view_synthesis.py \\
        --config configs/config_composed_nvs_example.yaml \\
        --demo_names demo_0 demo_1 --orbit_angle 30
"""

import json
import os

import numpy as np
import torch
import wandb
from PIL import Image

from processing_utils.gsplat_path_utils import configure_vendored_gsplat_paths

configure_vendored_gsplat_paths()
from tqdm import tqdm
from nerfbaselines import load_checkpoint

from processing_utils.object_render_utils import (
    load_runner,
    get_intrinsics,
    offset_poses,
    log_video_to_wandb,
    save_mp4_and_frames,
)
from processing_utils.scene_render_utils import load_colmap_cameras
from processing_utils.compose_utils import compute_T_WO, derive_object_pose, render_composed_frame
from processing_utils.config_utils import load_composed_nvs_config


# ---------------------------------------------------------------------------
# Collage helper
# ---------------------------------------------------------------------------

def _make_collage_frame(left_rgb, right_rgb, border=50, border_color=(200, 200, 200)):
    """Place two RGB frames side-by-side with a vertical border strip, returns PIL Image."""
    left  = np.array(left_rgb)
    right = np.array(right_rgb)
    h = max(left.shape[0], right.shape[0])
    def _pad_h(img, target_h):
        if img.shape[0] == target_h:
            return img
        pad = np.full((target_h - img.shape[0], img.shape[1], 3), border_color, dtype=np.uint8)
        return np.vstack([img, pad])
    left  = _pad_h(left,  h)
    right = _pad_h(right, h)
    sep = np.full((h, border, 3), border_color, dtype=np.uint8)
    return Image.fromarray(np.hstack([left, sep, right]))


# ---------------------------------------------------------------------------
# Orbit pose generation (copied from render_scene_train_set.py)
# ---------------------------------------------------------------------------

_ORBIT_AXES = {
    "camera_up":    lambda R: -R[:, 1],
    "camera_right": lambda R:  R[:, 0],
    "camera_fwd":   lambda R:  R[:, 2],
    "world_x": lambda R: np.array([1., 0., 0.]),
    "world_y": lambda R: np.array([0., 1., 0.]),
    "world_z": lambda R: np.array([0., 0., 1.]),
}


def _orbit_poses(pose, n_frames, radius, half_angle_deg, orbit_axis="camera_up"):
    """Generate orbit cam-to-world poses sweeping ±half_angle_deg around a configurable axis.

    The camera pivots about a focal point `radius` units along its forward axis,
    always looking back at the focal point (look-at orbit → visible parallax).
    Identical to render_scene_train_set.py orbit logic.

    Args:
        pose: [3, 4] cam-to-world matrix
        n_frames: number of poses to generate
        radius: distance from camera to focal point (half the orbit diameter)
        half_angle_deg: sweep extent in degrees on each side
        orbit_axis: one of camera_up / camera_right / camera_fwd / world_x / world_y / world_z

    Returns:
        List of [3, 4] cam-to-world arrays
    """
    pose44 = np.eye(4)
    pose44[:3, :] = pose

    R_orig = pose44[:3, :3]
    t_orig = pose44[:3, 3]
    forward = R_orig[:, 2]

    axis_fn = _ORBIT_AXES.get(orbit_axis)
    if axis_fn is None:
        raise ValueError(f"Unknown orbit_axis '{orbit_axis}'. Choose from: {list(_ORBIT_AXES)}")
    rot_axis = axis_fn(R_orig)
    rot_axis = rot_axis / np.linalg.norm(rot_axis)

    focal = t_orig + radius * forward

    def _rodrigues(axis, angle_rad):
        c, s = np.cos(angle_rad), np.sin(angle_rad)
        K = np.array([[       0, -axis[2],  axis[1]],
                      [ axis[2],        0, -axis[0]],
                      [-axis[1],  axis[0],        0]])
        return np.eye(3) + s * K + (1 - c) * (K @ K)

    # Sine sweep: 0 → +half → 0 → -half → 0 (one full cycle, loops cleanly as GIF)
    # At angle=0, R_rot=I so new_R=R_orig and new_t=t_orig — orbit passes through reference pose.
    angles = half_angle_deg * np.sin(np.linspace(0, 2 * np.pi, n_frames, endpoint=False))
    poses = []
    for angle in angles:
        R_rot = _rodrigues(rot_axis, np.deg2rad(angle))
        new_R = R_rot @ R_orig                      # rotate camera frame directly
        new_t = focal + R_rot @ (t_orig - focal)    # translate along orbital arc
        p = np.zeros((3, 4))
        p[:, :3] = new_R
        p[:,  3] = new_t
        poses.append(p)
    return poses


# ---------------------------------------------------------------------------
# Per-demo NVS rendering
# ---------------------------------------------------------------------------

def process_demo(demo_name, T_WC, T_OC,
                 scene_method, scene_cam,
                 runner, cfg, K, obj_h, obj_w,
                 orbit_out, offset_out, collage_out,
                 scene_out, object_out,
                 orbit_frames, orbit_angle, orbit_axis, orbit_radius,
                 offset_frames, offset_horiz, offset_vert,
                 fps, save_frames, wandb_run, obj_alpha_scale=1.0):
    """Generate orbit and offset NVS videos for one demo's first frame."""

    T_WO = compute_T_WO(T_WC, T_OC)
   

    print(f"  [INFO] orbit_radius = {orbit_radius:.3f}", flush=True)

    orbit_frames_pil  = []
    offset_frames_pil = []
    orbit_scene_pil   = []
    orbit_object_pil  = []
    offset_scene_pil  = []
    offset_object_pil = []

    # --- Orbit ---
    if orbit_frames > 0:
        nvs_poses = _orbit_poses(T_WC[:3, :], orbit_frames, orbit_radius, orbit_angle, orbit_axis)
        for pose34 in tqdm(nvs_poses, desc=f"  orbit {demo_name}", leave=False):
            merged_bgr, scene_bgr, obj_rgb, alpha = render_composed_frame(
                scene_method, scene_cam, pose34,
                runner, cfg, K, obj_h, obj_w, T_WO,
                return_intermediates=True, obj_alpha_scale=obj_alpha_scale)
            orbit_frames_pil.append(Image.fromarray(merged_bgr[:, :, ::-1]))  # BGR→RGB
            orbit_scene_pil.append(Image.fromarray(scene_bgr[:, :, ::-1]))    # BGR→RGB
            orbit_object_pil.append(Image.fromarray(obj_rgb))                  # already RGB

        mp4_path = save_mp4_and_frames(orbit_frames_pil, orbit_out, demo_name, "orbit", save_frames, fps)
        print(f"  [INFO] Saved {mp4_path}", flush=True)
        save_mp4_and_frames(orbit_scene_pil, scene_out, demo_name, "orbit_scene", save_frames, fps)
        save_mp4_and_frames(orbit_object_pil, object_out, demo_name, "orbit_object", save_frames, fps)
        if wandb_run is not None:
            log_video_to_wandb(wandb_run, f"orbit/{demo_name}", mp4_path, fps)

    # --- Offset ---
    if offset_frames > 0:
        nvs_poses = offset_poses(T_WC[:3, :], offset_frames, offset_horiz, offset_vert)
        for pose34 in tqdm(nvs_poses, desc=f"  offset {demo_name}", leave=False):
            merged_bgr, scene_bgr, obj_rgb, alpha = render_composed_frame(
                scene_method, scene_cam, pose34,
                runner, cfg, K, obj_h, obj_w, T_WO,
                return_intermediates=True, obj_alpha_scale=obj_alpha_scale)
            offset_frames_pil.append(Image.fromarray(merged_bgr[:, :, ::-1]))  # BGR→RGB
            offset_scene_pil.append(Image.fromarray(scene_bgr[:, :, ::-1]))    # BGR→RGB
            offset_object_pil.append(Image.fromarray(obj_rgb))                  # already RGB

        mp4_path = save_mp4_and_frames(offset_frames_pil, offset_out, demo_name, "offset", save_frames, fps)
        print(f"  [INFO] Saved {mp4_path}", flush=True)
        save_mp4_and_frames(offset_scene_pil, scene_out, demo_name, "offset_scene", save_frames, fps)
        save_mp4_and_frames(offset_object_pil, object_out, demo_name, "offset_object", save_frames, fps)
        if wandb_run is not None:
            log_video_to_wandb(wandb_run, f"offset/{demo_name}", mp4_path, fps)

    # --- Collage (orbit | offset side-by-side) ---
    if collage_out is not None and orbit_frames_pil and offset_frames_pil:
        n = min(len(orbit_frames_pil), len(offset_frames_pil))
        collage_frames = [
            _make_collage_frame(orbit_frames_pil[i], offset_frames_pil[i])
            for i in range(n)
        ]
        mp4_path = save_mp4_and_frames(collage_frames, collage_out, demo_name, "collage", save_frames, fps)
        print(f"  [INFO] Saved {mp4_path}", flush=True)
        if wandb_run is not None:
            log_video_to_wandb(wandb_run, f"collage/{demo_name}", mp4_path, fps)


# ---------------------------------------------------------------------------
# Reconstruction: render at real training poses
# ---------------------------------------------------------------------------

def process_demo_reconstruction(demo_name, frame_start, frame_end,
                                scene_cam_by_name,
                                object_image_names, object_c2w,
                                scene_method,
                                runner, cfg, K, obj_h, obj_w,
                                recon_out, scene_out, object_out,
                                sample_rate, fps, save_frames, wandb_run, log_wandb,
                                scene_pose_by_name=None):
    """Render composed frames at real demo poses (sampled every sample_rate frames).

    scene_cam_by_name: dict mapping frame basename (e.g. '000123.png') to COLMAP camera objects.
    scene_pose_by_name: optional dict frame_name -> 4x4 c2w from interpolated scene_poses npz;
        used as a fallback for frames not in scene_cam_by_name (typically man-phase frames
        that the scene COLMAP step never registered).
    """
    # Template camera for intrinsics/image_size/model when we render via interpolated pose.
    template_scene_cam = next(iter(scene_cam_by_name.values())) if scene_cam_by_name else None
    frames_pil = []
    scene_pil  = []
    object_pil = []
    for frame_idx in tqdm(range(frame_start, frame_end, sample_rate),
                          desc=f"  recon {demo_name}", leave=False):
        frame_name = f"{frame_idx:06d}.png"
        scene_cam  = scene_cam_by_name.get(frame_name)
        obj_matches = np.where(object_image_names == frame_name)[0]
        if len(obj_matches) == 0:
            continue
        if scene_cam is not None:
            T_WC = np.eye(4)
            T_WC[:3, :] = scene_cam.poses  # 3x4 c2w from COLMAP
        elif scene_pose_by_name and frame_name in scene_pose_by_name and template_scene_cam is not None:
            T_WC = scene_pose_by_name[frame_name]
            if T_WC.shape == (3, 4):
                T_WC = np.vstack([T_WC, [0., 0., 0., 1.]])
            scene_cam = template_scene_cam  # template provides intrinsics/image_size/model
        else:
            continue
        T_OC = object_c2w[obj_matches[0]].astype(np.float64)
        T_WO = compute_T_WO(T_WC, T_OC)
        merged_bgr, scene_bgr, obj_rgb, alpha = render_composed_frame(
            scene_method, scene_cam, T_WC[:3, :],
            runner, cfg, K, obj_h, obj_w, T_WO,
            return_intermediates=True)
        frames_pil.append(Image.fromarray(merged_bgr[:, :, ::-1]))  # BGR→RGB
        scene_pil.append(Image.fromarray(scene_bgr[:, :, ::-1]))    # BGR→RGB
        object_pil.append(Image.fromarray(obj_rgb))                   # already RGB

    if not frames_pil:
        print(f"  [WARN] {demo_name}: no frames with both poses found, skipping.", flush=True)
        return

    mp4_path = save_mp4_and_frames(frames_pil, recon_out, demo_name, "recon", save_frames, fps)
    print(f"  [INFO] Saved {mp4_path}", flush=True)
    save_mp4_and_frames(scene_pil, scene_out, demo_name, "recon_scene", save_frames, fps)
    save_mp4_and_frames(object_pil, object_out, demo_name, "recon_object", save_frames, fps)
    if wandb_run is not None and log_wandb:
        log_video_to_wandb(wandb_run, f"reconstruction/{demo_name}", mp4_path, fps)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    cfg = load_composed_nvs_config()

    os.makedirs(cfg["out_dir"], exist_ok=True)
    orbit_out   = os.path.join(cfg["out_dir"], "orbit_gifs")
    offset_out  = os.path.join(cfg["out_dir"], "offset_gifs")
    recon_out   = os.path.join(cfg["out_dir"], "reconstruction_videos")
    scene_out   = os.path.join(cfg["out_dir"], "scene_frames")
    object_out  = os.path.join(cfg["out_dir"], "object_frames")
    collage_out = None if cfg["no_collage"] else os.path.join(cfg["out_dir"], "collages")
    if cfg["orbit_frames"] > 0:
        os.makedirs(orbit_out, exist_ok=True)
    if cfg["offset_frames"] > 0:
        os.makedirs(offset_out, exist_ok=True)
    if cfg["reconstruction"]:
        os.makedirs(recon_out, exist_ok=True)
    if collage_out and cfg["orbit_frames"] > 0 and cfg["offset_frames"] > 0:
        os.makedirs(collage_out, exist_ok=True)
    os.makedirs(scene_out, exist_ok=True)
    os.makedirs(object_out, exist_ok=True)

    print("[INFO] Config:", flush=True)
    for k, v in sorted(cfg.items()):
        print(f"  {k}: {v}", flush=True)

    # --- Load object poses NPZ ---
    print("[STEP] Loading object pose NPZ...", flush=True)
    object_npz = np.load(cfg["object_poses"], allow_pickle=True)
    object_image_names = object_npz["image_names"]  # (M,) str
    object_c2w = object_npz["camtoworld"]            # (M, 4, 4)

    # --- Load start/stop JSON ---
    print("[STEP] Loading start/stop JSON...", flush=True)
    with open(cfg["start_stop_json"], "r") as f:
        start_stop = json.load(f)

    demo_names = cfg["demo_names"] if cfg["demo_names"] else list(start_stop.keys())

    # --- Load object runner ---
    print("[STEP] Loading object gsplat runner...", flush=True)
    runner, obj_cfg = load_runner(cfg["object_ckpt"], cfg["object_data_dir"], cfg["out_dir"])
    K, obj_h, obj_w = get_intrinsics(runner)
    print(f"[INFO] Object render size: {obj_w}x{obj_h}", flush=True)

    # --- Load scene dataset: build frame-name → camera lookup (identical to scene script) ---
    print("[STEP] Loading scene COLMAP cameras...", flush=True)
    scene_dataset = load_colmap_cameras(cfg["scene_colmap_dir"], images_dir=cfg["scene_images_dir"])
    scene_cam_by_name = {
        os.path.basename(p): cam
        for p, cam in zip(scene_dataset["image_paths"], scene_dataset["cameras"])
    }
    print(f"[INFO] Loaded {len(scene_cam_by_name)} scene cameras from COLMAP.", flush=True)

    # Optionally augment with interpolated scene poses (covers man-phase frames
    # that scene COLMAP didn't register). Builds synthetic Camera objects
    # using the first COLMAP cam as a template for intrinsics/image_size/model;
    # the per-frame pose is taken from the npz.
    scene_pose_by_name = {}
    scene_poses_path = cfg.get("scene_poses")
    if scene_poses_path and os.path.exists(scene_poses_path):
        spd = np.load(scene_poses_path, allow_pickle=True)
        for n, p in zip(spd["image_names"], spd["camtoworld"]):
            scene_pose_by_name[str(n)] = np.asarray(p, dtype=np.float64)
        print(f"[INFO] Loaded {len(scene_pose_by_name)} interpolated scene poses from {scene_poses_path}.", flush=True)

    # Build sorted frame-number array for nearest-neighbor lookup
    _colmap_frame_nums = sorted(
        int(n.replace(".png", "")) for n in scene_cam_by_name
    )
    _colmap_frame_nums = np.array(_colmap_frame_nums)

    def _nearest_colmap_frame(target_frame, max_delta=50):
        """Return nearest COLMAP frame name within max_delta, or None."""
        idx = np.argmin(np.abs(_colmap_frame_nums - target_frame))
        nearest = int(_colmap_frame_nums[idx])
        if abs(nearest - target_frame) <= max_delta:
            return f"{nearest:06d}.png"
        return None

    # --- Load scene nerfbaselines checkpoint ---
    print("[STEP] Loading scene nerfbaselines checkpoint...", flush=True)

    # --- Init wandb ---
    wandb_run = None
    if cfg["wandb_project"]:
        run_name = cfg["wandb_run_name"] or os.path.basename(cfg["out_dir"])
        wandb_run = wandb.init(project=cfg["wandb_project"], name=run_name, config=cfg)
        print(f"[INFO] wandb run: {wandb_run.url}", flush=True)

    with load_checkpoint(cfg["scene_checkpoint"], backend="python") as (scene_method, _):
        print("[INFO] Scene method loaded.", flush=True)

        n_processed = 0
        n_skipped   = 0

        for demo_name in tqdm(demo_names, desc="Demos"):
            if demo_name not in start_stop:
                print(f"[WARN] {demo_name} not in start_stop_json, skipping.", flush=True)
                n_skipped += 1
                continue

            man_start = int(start_stop[demo_name][0])
            nav_end = int(start_stop[demo_name][2])
            end_exclusive = int(start_stop[demo_name][3])
            obj_anchor_overrides = cfg.get("object_anchor_frame_per_demo") or {}
            obj_anchor_frame = obj_anchor_overrides.get(demo_name, man_start)
            frame_name_object = f"{int(obj_anchor_frame):06d}.png"
            frame_name_scene = f"{nav_end:06d}.png"

            # --- NVS (orbit / offset): scene camera from COLMAP, object pose from NPZ ---
            do_nvs = cfg["orbit_frames"] > 0 or cfg["offset_frames"] > 0
            if do_nvs:

                scene_cam_nvs = scene_cam_by_name.get(frame_name_scene)
                if scene_cam_nvs is None:
                    # Nearest-neighbor fallback
                    nn_name = _nearest_colmap_frame(nav_end)
                    if nn_name is not None:
                        scene_cam_nvs = scene_cam_by_name[nn_name]
                        print(f"[INFO] {demo_name}: exact frame {frame_name_scene} not in COLMAP, using nearest {nn_name}.", flush=True)
                obj_matches   = np.where(object_image_names == frame_name_object)[0]
                if scene_cam_nvs is None:
                    print(f"[WARN] {demo_name}: frame {frame_name_scene} not in scene COLMAP (no neighbour within 50), skipping NVS.", flush=True)
                    do_nvs = False
                elif len(obj_matches) == 0:
                    print(f"[WARN] {demo_name}: frame {frame_name_object} not in object_poses, skipping NVS.", flush=True)
                    do_nvs = False
                else:
                    T_WC = np.eye(4)
                    T_WC[:3, :] = scene_cam_nvs.poses          # 3x4 c2w from COLMAP
                    T_OC = object_c2w[obj_matches[0]].astype(np.float64)

            if do_nvs:
                print(f"[INFO] NVS {demo_name} (frame {frame_name_scene})...", flush=True)
                process_demo(
                    demo_name, T_WC, T_OC,
                    scene_method, scene_cam_nvs,
                    runner, obj_cfg, K, obj_h, obj_w,
                    orbit_out, offset_out, collage_out,
                    scene_out, object_out,
                    cfg["orbit_frames"], cfg["orbit_angle"], cfg["orbit_axis"], cfg["orbit_radius"],
                    cfg["offset_frames"], cfg["offset_horiz"], cfg["offset_vert"],
                    cfg["fps"], cfg["save_frames"], wandb_run,
                    obj_alpha_scale=cfg.get("obj_alpha_scale", 1.0),
                )

            if cfg["reconstruction"]:
                print(f"[INFO] Recon {demo_name} (frames {man_start}–{end_exclusive}, step {cfg['recon_sample_rate']})...", flush=True)
                process_demo_reconstruction(
                    demo_name, man_start, end_exclusive,
                    scene_cam_by_name,
                    object_image_names, object_c2w,
                    scene_method,
                    runner, obj_cfg, K, obj_h, obj_w,
                    recon_out, scene_out, object_out,
                    cfg["recon_sample_rate"],
                    cfg["fps"], cfg["save_frames"], wandb_run, cfg["log_wandb"],
                    scene_pose_by_name=scene_pose_by_name,
                )

            if not do_nvs and not cfg["reconstruction"]:
                n_skipped += 1
            else:
                n_processed += 1

    if wandb_run is not None:
        wandb.finish()

    print(f"[DONE] Processed {n_processed} demos, skipped {n_skipped}.", flush=True)


if __name__ == "__main__":
    main()
