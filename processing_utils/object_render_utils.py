"""
Shared utilities for object gsplat rendering scripts.

Provides runner loading, intrinsics extraction, single-pose rendering,
pose math (orbit, turntable, offset), video saving, alpha compositing,
and wandb logging helpers.

Used by: render_object_train_set.py, render_and_paste_object.py, test_object_gsplat.py
"""

import os
import shutil
import subprocess
import tempfile
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

try:
    import imageio
except ImportError:
    imageio = None

from processing_utils.gsplat_path_utils import (configure_vendored_gsplat_paths,
                                                 vendored_checkout)

configure_vendored_gsplat_paths()

# ---------------------------------------------------------------------------
# Runner / intrinsics
# ---------------------------------------------------------------------------

def load_runner(ckpt_path, data_dir, result_dir):
    """Build Runner and load splat weights from checkpoint."""
    trainer_file = os.environ.get("GSPLAT_TRAINER_FILE")
    if trainer_file is None:
        _root = vendored_checkout("object-gsplat")
        if _root is None:
            raise ImportError(
                "object-gsplat not found beside this repo or under its third_party/. "
                "In a momasplat-release checkout: git submodule update --init --recursive")
        trainer_file = _root / "examples" / "simple_trainer.py"
    else:
        trainer_file = Path(trainer_file)

    spec = importlib.util.spec_from_file_location("codex_object_gsplat_simple_trainer", trainer_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load trainer module from {trainer_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    Runner = module.Runner
    Config = module.Config

    cfg = Config()
    cfg.ckpt = [ckpt_path]
    cfg.data_dir = data_dir
    cfg.result_dir = result_dir
    os.environ["WANDB_MODE"] = "disabled"
    runner = Runner(0, 0, 1, cfg)
    del os.environ["WANDB_MODE"]
    ckpts = [torch.load(f, map_location=runner.device, weights_only=True) for f in cfg.ckpt]
    for k in runner.splats:
        runner.splats[k].data = torch.cat([ckpt["splats"][k] for ckpt in ckpts])
    return runner, cfg


def get_intrinsics(runner):
    """Extract K [1,3,3], height, width from valset (first batch)."""
    loader = torch.utils.data.DataLoader(runner.valset, batch_size=1, shuffle=False, num_workers=1)
    for data in loader:
        K = data["K"].to(runner.device)
        height, width = data["image"].shape[1:3]
        return K, height, width


# ---------------------------------------------------------------------------
# Single-pose rendering
# ---------------------------------------------------------------------------

def render_single_pose_raw(runner, cfg, K, height, width, pose44_np):
    """Render one pose via rasterize_splats; return (obj_rgb_uint8, alpha_float) as numpy.

    obj_rgb: [H, W, 3] uint8 RGB
    alpha:   [H, W, 1] float32 in [0, 1]
    """
    c2w = torch.tensor(pose44_np[None], dtype=torch.float32, device=runner.device)
    with torch.no_grad():
        colors, alphas, _ = runner.rasterize_splats(
            camtoworlds=c2w,
            Ks=K,
            width=width,
            height=height,
            sh_degree=cfg.sh_degree,
            near_plane=cfg.near_plane,
            far_plane=cfg.far_plane,
            masks=None,
            render_mode="RGB+ED",
        )
    obj_rgb = (torch.clamp(colors[..., :3], 0.0, 1.0).squeeze(0).cpu().numpy() * 255).astype(np.uint8)
    alpha = alphas.squeeze(0).cpu().numpy()  # [H, W, 1]
    obj_depth = colors[0, :, :, 3].cpu().numpy()  # [H, W] float32 Expected Depth
    return obj_rgb, alpha, obj_depth


def render_single_pose(runner, cfg, K, height, width, pose44_np, white_bg):
    """Render one pose; return PIL RGB image composited on white or black background."""
    obj_rgb, alpha, _ = render_single_pose_raw(runner, cfg, K, height, width, pose44_np)
    bg = 255 if white_bg else 0
    rgb = (alpha * obj_rgb + (1.0 - alpha) * bg).astype(np.uint8)
    return Image.fromarray(rgb)


# ---------------------------------------------------------------------------
# Turntable rendering (rotate splats in place)
# ---------------------------------------------------------------------------

def rotmat_to_quat(R):
    """Convert 3x3 rotation matrix to quaternion [w, x, y, z]."""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = 0.5 / np.sqrt(tr + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return np.array([w, x, y, z])


def quat_multiply(q1, q2):
    """Hamilton product of two quaternions [w,x,y,z], batched over q2 (N,4)."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]
    return torch.stack([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], dim=-1)


def render_pose_rotated(runner, cfg, K, height, width, pose44_np, white_bg,
                        rotation_np, center_np):
    """Render with splats rotated around center. Camera stays fixed."""
    device = runner.device
    R_t = torch.tensor(rotation_np, dtype=torch.float32, device=device)
    center_t = torch.tensor(center_np, dtype=torch.float32, device=device)

    # Rotate splat positions
    orig_means = runner.splats["means"].data.clone()
    runner.splats["means"].data = center_t + (R_t @ (orig_means - center_t).T).T

    # Rotate splat orientations (quaternions)
    orig_quats = runner.splats["quats"].data.clone()
    q_rot = torch.tensor(rotmat_to_quat(rotation_np), dtype=torch.float32, device=device)
    runner.splats["quats"].data = quat_multiply(q_rot, orig_quats)

    result = render_single_pose(runner, cfg, K, height, width, pose44_np, white_bg)

    # Restore
    runner.splats["means"].data = orig_means
    runner.splats["quats"].data = orig_quats
    return result


# ---------------------------------------------------------------------------
# Scene geometry estimation from training poses
# ---------------------------------------------------------------------------

def compute_look_at_point(camtoworlds):
    """Compute the mean look-at point (least-squares intersection of forward rays).

    Args:
        camtoworlds: (N, 4, 4) cam-to-world matrices
    Returns:
        look_at: (3,) world-space point where all cameras are looking
    """
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for i in range(len(camtoworlds)):
        R = camtoworlds[i, :3, :3]
        t = camtoworlds[i, :3, 3]
        d = R[:, 2]  # forward direction
        d = d / np.linalg.norm(d)
        P = np.eye(3) - np.outer(d, d)  # projection onto plane perp to d
        A += P
        b += P @ t
    return np.linalg.solve(A, b)


def compute_orbit_axis(camtoworlds):
    """Compute the orbit axis as the normal to the best-fit plane of camera positions.

    Args:
        camtoworlds: (N, 4, 4) cam-to-world matrices
    Returns:
        axis: (3,) unit vector normal to the plane of camera motion
    """
    positions = camtoworlds[:, :3, 3]
    centroid = positions.mean(axis=0)
    _, _, Vt = np.linalg.svd(positions - centroid, full_matrices=False)
    axis = Vt[-1]  # smallest singular value -> normal to best-fit plane
    # Orient so that it has positive dot with avg camera up
    avg_up = -camtoworlds[:, :3, 1].mean(axis=0)
    if np.dot(axis, avg_up) < 0:
        axis = -axis
    return axis / np.linalg.norm(axis)


# ---------------------------------------------------------------------------
# Orbit / offset pose math
# ---------------------------------------------------------------------------

def rodrigues(axis, angle_rad):
    """Rotation matrix via Rodrigues formula."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    K = np.array([[       0, -axis[2],  axis[1]],
                  [ axis[2],        0, -axis[0]],
                  [-axis[1],  axis[0],        0]])
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def look_at_c2w(eye, at, up):
    """C2W rotation: camera at `eye` looking at `at` (OpenCV: X-right, Y-down, Z-forward).

    CRITICAL: uses cross(fwd, up) for correct OpenCV right-vector convention.
    """
    fwd = at - eye
    fwd = fwd / np.linalg.norm(fwd)
    up = up / np.linalg.norm(up)
    right = np.cross(fwd, up)
    right = right / np.linalg.norm(right)
    down = np.cross(fwd, right)
    down = down / np.linalg.norm(down)
    return np.stack([right, down, fwd], axis=1)


def orbit_poses(pose44, n_frames, look_at, orbit_axis, full_360=False, half_angle_deg=30.0):
    """Generate orbit cam-to-world poses around a fixed look-at point.

    The camera orbits around `look_at`, rotating around `orbit_axis`, always
    pointing back at `look_at`. The orbit radius is the actual distance from
    the camera to the look-at point.

    Returns:
        List of [3, 4] cam-to-world arrays
    """
    t_orig = pose44[:3, 3]
    cam_up = -pose44[:3, 1]

    if full_360:
        angles = np.linspace(0, 360, n_frames, endpoint=False)
    else:
        angles = half_angle_deg * np.sin(np.linspace(0, 2 * np.pi, n_frames, endpoint=False))

    poses = []
    for angle in angles:
        R_rot = rodrigues(orbit_axis, np.deg2rad(-angle))
        new_t = look_at + R_rot @ (t_orig - look_at)
        new_up = R_rot @ cam_up
        new_R = look_at_c2w(new_t, look_at, new_up)
        p = np.zeros((3, 4))
        p[:, :3] = new_R
        p[:, 3] = new_t
        poses.append(p)
    return poses


def turntable_poses(pose44, n_frames, look_at, orbit_axis, full_360=False, half_angle_deg=30.0):
    """Generate poses that rotate the object in-place while keeping the camera fixed.

    Instead of moving the camera, we compute equivalent c2w matrices that
    correspond to rotating all world points around `look_at` by R.

    Returns:
        List of [4, 4] cam-to-world arrays
    """
    if full_360:
        angles = np.linspace(0, 360, n_frames, endpoint=False)
    else:
        angles = half_angle_deg * np.sin(np.linspace(0, 2 * np.pi, n_frames, endpoint=False))

    w2c = np.linalg.inv(pose44)
    w2c_R = w2c[:3, :3]
    w2c_t = w2c[:3, 3]

    poses = []
    for angle in angles:
        R_rot = rodrigues(orbit_axis, np.deg2rad(-angle))
        new_w2c_R = w2c_R @ R_rot.T
        new_w2c_t = w2c_R @ (np.eye(3) - R_rot.T) @ look_at + w2c_t
        new_w2c = np.eye(4)
        new_w2c[:3, :3] = new_w2c_R
        new_w2c[:3, 3] = new_w2c_t
        poses.append(np.linalg.inv(new_w2c))
    return poses


def compute_canonical_orbit_frame(camtoworlds, radius_scale=1.0, radius_override=None,
                                  radius_percentile=75.0):
    """Derive a shared canonical orbit frame from a set of training poses.

    Returns a dict containing:
        look_at: (3,) orbit center
        orbit_axis: (3,) unit axis normal to camera plane
        radius: scalar orbit radius
        basis_u: (3,) unit equatorial basis vector
        basis_v: (3,) unit equatorial basis vector
    """
    look_at = compute_look_at_point(camtoworlds)
    orbit_axis = compute_orbit_axis(camtoworlds)

    positions = camtoworlds[:, :3, 3]
    rel = positions - look_at[None, :]
    rel_equator = rel - np.outer(rel @ orbit_axis, orbit_axis)
    equator_norms = np.linalg.norm(rel_equator, axis=1)

    valid = equator_norms > 1e-6
    if np.any(valid):
        basis_u = rel_equator[valid].mean(axis=0)
        if np.linalg.norm(basis_u) <= 1e-6:
            basis_u = rel_equator[np.argmax(equator_norms)]
    else:
        avg_forward = camtoworlds[:, :3, 2].mean(axis=0)
        basis_u = np.cross(orbit_axis, avg_forward)
        if np.linalg.norm(basis_u) <= 1e-6:
            basis_u = np.cross(orbit_axis, np.array([1.0, 0.0, 0.0]))
            if np.linalg.norm(basis_u) <= 1e-6:
                basis_u = np.cross(orbit_axis, np.array([0.0, 1.0, 0.0]))
    basis_u = basis_u / np.linalg.norm(basis_u)
    basis_v = np.cross(orbit_axis, basis_u)
    basis_v = basis_v / np.linalg.norm(basis_v)

    distances = np.linalg.norm(rel, axis=1)
    auto_radius = np.percentile(distances, radius_percentile) * radius_scale
    radius = float(radius_override) if radius_override is not None else float(auto_radius)

    return {
        "look_at": look_at,
        "orbit_axis": orbit_axis,
        "radius": radius,
        "basis_u": basis_u,
        "basis_v": basis_v,
    }


def canonical_orbit_ring_poses(look_at, orbit_axis, radius, basis_u, basis_v,
                               latitude_deg, n_frames):
    """Generate one full 360-degree orbit ring at a fixed latitude."""
    poses = []
    latitude_rad = np.deg2rad(latitude_deg)
    angles = np.linspace(0.0, 2.0 * np.pi, n_frames, endpoint=False)

    for angle in angles:
        equator_dir = np.cos(angle) * basis_u + np.sin(angle) * basis_v
        eye_dir = np.cos(latitude_rad) * equator_dir + np.sin(latitude_rad) * orbit_axis
        eye_dir = eye_dir / np.linalg.norm(eye_dir)
        eye = look_at + radius * eye_dir

        up_hint = orbit_axis
        if abs(np.dot(eye_dir, up_hint)) > 0.98:
            up_hint = basis_v
        new_R = look_at_c2w(eye, look_at, up_hint)

        p = np.zeros((3, 4))
        p[:, :3] = new_R
        p[:, 3] = eye
        poses.append(p)
    return poses


def canonical_turntable_poses(camtoworlds, latitudes_deg, frames_per_latitude,
                              radius_scale=1.0, radius_override=None,
                              radius_percentile=75.0, output_stem=None):
    """Build a concatenated canonical multi-latitude orbit sequence."""
    orbit_frame = compute_canonical_orbit_frame(
        camtoworlds,
        radius_scale=radius_scale,
        radius_override=radius_override,
        radius_percentile=radius_percentile,
    )

    poses = []
    for latitude_deg in latitudes_deg:
        poses.extend(canonical_orbit_ring_poses(
            orbit_frame["look_at"],
            orbit_frame["orbit_axis"],
            orbit_frame["radius"],
            orbit_frame["basis_u"],
            orbit_frame["basis_v"],
            latitude_deg,
            frames_per_latitude,
        ))

    if output_stem is None:
        lat_tokens = "_".join(
            f"lat{int(lat) if float(lat).is_integer() else str(lat).replace('.', 'p')}"
            for lat in latitudes_deg
        )
        output_stem = f"canonical_{lat_tokens}"

    return poses, output_stem, orbit_frame


def offset_poses(pose, n_frames, horiz_diameter, vert_diameter):
    """Translate camera along image right / up axes in a sinusoidal loop.

    pose: [3, 4] cam-to-world.  Returns list of [3, 4] arrays.
    """
    pose44 = np.eye(4)
    pose44[:3, :] = pose
    R_orig = pose44[:3, :3]
    t_orig = pose44[:3, 3]
    right = R_orig[:, 0]
    up    = -R_orig[:, 1]
    xs = 0.5 * horiz_diameter * np.sin(np.linspace(0, 2 * np.pi, n_frames, endpoint=False))
    ys = 0.5 * vert_diameter  * np.cos(np.linspace(0, 2 * np.pi, n_frames, endpoint=False))
    poses = []
    for dx, dy in zip(xs, ys):
        p = np.zeros((3, 4))
        p[:, :3] = R_orig
        p[:,  3] = t_orig + dx * right + dy * up
        poses.append(p)
    return poses


# ---------------------------------------------------------------------------
# Video / frame saving
# ---------------------------------------------------------------------------

def make_collage_frame(left_rgb, right_rgb, border=50, border_color=(200, 200, 200)):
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


def save_mp4_and_frames(frames_pil, out_dir, stem, suffix, save_frames, fps=5):
    """Write list of PIL Images to video and optionally save individual PNGs.

    Prefers ffmpeg WebM output for broad playback compatibility and falls back
    to H.264 MP4 if no supported WebM encoder is available.
    """
    out_path = os.path.join(out_dir, f"{stem}_{suffix}.webm")
    mp4_fallback_path = os.path.join(out_dir, f"{stem}_{suffix}.mp4")
    frames_dir = os.path.join(out_dir, f"{stem}_{suffix}_frames")

    if save_frames:
        os.makedirs(frames_dir, exist_ok=True)
        frame_paths = [os.path.join(frames_dir, f"{j:04d}.png") for j in range(len(frames_pil))]
        for frame, frame_path in zip(frames_pil, frame_paths):
            frame.save(frame_path)
        ffmpeg_frames_dir = frames_dir
    else:
        ffmpeg_frames_dir = tempfile.mkdtemp(prefix=f"{stem}_{suffix}_", dir=out_dir)
        frame_paths = [os.path.join(ffmpeg_frames_dir, f"{j:04d}.png") for j in range(len(frames_pil))]
        for frame, frame_path in zip(frames_pil, frame_paths):
            frame.save(frame_path)

    ffmpeg_path = shutil.which("ffmpeg")
    try:
        if ffmpeg_path is None:
            raise FileNotFoundError("ffmpeg not found")
        encoders = subprocess.run(
            [ffmpeg_path, "-hide_banner", "-encoders"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        # ★ PREFER H.264, NOT VP9 (2026-10-19). This used to try libvpx-vp9 FIRST. MEASURED on
        #   a 454-frame 1920x1080 pose: VP9 ran for over 15 minutes at ~345% CPU and was the
        #   slowest part of the whole generation -- for a video that is the SIM RENDER, not the
        #   generated demo (the demo is the composite in the h5). x264 encodes the same frames
        #   in seconds and plays everywhere. Set MOMASPLAT_VIDEO_CODEC=vp9 for the old order.
        encoder = None
        ext = ".webm"
        extra_args = ["-pix_fmt", "yuv420p", "-b:v", "0"]
        _prefer_vp9 = os.environ.get("MOMASPLAT_VIDEO_CODEC", "h264").lower() in ("vp9", "webm")
        _first = ("libvpx-vp9", "libvpx") if _prefer_vp9 else ("libx264", "libopenh264")
        _second = ("libx264", "libopenh264") if _prefer_vp9 else ("libvpx-vp9", "libvpx")
        _h264_args = ["-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart"]
        for candidate in _first:
            if candidate in encoders:
                encoder = candidate
                if not _prefer_vp9:
                    ext, extra_args = ".mp4", _h264_args
                break
        if encoder is None:
            for candidate in _second:
                if candidate in encoders:
                    encoder = candidate
                    if _prefer_vp9:
                        ext, extra_args = ".mp4", _h264_args
                    break
        if encoder is None:
            raise FileNotFoundError("no supported ffmpeg video encoder found")
        out_path = os.path.join(out_dir, f"{stem}_{suffix}{ext}")
        subprocess.run(
            [
                ffmpeg_path,
                "-y",
                "-framerate", str(fps),
                "-i", os.path.join(ffmpeg_frames_dir, "%04d.png"),
                "-c:v", encoder,
                *extra_args,
                out_path,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        # ★ LAST RESORT ONLY. cv2's "mp4v" fourcc produces a file that plays as a GREEN SCREEN
        #   in most players -- it once shipped 14 unusable videos. If you land here, fix ffmpeg
        #   rather than trusting the output, and re-encode before showing anyone.
        print("[object_render_utils] WARNING: ffmpeg failed; falling back to cv2 mp4v, which "
              "often plays as a GREEN SCREEN. Re-encode before using this file.")
        w, h = frames_pil[0].size
        writer = cv2.VideoWriter(mp4_fallback_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for frame in frames_pil:
            writer.write(np.array(frame)[:, :, ::-1])  # RGB -> BGR
        writer.release()
        out_path = mp4_fallback_path
    finally:
        if not save_frames and os.path.isdir(ffmpeg_frames_dir):
            shutil.rmtree(ffmpeg_frames_dir, ignore_errors=True)

    return out_path


# ---------------------------------------------------------------------------
# COLMAP pose helpers
# ---------------------------------------------------------------------------

def get_sorted_parser_poses(runner):
    """Return (image_paths, camtoworlds [N,4,4]) sorted by frame index.

    Sorts by the trailing integer in the filename stem (e.g. 'vid2_2_000030' -> 30).
    Falls back to lexicographic order if no trailing digits are found.
    """
    import re
    image_paths = runner.parser.image_paths
    camtoworlds = np.array(runner.parser.camtoworlds)  # (N, 4, 4)
    def _idx(p):
        stem = os.path.splitext(os.path.basename(p))[0]
        m = re.search(r"(\d+)$", stem)
        return int(m.group(1)) if m else -1
    frame_indices = np.array([_idx(p) for p in image_paths])
    if np.all(frame_indices == -1):
        order = np.argsort([os.path.basename(p) for p in image_paths])
    else:
        order = np.argsort(frame_indices)
    return [image_paths[i] for i in order], camtoworlds[order]


# ---------------------------------------------------------------------------
# Alpha compositing / background loading
# ---------------------------------------------------------------------------

def composite_frame(obj_rgb, alpha, bg_bgr, blend_alpha=1.0):
    """Alpha-composite object (RGB uint8) over background (BGR uint8), return merged BGR uint8.

    blend_alpha: global scale on the object's alpha (0.0 = invisible, 1.0 = full opacity).
    """
    h, w = obj_rgb.shape[:2]
    if bg_bgr.shape[:2] != (h, w):
        bh, bw = bg_bgr.shape[:2]
        y0 = (bh - h) // 2
        x0 = (bw - w) // 2
        bg_bgr = bg_bgr[y0:y0+h, x0:x0+w]
    obj_bgr = obj_rgb[:, :, ::-1].copy()
    effective_alpha = np.clip(alpha * blend_alpha, 0.0, 1.0)
    return (effective_alpha * obj_bgr + (1.0 - effective_alpha) * bg_bgr).astype(np.uint8)


def load_bg(background_dir, frame_idx, prefix=""):
    """Load background image by frame index; tries {prefix}{6-digit}.png then 5-digit."""
    bg_path = os.path.join(background_dir, f"{prefix}{frame_idx:06d}.png")
    if not os.path.exists(bg_path):
        bg_path = os.path.join(background_dir, f"{prefix}{frame_idx:05d}.png")
    return cv2.imread(bg_path)


# ---------------------------------------------------------------------------
# Wandb logging
# ---------------------------------------------------------------------------

def log_video_to_wandb(wandb_run, key, mp4_path, fps, downsample=4):
    """Read mp4, downsample frames by factor, log to wandb as a video."""
    if imageio is None:
        raise ImportError("imageio is required for log_video_to_wandb")
    import wandb
    reader = imageio.get_reader(mp4_path)
    frames = []
    for frame in reader:  # frame is RGB uint8 [H, W, 3]
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (w // downsample, h // downsample),
                           interpolation=cv2.INTER_AREA)
        frames.append(small)
    reader.close()
    arr = np.stack(frames)  # [T, H, W, 3] RGB
    arr = arr.transpose(0, 3, 1, 2)  # [T, 3, H, W] — wandb expects channels-first
    wandb_run.log({key: wandb.Video(arr, fps=fps, format="mp4")})
