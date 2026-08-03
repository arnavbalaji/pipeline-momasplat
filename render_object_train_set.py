"""
Render a trained object gsplat to check reconstruction quality and novel view synthesis.

Analogous to render_scene_train_set.py but for object gsplat checkpoints (gsplat_wg env).

Outputs:
  train_renders/   — re-renders of training views (optionally GT side-by-side)
  orbit_gifs/      — orbit sweep videos per training camera
  offset_gifs/     — lateral offset sweep videos per training camera
  collages/        — orbit + offset side-by-side videos per training camera

Usage:
    CUDA_HOME=/lusr/cuda-12.1.1 PATH=/lusr/cuda-12.1.1/bin:$PATH \\
      /data/sateesh/miniconda3/bin/conda run -n gsplat_wg \\
      python render_object_train_set.py \\
        --ckpt /path/to/ckpt_29999_rank0.pt \\
        --data_dir /path/to/filtered_obj_0_all_0.9 \\
        --out_dir /path/to/output \\
        --orbit_frames 30 --orbit_radius 1.0 \\
        --offset_frames 30 --offset_horiz 0.5 \\
        --show_gt --white_bg --fps 5
"""

import argparse
import os

import numpy as np
from tqdm import tqdm

from processing_utils.gsplat_path_utils import configure_vendored_gsplat_paths

configure_vendored_gsplat_paths()

from processing_utils.object_render_utils import (
    load_runner,
    get_intrinsics,
    render_single_pose as _render_pose,
    render_pose_rotated as _render_pose_rotated,
    compute_look_at_point as _compute_look_at_point,
    compute_orbit_axis as _compute_orbit_axis,
    rodrigues as _rodrigues,
    orbit_poses as _orbit_poses,
    offset_poses as _offset_poses,
    make_collage_frame as _make_collage_frame,
    save_mp4_and_frames as _save_mp4_and_frames,
    get_sorted_parser_poses as _get_sorted_parser_poses,
    canonical_turntable_poses as _canonical_turntable_poses,
)


# ---------------------------------------------------------------------------
# Training-set re-render
# ---------------------------------------------------------------------------

def render_train_set(runner, cfg, K, height, width, out_dir,
                     sampling_rate=1, white_bg=True):
    """Re-render training poses and save as PNGs."""
    image_paths, camtoworlds = _get_sorted_parser_poses(runner)
    image_paths = image_paths[::sampling_rate]
    camtoworlds = camtoworlds[::sampling_rate]

    for i, img_path in enumerate(tqdm(image_paths, desc="Train set")):
        stem = os.path.splitext(os.path.basename(img_path))[0]
        rendered_pil = _render_pose(runner, cfg, K, height, width, camtoworlds[i], white_bg)
        rendered_pil.save(os.path.join(out_dir, f"{stem}.png"))


# ---------------------------------------------------------------------------
# Orbit / offset / collage sweeps
# ---------------------------------------------------------------------------

def render_orbit_views(runner, cfg, K, height, width, out_dir,
                       n_frames=30, half_angle_deg=30.0, full_360=False,
                       turntable=False,
                       n_cameras=100, first_n=0,
                       sampling_rate=1, save_frames=False, white_bg=True, fps=5):
    """Render orbit sweep videos for each selected training camera.

    The orbit center (look-at point) and orbit axis are auto-computed from ALL
    training poses, so the camera correctly orbits around the object.

    If turntable=True, the camera stays fixed and the splats are rotated
    in-place around their center of mass — no apparent translation.
    """
    image_paths, all_c2w = _get_sorted_parser_poses(runner)

    # Compute scene geometry from ALL training poses
    look_at = _compute_look_at_point(all_c2w)
    orbit_axis = _compute_orbit_axis(all_c2w)
    mode_str = "Turntable" if turntable else "Orbit"

    # For turntable, use splat center of mass (more accurate than ray intersection)
    if turntable:
        splat_center = runner.splats["means"].data.mean(dim=0).cpu().numpy()
        print(f"[{mode_str}] splat center: [{splat_center[0]:.3f}, {splat_center[1]:.3f}, {splat_center[2]:.3f}]", flush=True)
    else:
        print(f"[{mode_str}] look-at: [{look_at[0]:.3f}, {look_at[1]:.3f}, {look_at[2]:.3f}]", flush=True)
    print(f"[{mode_str}] orbit axis: [{orbit_axis[0]:.3f}, {orbit_axis[1]:.3f}, {orbit_axis[2]:.3f}]", flush=True)

    # Select subset of cameras to render
    if first_n > 0:
        image_paths = image_paths[:first_n]
        all_c2w = all_c2w[:first_n]
    elif n_cameras > 0:
        image_paths = image_paths[-n_cameras:]
        all_c2w = all_c2w[-n_cameras:]
    image_paths = image_paths[::sampling_rate]
    all_c2w = all_c2w[::sampling_rate]

    suffix = "turntable" if turntable else "orbit"

    if turntable:
        # Generate rotation angles
        if full_360:
            angles = np.linspace(0, 360, n_frames, endpoint=False)
        else:
            angles = half_angle_deg * np.sin(np.linspace(0, 2 * np.pi, n_frames, endpoint=False))

        for i, img_path in enumerate(tqdm(image_paths, desc=mode_str)):
            stem = os.path.splitext(os.path.basename(img_path))[0]
            frames_pil = []
            for angle in angles:
                R_rot = _rodrigues(orbit_axis, np.deg2rad(-angle))
                frames_pil.append(_render_pose_rotated(
                    runner, cfg, K, height, width, all_c2w[i], white_bg,
                    R_rot, splat_center))
            _save_mp4_and_frames(frames_pil, out_dir, stem, suffix, save_frames, fps)
    else:
        for i, img_path in enumerate(tqdm(image_paths, desc=mode_str)):
            stem = os.path.splitext(os.path.basename(img_path))[0]
            frames_pil = []
            for orbit_pose in _orbit_poses(all_c2w[i], n_frames, look_at, orbit_axis, full_360, half_angle_deg):
                pose44 = np.eye(4)
                pose44[:3, :] = orbit_pose
                frames_pil.append(_render_pose(runner, cfg, K, height, width, pose44, white_bg))
            _save_mp4_and_frames(frames_pil, out_dir, stem, suffix, save_frames, fps)


def render_offset_views(runner, cfg, K, height, width, out_dir,
                        n_frames=30, horiz_diameter=0.5, vert_diameter=0.5,
                        n_cameras=100, first_n=0, sampling_rate=1, save_frames=False, white_bg=True, fps=5):
    """Render lateral offset sweep videos for each selected training camera."""
    image_paths, camtoworlds = _get_sorted_parser_poses(runner)
    if first_n > 0:
        image_paths = image_paths[:first_n]
        camtoworlds = camtoworlds[:first_n]
    elif n_cameras > 0:
        image_paths = image_paths[-n_cameras:]
        camtoworlds = camtoworlds[-n_cameras:]
    image_paths = image_paths[::sampling_rate]
    camtoworlds = camtoworlds[::sampling_rate]

    for i, img_path in enumerate(tqdm(image_paths, desc="Offset")):
        stem = os.path.splitext(os.path.basename(img_path))[0]
        pose34 = camtoworlds[i, :3, :]
        frames_pil = []
        for op in _offset_poses(pose34, n_frames, horiz_diameter, vert_diameter):
            pose44 = np.eye(4)
            pose44[:3, :] = op
            frames_pil.append(_render_pose(runner, cfg, K, height, width, pose44, white_bg))
        _save_mp4_and_frames(frames_pil, out_dir, stem, "offset", save_frames, fps)


def render_collage_views(runner, cfg, K, height, width, out_dir,
                         n_frames=30, half_angle_deg=30.0, full_360=False,
                         turntable=False,
                         horiz_diameter=0.5, vert_diameter=0.5,
                         n_cameras=100, first_n=0, sampling_rate=1, save_frames=False, white_bg=True, fps=5):
    """Render orbit/turntable + offset side-by-side collage videos per training camera."""
    image_paths, all_c2w = _get_sorted_parser_poses(runner)

    look_at = _compute_look_at_point(all_c2w)
    orbit_axis = _compute_orbit_axis(all_c2w)

    if turntable:
        splat_center = runner.splats["means"].data.mean(dim=0).cpu().numpy()
        if full_360:
            angles = np.linspace(0, 360, n_frames, endpoint=False)
        else:
            angles = half_angle_deg * np.sin(np.linspace(0, 2 * np.pi, n_frames, endpoint=False))

    if first_n > 0:
        image_paths = image_paths[:first_n]
        all_c2w = all_c2w[:first_n]
    elif n_cameras > 0:
        image_paths = image_paths[-n_cameras:]
        all_c2w = all_c2w[-n_cameras:]
    image_paths = image_paths[::sampling_rate]
    all_c2w = all_c2w[::sampling_rate]

    for i, img_path in enumerate(tqdm(image_paths, desc="Collage")):
        stem = os.path.splitext(os.path.basename(img_path))[0]
        pose34 = all_c2w[i, :3, :]
        off_poses = _offset_poses(pose34, n_frames, horiz_diameter, vert_diameter)
        frames_pil = []

        if turntable:
            for angle, fp in zip(angles, off_poses):
                R_rot = _rodrigues(orbit_axis, np.deg2rad(-angle))
                rot_pil = _render_pose_rotated(
                    runner, cfg, K, height, width, all_c2w[i], white_bg,
                    R_rot, splat_center)
                p44_f = np.eye(4); p44_f[:3, :] = fp
                offset_pil = _render_pose(runner, cfg, K, height, width, p44_f, white_bg)
                frames_pil.append(_make_collage_frame(rot_pil, offset_pil))
        else:
            orb_poses = _orbit_poses(all_c2w[i], n_frames, look_at, orbit_axis, full_360, half_angle_deg)
            for op, fp in zip(orb_poses, off_poses):
                p44_o = np.eye(4); p44_o[:3, :] = op
                p44_f = np.eye(4); p44_f[:3, :] = fp
                orbit_pil  = _render_pose(runner, cfg, K, height, width, p44_o, white_bg)
                offset_pil = _render_pose(runner, cfg, K, height, width, p44_f, white_bg)
                frames_pil.append(_make_collage_frame(orbit_pil, offset_pil))

        _save_mp4_and_frames(frames_pil, out_dir, stem, "collage", save_frames, fps)


def render_canonical_turntable(runner, cfg, K, height, width, out_dir,
                               latitudes_deg, frames_per_latitude,
                               output_stem=None, radius_scale=1.0, radius_override=None,
                               save_frames=False, white_bg=True, fps=5):
    """Render one canonical multi-latitude orbit video for the whole checkpoint."""
    _, camtoworlds = _get_sorted_parser_poses(runner)
    poses, stem, orbit_frame = _canonical_turntable_poses(
        camtoworlds,
        latitudes_deg=latitudes_deg,
        frames_per_latitude=frames_per_latitude,
        radius_scale=radius_scale,
        radius_override=radius_override,
        output_stem=output_stem,
    )

    print(
        "[Canonical] "
        f"look-at=[{orbit_frame['look_at'][0]:.3f}, {orbit_frame['look_at'][1]:.3f}, {orbit_frame['look_at'][2]:.3f}] "
        f"axis=[{orbit_frame['orbit_axis'][0]:.3f}, {orbit_frame['orbit_axis'][1]:.3f}, {orbit_frame['orbit_axis'][2]:.3f}] "
        f"radius={orbit_frame['radius']:.3f} "
        f"latitudes={latitudes_deg}",
        flush=True,
    )

    frames_pil = []
    for pose34 in tqdm(poses, desc="Canonical turntable"):
        pose44 = np.eye(4)
        pose44[:3, :] = pose34
        frames_pil.append(_render_pose(runner, cfg, K, height, width, pose44, white_bg))

    return _save_mp4_and_frames(frames_pil, out_dir, stem, "turntable", save_frames, fps)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    print(f"[INFO] ckpt:       {args.ckpt}", flush=True)
    print(f"[INFO] data_dir:   {args.data_dir}", flush=True)
    print(f"[INFO] out_dir:    {args.out_dir}", flush=True)
    print(f"[INFO] white_bg:   {args.white_bg}", flush=True)
    print(f"[INFO] skip_train: {args.skip_train}", flush=True)
    print(f"[INFO] orbit:      {args.orbit_frames} frames, 360={args.orbit_360}, angle={args.orbit_angle}, turntable={args.turntable}", flush=True)
    print(f"[INFO] offset:     {args.offset_frames} frames, horiz={args.offset_horiz}, vert={args.offset_vert}", flush=True)
    print(f"[INFO] cameras:    last_n={args.last_n}, first_n={args.first_n}, sampling={args.sampling_rate}", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    print("[STEP] Loading runner and checkpoint...", flush=True)
    runner, cfg = load_runner(args.ckpt, args.data_dir, args.out_dir)
    K, height, width = get_intrinsics(runner)
    print(f"[STEP] Model loaded. Image size: {width}x{height}", flush=True)
    white_bg = args.white_bg

    if args.canonical_turntable:
        turntable_out = os.path.join(args.out_dir, args.output_subdir)
        os.makedirs(turntable_out, exist_ok=True)
        print(f"[STEP] Rendering canonical turntable to {turntable_out}", flush=True)
        mp4_path = render_canonical_turntable(
            runner, cfg, K, height, width, turntable_out,
            latitudes_deg=args.latitudes_deg,
            frames_per_latitude=args.frames_per_latitude,
            output_stem=args.output_stem,
            radius_scale=args.radius_scale,
            radius_override=args.radius_override,
            save_frames=args.save_frames,
            white_bg=white_bg,
            fps=args.fps,
        )
        print(f"[DONE] Canonical turntable saved to {mp4_path}", flush=True)
        return

    train_out   = os.path.join(args.out_dir, "train_renders")
    orbit_out   = os.path.join(args.out_dir, "orbit_gifs")
    offset_out  = os.path.join(args.out_dir, "offset_gifs")
    collage_out = os.path.join(args.out_dir, "collages") if not args.no_collage else None

    if not args.skip_train:
        os.makedirs(train_out, exist_ok=True)
        print(f"[STEP] Rendering training set to {train_out}", flush=True)
        render_train_set(runner, cfg, K, height, width, train_out,
                         sampling_rate=args.sampling_rate,
                         white_bg=white_bg)
        print("[STEP] Training set rendering complete.", flush=True)

    if args.orbit_frames > 0:
        os.makedirs(orbit_out, exist_ok=True)
        mode_label = "turntable" if args.turntable else "orbit"
        print(f"[STEP] Rendering {mode_label} videos to {orbit_out}", flush=True)
        render_orbit_views(
            runner, cfg, K, height, width, orbit_out,
            n_frames=args.orbit_frames,
            half_angle_deg=args.orbit_angle,
            full_360=args.orbit_360,
            turntable=args.turntable,
            n_cameras=args.last_n,
            first_n=args.first_n,
            sampling_rate=args.sampling_rate,
            save_frames=args.save_frames,
            white_bg=white_bg,
            fps=args.fps,
        )
        print(f"[STEP] {mode_label.capitalize()} rendering complete.", flush=True)

    if args.offset_frames > 0:
        os.makedirs(offset_out, exist_ok=True)
        print(f"[STEP] Rendering offset videos to {offset_out}", flush=True)
        render_offset_views(
            runner, cfg, K, height, width, offset_out,
            n_frames=args.offset_frames,
            horiz_diameter=args.offset_horiz,
            vert_diameter=args.offset_vert,
            n_cameras=args.last_n,
            first_n=args.first_n,
            sampling_rate=args.sampling_rate,
            save_frames=args.save_frames,
            white_bg=white_bg,
            fps=args.fps,
        )
        print("[STEP] Offset rendering complete.", flush=True)

    if collage_out and args.orbit_frames > 0 and args.offset_frames > 0:
        os.makedirs(collage_out, exist_ok=True)
        print(f"[STEP] Rendering collage videos to {collage_out}", flush=True)
        render_collage_views(
            runner, cfg, K, height, width, collage_out,
            n_frames=args.orbit_frames,
            half_angle_deg=args.orbit_angle,
            full_360=args.orbit_360,
            turntable=args.turntable,
            horiz_diameter=args.offset_horiz,
            vert_diameter=args.offset_vert,
            n_cameras=args.last_n,
            first_n=args.first_n,
            sampling_rate=args.sampling_rate,
            save_frames=args.save_frames,
            white_bg=white_bg,
            fps=args.fps,
        )
        print("[STEP] Collage rendering complete.", flush=True)

    print("[DONE] All rendering finished.", flush=True)


if __name__ == "__main__":
    def _parse_latitudes(raw_value):
        return [float(token.strip()) for token in raw_value.split(",") if token.strip()]

    parser = argparse.ArgumentParser(
        description="Render object gsplat training views and NVS sweeps."
    )
    parser.add_argument("--ckpt",          required=True,  help="Path to checkpoint .pt file")
    parser.add_argument("--data_dir",      required=True,  help="Object model root dir (for COLMAP Parser)")
    parser.add_argument("--out_dir",       required=True,  help="Base output directory")
    parser.add_argument("--skip_train",    action="store_true", help="Skip train set re-renders")
    parser.add_argument("--orbit_frames",  type=int,   default=0,    help="Frames per orbit video (0 = disabled)")
    parser.add_argument("--orbit_angle",   type=float, default=30.0, help="Half-sweep angle in degrees (default: 30.0; ignored if --orbit_360)")
    parser.add_argument("--orbit_360",     action="store_true", help="Full 360-degree orbit instead of ±angle sine sweep")
    parser.add_argument("--turntable",     action="store_true", help="Turntable mode: rotate object in-place instead of orbiting camera")
    parser.add_argument("--offset_frames", type=int,   default=0,    help="Frames per offset video (0 = disabled)")
    parser.add_argument("--offset_horiz",  type=float, default=0.5,  help="Full horizontal translation diameter (default: 0.5)")
    parser.add_argument("--offset_vert",   type=float, default=0.5,  help="Full vertical translation diameter (default: 0.5)")
    parser.add_argument("--last_n",        type=int,   default=100,  help="Use last N cameras for sweeps (-1 = all)")
    parser.add_argument("--first_n",       type=int,   default=0,    help="Use first N cameras for sweeps (0 = disabled; takes priority over --last_n)")
    parser.add_argument("--sampling_rate", type=int,   default=1,    help="Use every Nth camera (default: 1 = all)")
    parser.add_argument("--no_collage",    action="store_true", help="Disable orbit/offset collage videos")
    parser.add_argument("--save_frames",   action="store_true", help="Also save individual PNGs alongside videos")
    parser.add_argument("--fps",           type=int,   default=5,    help="Video frame rate (default: 5)")
    parser.add_argument("--white_bg",      action="store_true", help="Composite object on white background (default: black)")
    parser.add_argument("--canonical_turntable", action="store_true", help="Render one shared canonical multi-latitude orbit video")
    parser.add_argument("--latitudes_deg", type=_parse_latitudes, default=[0.0, 30.0], help="Comma-separated orbit latitudes in degrees for canonical mode")
    parser.add_argument("--frames_per_latitude", type=int, default=60, help="Frames for each 360-degree latitude segment in canonical mode")
    parser.add_argument("--output_stem", default=None, help="Optional output stem for canonical mode")
    parser.add_argument("--output_subdir", default="turntables", help="Output subdirectory for canonical mode")
    parser.add_argument("--radius_scale", type=float, default=1.0, help="Scale factor applied to the auto-derived canonical radius")
    parser.add_argument("--radius_override", type=float, default=None, help="Override canonical orbit radius")
    main(parser.parse_args())
