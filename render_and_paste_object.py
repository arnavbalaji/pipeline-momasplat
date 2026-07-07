"""
Render a trained object gsplat and paste it onto background images using alpha blending.

Supports two pose sources:
  1. --poses provided  → interpolated poses npz (one MP4 per segment)
  2. --poses omitted   → COLMAP training poses from data_dir (single rendered.mp4)

Usage:
    # With interpolated poses
    conda run -n gsplat python render_and_paste_object.py \
        --ckpt /path/to/ckpt_29999_rank0.pt \
        --data_dir /path/to/filtered_obj_0_all_0.9 \
        --poses /path/to/obj_poses_interpolated.npz \
        --background_dir /path/to/scene_renders \
        --out_dir /path/to/output [--fps 5] [--save_frames]

    # With COLMAP poses (no --poses)
    conda run -n gsplat python render_and_paste_object.py \
        --ckpt /path/to/ckpt_29999_rank0.pt \
        --data_dir /path/to/filtered_obj_0_all_0.9 \
        --background_dir /path/to/scene_renders \
        --out_dir /path/to/output [--fps 5] [--save_frames]
"""

import argparse
import os

import cv2
import imageio
import numpy as np
import wandb
from tqdm import tqdm

from processing_utils.gsplat_path_utils import configure_vendored_gsplat_paths

configure_vendored_gsplat_paths()

from processing_utils.object_render_utils import (
    load_runner,
    get_intrinsics,
    render_single_pose_raw,
    composite_frame,
    load_bg,
    log_video_to_wandb,
)


def render_segment(runner, cfg, K, height, width, seg_poses, seg_frames,
                   background_dir, mp4_path, frames_dir, fps, save_frames, blend_alpha=1.0,
                   bg_prefix=""):
    """Render one sequence of poses and composite onto background; write MP4 and optional PNGs.

    seg_poses: (N, 4, 4) numpy array of cam-to-world matrices.
    Frames with no matching background image are skipped.
    """
    writer = imageio.get_writer(mp4_path, fps=fps, codec="libx264", quality=8)

    n_skipped = 0
    for i in tqdm(range(len(seg_poses))):
        frame_idx = int(seg_frames[i])
        bg_bgr = load_bg(background_dir, frame_idx, prefix=bg_prefix)
        if bg_bgr is None:
            n_skipped += 1
            continue
        obj_rgb, alpha, _ = render_single_pose_raw(runner, cfg, K, height, width, seg_poses[i])
        merged_bgr = composite_frame(obj_rgb, alpha, bg_bgr, blend_alpha=blend_alpha)

        if save_frames:
            out_name = f"{bg_prefix}{frame_idx:06d}.png" if bg_prefix else f"{frame_idx:06d}.png"
            cv2.imwrite(os.path.join(frames_dir, out_name), merged_bgr)
        writer.append_data(merged_bgr[:, :, ::-1])  # imageio expects RGB

    writer.close()
    if n_skipped:
        print(f"[render_segment] skipped {n_skipped}/{len(seg_poses)} frames (no bg image)", flush=True)


def render_from_npz(runner, cfg, K, height, width, poses_path, background_dir, out_dir, fps, save_frames, blend_alpha=1.0, wandb_run=None, bg_prefix=""):
    """Render using interpolated poses npz; outputs one MP4 per segment."""
    poses_data = np.load(poses_path, allow_pickle=True)
    camtoworlds = poses_data["camtoworld"]        # (M, 4, 4)
    frame_indices = poses_data["frame_indices"]   # (M,)
    segment_meta = poses_data["segment_meta"]     # array of dicts

    for seg in segment_meta:
        seg_idx = int(seg["segment_index"])
        first_frame = int(seg["first_frame"])
        last_frame = int(seg["last_frame_inclusive"])
        demo_name = f"segment_{seg_idx}"

        mask = (frame_indices >= first_frame) & (frame_indices <= last_frame)
        seg_poses = camtoworlds[mask]
        seg_frames = frame_indices[mask]

        if len(seg_poses) == 0:
            print(f"[WARNING] No poses for {demo_name}, skipping.", flush=True)
            continue

        print(f"[INFO] {demo_name}: {len(seg_poses)} frames ({first_frame}→{last_frame})", flush=True)
        mp4_path = os.path.join(out_dir, f"{demo_name}.mp4")
        frames_dir = os.path.join(out_dir, demo_name)
        if save_frames:
            os.makedirs(frames_dir, exist_ok=True)

        render_segment(runner, cfg, K, height, width, seg_poses, seg_frames,
                       background_dir, mp4_path, frames_dir, fps, save_frames, blend_alpha=blend_alpha,
                       bg_prefix=bg_prefix)
        print(f"[INFO] Saved {mp4_path}", flush=True)
        if wandb_run is not None:
            log_video_to_wandb(wandb_run, demo_name, mp4_path, fps)


def render_from_colmap(runner, cfg, K, height, width, background_dir, out_dir, fps, save_frames, blend_alpha=1.0, wandb_run=None, bg_prefix=""):
    """Render using COLMAP training poses from runner.parser; outputs a single rendered.mp4."""
    image_names = runner.parser.image_names
    camtoworlds = np.array(runner.parser.camtoworlds)  # (N, 4, 4)
    frame_indices = np.array([int(n.rsplit(".", 1)[0]) for n in image_names])
    order = np.argsort(frame_indices)
    seg_poses = camtoworlds[order]
    seg_frames = frame_indices[order]

    print(f"[INFO] Rendering {len(seg_poses)} frames from COLMAP poses", flush=True)
    mp4_path = os.path.join(out_dir, "rendered.mp4")
    frames_dir = os.path.join(out_dir, "frames")
    if save_frames:
        os.makedirs(frames_dir, exist_ok=True)

    render_segment(runner, cfg, K, height, width, seg_poses, seg_frames,
                   background_dir, mp4_path, frames_dir, fps, save_frames, blend_alpha=blend_alpha)
    print(f"[INFO] Saved {mp4_path}", flush=True)
    if wandb_run is not None:
        log_video_to_wandb(wandb_run, "rendered", mp4_path, fps)


def main(args):
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"[INFO] ckpt:           {args.ckpt}", flush=True)
    print(f"[INFO] data_dir:       {args.data_dir}", flush=True)
    print(f"[INFO] background_dir: {args.background_dir}", flush=True)
    print(f"[INFO] out_dir:        {args.out_dir}", flush=True)
    print(f"[INFO] poses:          {args.poses or '(COLMAP poses from data_dir)'}", flush=True)
    print(f"[INFO] blend_alpha:    {args.blend_alpha}", flush=True)
    print(f"[INFO] Loading runner...", flush=True)
    runner, cfg = load_runner(args.ckpt, args.data_dir, args.out_dir)
    K, height, width = get_intrinsics(runner)
    print(f"[INFO] Render size: {width}x{height}", flush=True)

    wandb_run = None
    if args.wandb_project:
        run_name = args.wandb_run_name or os.path.basename(args.out_dir)
        wandb_run = wandb.init(project=args.wandb_project, name=run_name)
        print(f"[INFO] wandb run: {wandb_run.url}", flush=True)

    if args.poses:
        render_from_npz(runner, cfg, K, height, width, args.poses,
                        args.background_dir, args.out_dir, args.fps, args.save_frames,
                        blend_alpha=args.blend_alpha, wandb_run=wandb_run, bg_prefix=args.bg_prefix)
    else:
        render_from_colmap(runner, cfg, K, height, width,
                           args.background_dir, args.out_dir, args.fps, args.save_frames,
                           blend_alpha=args.blend_alpha, wandb_run=wandb_run, bg_prefix=args.bg_prefix)

    if wandb_run is not None:
        wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render object gsplat and paste onto background images.")
    parser.add_argument("--ckpt",           required=True,              help="Path to checkpoint .pt file")
    parser.add_argument("--data_dir",       required=True,              help="Object model root dir (for COLMAP Parser)")
    parser.add_argument("--background_dir", required=True,              help="Dir with background images ({prefix}{frame:06d}.png)")
    parser.add_argument("--bg_prefix",      default="",                 help="Prefix for background filenames, e.g. 'vid3_'. Default: '' (none).")
    parser.add_argument("--out_dir",        required=True,              help="Output directory")
    parser.add_argument("--poses",          default=None,               help="Path to obj_poses_interpolated.npz (optional; omit to use COLMAP poses)")
    parser.add_argument("--fps",            type=int,   default=5,      help="MP4 frame rate (default: 5)")
    parser.add_argument("--blend_alpha",    type=float, default=1.0,    help="Global opacity of rendered object (0.0=invisible, 1.0=fully opaque; default: 1.0)")
    parser.add_argument("--save_frames",    action="store_true",        help="Also save individual merged PNGs")
    parser.add_argument("--wandb_project",  default="3dmoma_pipeline",  help="W&B project name (default: 3dmoma_pipeline); set to empty string to disable")
    parser.add_argument("--wandb_run_name", default=None,               help="W&B run name (default: basename of out_dir)")
    main(parser.parse_args())
