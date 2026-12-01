"""Fused per-demo preprocessing.

Reads each source .h5 once and produces, in a single pass:
  1. <output_root>/videos/<demo>.mp4                full video (mp4v, 30 fps)
  2. <output_root>/il_frames_padded/<demo>/rgb/*    padded PNG frames [0, end+2]
  3. <output_root>/original_il_data/<demo>.h5       sliced demo h5 [start-5, end+5]

Replaces the chained generate_videos_parallel.py + generate_images_from_video_segment_parallel.py
+ generate_h5_files.py trio (which each opened the same h5 and re-read the image
stack). Per-demo skip logic mirrors the originals.

Requires <output_root>/start_end_frames.json (produced by get_IL_frames_parallel.py)
to exist before this script runs.
"""
import argparse
import json
import os

import cv2
import h5py
import numpy as np

from processing_utils import wandb_logging


def _copy_or_slice_dataset(obj, dst_parent, name, start, end, ref_len):
    if isinstance(obj, h5py.Dataset) and obj.ndim >= 1 and obj.shape[0] == ref_len:
        dset = dst_parent.create_dataset(name, shape=(end - start,) + obj.shape[1:], dtype=obj.dtype)
        dset[...] = obj[start:end]
        for k, v in obj.attrs.items():
            dset.attrs[k] = v
    else:
        obj.file.copy(obj, dst_parent, name=name)


def _write_video(video_path, images, fps=30.0, source_bgr=False):
    # ★ THIS MUST HONOUR source_bgr EXACTLY AS _write_padded_pngs DOES, and it did not.
    #   `cv2.VideoWriter.write` wants BGR, so handing it a SIM frame (the h5 stores RGB) writes a
    #   channel-swapped video -- while the PNGs written a few lines below came out correct. The
    #   fix had been applied to one writer and not its neighbour.
    #   WHAT THAT COSTS, measured on the from-scratch sim tree 2026-10-21: merged.mp4 is swapped,
    #   so `shared_frames_merged` is swapped, so the scene COLMAP and the SCENE SPLAT are trained
    #   on swapped colour -- and every generated composite comes out blue where the recording is
    #   warm wood (table patch 124,171,203 against the recording's 208,177,129). Real is correct
    #   throughout, because its h5 is already BGR and the no-op branch happens to be right.
    #   ★ The per-demo PNGs are FINE in both domains, which is why this hid: the masks, and
    #     everything built from them, are unaffected.
    H, W = images.shape[1], images.shape[2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(video_path, fourcc, fps, (W, H))
    for img in images:
        out.write(img if source_bgr else cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    out.release()


def _write_padded_pngs(rgb_dir, images, end_inclusive, source_bgr=False):
    # SIM h5 stores tiago_head_image as RGB, so it must be flipped for cv2.imwrite (which wants BGR).
    # The REAL-WORLD captures store it as BGR already -- flipping those double-swaps and every
    # downstream consumer (GSAM/SAM2/COLMAP/VGGT/gsplat) sees wrong colour. Pass source_bgr=True
    # for real data. Verified on man_mar_28_viewpoint3/demo_57: read as BGR the skin tone and the
    # wooden floor are correct; read as RGB the arm is blue.
    for i in range(0, end_inclusive + 1):
        img = images[i] if source_bgr else cv2.cvtColor(images[i], cv2.COLOR_RGB2BGR)
        cv2.imwrite(os.path.join(rgb_dir, f"{i:06d}.png"), img)


def _write_sliced_h5(sliced_path, src_file, images, start, end, ref_len):
    with h5py.File(sliced_path, "w") as dst:
        for k, obj in src_file.items():
            if k == "obs":
                continue
            _copy_or_slice_dataset(obj, dst, k, start, end, ref_len)

        src_obs = src_file["obs"]
        obs_dst = dst.create_group("obs")
        for k, v in src_obs.attrs.items():
            obs_dst.attrs[k] = v

        # Copy every obs field; _copy_or_slice_dataset auto-slices time-aligned
        # datasets (first dim == ref_len) and bulk-copies everything else.
        # tiago_head_image is handled separately below for memory efficiency.
        for name, obj in src_obs.items():
            if name == "tiago_head_image":
                continue
            _copy_or_slice_dataset(obj, obs_dst, name, start, end, ref_len)

        src_img = src_obs["tiago_head_image"]
        dset = obs_dst.create_dataset(
            "tiago_head_image",
            shape=(end - start,) + images.shape[1:],
            dtype=src_img.dtype,
        )
        dset[...] = images[start:end]
        for k, v in src_img.attrs.items():
            dset.attrs[k] = v


def process_single_demo(args_tuple):
    # source_bgr is optional so older 5-tuple callers keep working unchanged.
    h5_path, video_path, padded_rgb_dir, sliced_h5_path, start_end = args_tuple[:5]
    source_bgr = args_tuple[5] if len(args_tuple) > 5 else False
    demo = os.path.splitext(os.path.basename(h5_path))[0]

    start_idx, end_idx, _ = start_end

    video_done = os.path.exists(video_path)
    sliced_done = os.path.exists(sliced_h5_path)

    padded_existing = (
        len(os.listdir(padded_rgb_dir)) if os.path.isdir(padded_rgb_dir) else 0
    )

    with h5py.File(h5_path, 'r') as f:
        if 'obs' not in f or 'tiago_head_image' not in f['obs']:
            print(f"[skip] {demo}: missing obs/tiago_head_image")
            return demo, 0

        src_img = f['obs']['tiago_head_image']
        ref_len = src_img.shape[0]

        # Decide which outputs need the image stack so we only read it when used.
        sl_start = max(0, start_idx - 5)
        sl_end = min(end_idx + 5, ref_len)
        sliced_needed = (not sliced_done) and (sl_start < sl_end)

        padded_end_inclusive = min(end_idx + 2, ref_len - 1)
        padded_expected = padded_end_inclusive - 0 + 1
        padded_needed = padded_existing < padded_expected

        video_needed = not video_done

        if not (video_needed or padded_needed or sliced_needed):
            print(f"[skip] {demo}: all outputs already present")
            return demo, 0

        images = src_img[:].astype(np.uint8)

        if video_needed:
            os.makedirs(os.path.dirname(video_path), exist_ok=True)
            _write_video(video_path, images, source_bgr=source_bgr)

        if padded_needed:
            os.makedirs(padded_rgb_dir, exist_ok=True)
            _write_padded_pngs(padded_rgb_dir, images, padded_end_inclusive, source_bgr)

        if sliced_needed:
            os.makedirs(os.path.dirname(sliced_h5_path), exist_ok=True)
            _write_sliced_h5(sliced_h5_path, f, images, sl_start, sl_end, ref_len)

    return demo, len(images)


def main():
    from processing_utils.parallel_runner import pool_map

    parser = argparse.ArgumentParser(
        description="Fused per-demo preprocess: video + padded PNGs + sliced h5"
    )
    parser.add_argument('--input_dir', type=str, required=True,
                        help='Directory containing source demo_*.h5 files')
    parser.add_argument('--output_root', type=str, required=True,
                        help='Pipeline output root (videos/, il_frames_padded/, original_il_data/ go here)')
    parser.add_argument('--start_end_json', type=str, required=True,
                        help='JSON mapping demo -> [start, end, nav_end] (from get_IL_frames_parallel.py)')
    parser.add_argument('--workers', type=int, default=None,
                        help='Number of parallel workers (default: cpu_count // 2)')
    parser.add_argument('--source_bgr', action='store_true',
                        help='Source h5 stores tiago_head_image as BGR (real-world captures). '
                             'Sim h5 is RGB, so leave this off for sim data.')
    args = parser.parse_args()

    videos_dir = os.path.join(args.output_root, "videos")
    padded_root = os.path.join(args.output_root, "il_frames_padded")
    sliced_root = os.path.join(args.output_root, "original_il_data")
    os.makedirs(videos_dir, exist_ok=True)
    os.makedirs(padded_root, exist_ok=True)
    os.makedirs(sliced_root, exist_ok=True)

    with open(args.start_end_json, 'r') as f:
        start_end = json.load(f)

    h5_files = sorted(
        os.path.join(args.input_dir, f)
        for f in os.listdir(args.input_dir) if f.endswith('.h5')
    )

    job_args = []
    for h5_path in h5_files:
        demo = os.path.splitext(os.path.basename(h5_path))[0]
        if demo not in start_end:
            print(f"[warn] {demo}: missing from start_end_frames.json, skipping")
            continue
        video_path = os.path.join(videos_dir, demo + '.mp4')
        padded_rgb_dir = os.path.join(padded_root, demo, 'rgb')
        sliced_h5_path = os.path.join(sliced_root, demo + '.h5')
        job_args.append(
            (h5_path, video_path, padded_rgb_dir, sliced_h5_path, start_end[demo], args.source_bgr)
        )

    wandb_logging.resume_run(args.output_root)

    print(f"Fused preprocess: {len(job_args)} demos")
    results = pool_map(
        process_single_demo, job_args,
        n_workers=args.workers, desc="Preprocessing demos",
    )

    total = sum(r[1] for r in results if r is not None)
    print(f"Fused preprocess complete. Total frames touched: {total}")

    # Wandb: log 12-frame preview MP4 per demo from each demo's il_frames_padded/rgb/.
    # Done sequentially in the parent process after workers finish (cheap I/O).
    if wandb_logging.get_run() is not None:
        for h5_path in h5_files:
            demo = os.path.splitext(os.path.basename(h5_path))[0]
            rgb_dir = os.path.join(padded_root, demo, 'rgb')
            if not os.path.isdir(rgb_dir):
                continue
            frame_paths = sorted(
                os.path.join(rgb_dir, f) for f in os.listdir(rgb_dir) if f.endswith('.png')
            )
            if frame_paths:
                wandb_logging.log_video_preview(
                    f"step_padded_rgb/{demo}", frame_paths, fps=4, max_frames=12
                )


if __name__ == '__main__':
    main()
