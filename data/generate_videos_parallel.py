import h5py
import os
import cv2
import numpy as np
import argparse


def process_single_h5(args_tuple):
    h5_path, output_dir, generate_frames = args_tuple
    stem = os.path.splitext(os.path.basename(h5_path))[0]

    if not generate_frames:
        output_path = os.path.join(output_dir, stem + '.mp4')
        if os.path.exists(output_path):
            print(f"Skipping {h5_path}: output already exists")
            return 0

    with h5py.File(h5_path, 'r') as f:
        images = f['obs']['tiago_head_image'][:]

    images = images.astype(np.uint8)
    height, width = images.shape[1], images.shape[2]

    if not generate_frames:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(os.path.join(output_dir, stem + '.mp4'), fourcc, 30.0, (width, height))
        for img in images:
            out.write(img)
        out.release()
    else:
        frame_dir = os.path.join(output_dir, stem)
        os.makedirs(frame_dir, exist_ok=True)
        for i, img in enumerate(images):
            cv2.imwrite(os.path.join(frame_dir, f'frame_{i:04d}.png'), img)

    return len(images)


if __name__ == '__main__':
    from processing_utils.parallel_runner import pool_map

    parser = argparse.ArgumentParser(description='Generate videos from H5 files in parallel')
    parser.add_argument('--input_dir', type=str, required=True,
                        help='Directory containing input .h5 files')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Directory to save output videos')
    parser.add_argument('--generate_frames', action='store_true',
                        help='Save individual frames instead of videos')
    parser.add_argument('--workers', type=int, default=None,
                        help='Number of parallel workers (default: cpu_count // 2)')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    h5_files = sorted(
        os.path.join(args.input_dir, f)
        for f in os.listdir(args.input_dir) if f.endswith('.h5')
    )
    print(f"Found {len(h5_files)} H5 files")

    job_args = [(p, args.output_dir, args.generate_frames) for p in h5_files]
    results = pool_map(process_single_h5, job_args, n_workers=args.workers)

    total = sum(r for r in results if r is not None)
    print(f"Video generation complete. Total frames processed: {total}")
