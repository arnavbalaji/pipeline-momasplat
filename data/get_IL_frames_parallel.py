import glob
import json
import os
import h5py
import argparse
import numpy as np
import cv2


def find_manipulation_indices_fast(actions):
    """Vectorized replacement for the original loop-based find_manipulation_indices."""
    # idx_start: first frame where column-3 base movement exceeds threshold
    base_col = actions[:, 3]
    valid_start = np.where(np.abs(base_col) > 1e-3)[0]
    if len(valid_start) == 0:
        return None, None, None
    idx_start = int(valid_start[0])

    # idx_end: last frame (from idx_start onward) where last-column action == 0
    end_mask = actions[idx_start:, -1] == 0
    valid_end = np.where(end_mask)[0]
    idx_end = idx_start + int(valid_end[-1]) if len(valid_end) > 0 else idx_start

    # nav_end: last frame at or before idx_start where any of columns 0-2 is non-zero
    nav_base = actions[:, :3]
    nav_mask = nav_base.sum(axis=1) != 0
    valid_nav = np.where(nav_mask[:idx_start + 1])[0]
    nav_end = int(valid_nav[-1]) if len(valid_nav) > 0 else idx_start

    return idx_start, idx_end, nav_end


def process_single_h5(args_tuple):
    h5_file, out_images_path = args_tuple

    with h5py.File(h5_file, 'r') as f:
        if 'actions' not in f:
            print(f"Skipping {h5_file}: no 'actions' dataset")
            return None, None

        data = f['actions'][:]
        idx_start, idx_end, nav_end = find_manipulation_indices_fast(data)

        if idx_start is None:
            idx_start = len(data) - 1
            idx_end = len(data) - 1
            nav_end = len(data) - 1

        # Use man_start_index attribute as nav_end if present; heuristic is the fallback
        if 'man_start_index' in f.attrs:
            nav_end = int(f.attrs['man_start_index'])

        key = os.path.basename(h5_file)[:-3]
        print(f"Processed {h5_file}: start={idx_start}, end={idx_end}, nav_end={nav_end}")

        if out_images_path is not None:
            images = f['obs']['tiago_head_image']
            os.makedirs(out_images_path, exist_ok=True)
            cv2.imwrite(os.path.join(out_images_path, key + '_start.png'), images[idx_start])
            cv2.imwrite(os.path.join(out_images_path, key + '_end.png'), images[idx_end])

    return key, [int(idx_start), int(idx_end), int(nav_end)]


if __name__ == '__main__':
    from processing_utils.parallel_runner import pool_map

    parser = argparse.ArgumentParser(description='Extract IL frame indices from H5 files in parallel')
    parser.add_argument('--h5_path', type=str, required=True,
                        help='Directory containing input .h5 files')
    parser.add_argument('--output_json', type=str, required=True,
                        help='Path to output JSON file')
    parser.add_argument('--out_images_path', type=str, default=None,
                        help='Directory to save start/end frame images (optional)')
    parser.add_argument('--workers', type=int, default=None,
                        help='Number of parallel workers (default: cpu_count // 2)')
    args = parser.parse_args()

    existing = {}
    if os.path.exists(args.output_json):
        with open(args.output_json, 'r') as f:
            existing = json.load(f)

    h5_files = sorted(glob.glob(args.h5_path + '/*.h5'))
    # Skip demos already in the JSON
    h5_files = [f for f in h5_files if os.path.basename(f)[:-3] not in existing]

    if not h5_files:
        print(f"All {len(existing)} demos already processed, nothing to do.")
        exit(0)

    print(f"Found {len(h5_files)} new H5 files to process ({len(existing)} already done)")

    job_args = [(h5_file, args.out_images_path) for h5_file in h5_files]
    results = pool_map(process_single_h5, job_args, n_workers=args.workers, desc="Extracting IL frames")

    new_dict = {key: val for key, val in results if key is not None}
    out_dict = {**existing, **new_dict}
    with open(args.output_json, 'w') as f:
        json.dump(out_dict, f)
    print(f"Results written to {args.output_json} ({len(new_dict)} new, {len(out_dict)} total)")
