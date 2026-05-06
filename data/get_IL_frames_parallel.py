import glob
import json
import os
import h5py
import argparse
import numpy as np
import cv2

from processing_utils import wandb_logging


def find_manipulation_indices_fast(actions, man_start_index=None):
    """Vectorized replacement for the original loop-based find_manipulation_indices.

    If `man_start_index` is provided, the EEF-motion search starts there instead
    of from frame 0; nav_end is set to man_start_index directly.
    """
    search_start = int(man_start_index) if man_start_index is not None else 0

    # idx_start: first frame at-or-after search_start where any EEF column moves.
    # EEF columns are cols 3 through -1 (excluding base 0:3 and gripper [-1]).
    eef = actions[search_start:, 3:-1]
    eef_motion = np.any(np.abs(eef) > 1e-3, axis=1)
    valid_start = np.where(eef_motion)[0]
    if len(valid_start) == 0:
        return None, None, None
    idx_start = search_start + int(valid_start[0])

    # idx_end: last frame (from idx_start onward) where last-column action == 0.
    # Fallback: when the gripper never returns to zero (manipulation demos that
    # hold to the end), use the last frame of the demo so segmentation covers
    # the full range instead of collapsing to idx_start.
    end_mask = actions[idx_start:, -1] == 0
    valid_end = np.where(end_mask)[0]
    if len(valid_end) > 0:
        idx_end = idx_start + int(valid_end[-1])
    else:
        idx_end = len(actions) - 1

    # nav_end: man_start_index when given; otherwise fall back to last base-motion frame
    if man_start_index is not None:
        nav_end = int(man_start_index)
    else:
        nav_base = actions[:, :3]
        nav_mask = nav_base.sum(axis=1) != 0
        valid_nav = np.where(nav_mask[:idx_start + 1])[0]
        nav_end = int(valid_nav[-1]) if len(valid_nav) > 0 else idx_start

    return idx_start, idx_end, nav_end


def find_nav_indices_fast(actions):
    """Bound a navigation demo by its base-motion span.

    Nav demos don't have manipulation; the meaningful interval is the window
    where base velocities (cols 0:3) are non-zero. Falls back to the full demo
    when no base motion is detected — which is common for replay/teleop datasets
    whose action stream is zero-initialized but whose camera still moves in the
    world frame (verified via scene COLMAP registration).
    """
    base = actions[:, :3]
    base_motion = np.any(np.abs(base) > 1e-3, axis=1)
    valid = np.where(base_motion)[0]
    if len(valid) == 0:
        # No base motion detected → demo had no IL/manipulation phase.
        # Collapse il_start = il_end = nav_end to len-1 (the last frame
        # index), which globally lands at demo_end - 1 (one before the
        # next demo's start). Schema-consistent: an empty IL window is
        # signalled by il_start == il_end == nav_end == last_frame.
        # Filter still gets the full nav range from build_nav_man_intervals
        # because that code uses (prev_end, nav_end) — prev_end is the
        # previous demo's demo_end (position 3), never this demo's
        # position 0 — and nav_end here lands at demo_end - 1.
        # NOTE: preprocess_demos_parallel.py uses position 0/1 to slice
        # original_il_data/<demo>.h5, so it must special-case nav demos
        # (see metadata.json task_type) to keep slicing the full demo
        # when this sentinel fires.
        last = len(actions) - 1
        return last, last, last
    idx_start = int(valid[0])
    idx_end = int(valid[-1])
    # nav_end is the same as idx_end for pure nav (no manipulation phase to delimit)
    return idx_start, idx_end, idx_end


def _load_demo_metadata(h5_dir):
    """Read metadata.json (if present) at the H5 input dir or its parent."""
    for candidate in (
        os.path.join(h5_dir, 'metadata.json'),
        os.path.join(os.path.dirname(os.path.abspath(h5_dir)), 'metadata.json'),
    ):
        if os.path.exists(candidate):
            try:
                with open(candidate) as f:
                    return json.load(f).get('demos', {})
            except Exception as e:
                print(f"[metadata] failed to read {candidate}: {e}")
                return {}
    return {}


def process_single_h5(args_tuple):
    h5_file, out_images_path, task_type = args_tuple

    with h5py.File(h5_file, 'r') as f:
        if 'actions' not in f:
            print(f"Skipping {h5_file}: no 'actions' dataset")
            return None, None

        data = f['actions'][:]
        msi = int(f.attrs['man_start_index']) if 'man_start_index' in f.attrs else None

        if task_type == 'nav':
            idx_start, idx_end, nav_end = find_nav_indices_fast(data)
        else:
            idx_start, idx_end, nav_end = find_manipulation_indices_fast(data, man_start_index=msi)
            if idx_start is None:
                idx_start = len(data) - 1
                idx_end = len(data) - 1
                nav_end = msi if msi is not None else len(data) - 1

        key = os.path.basename(h5_file)[:-3]
        print(f"Processed {h5_file} ({task_type or 'man'}): start={idx_start}, end={idx_end}, nav_end={nav_end}")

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

    output_root = os.path.dirname(os.path.abspath(args.output_json))
    wandb_logging.resume_run(output_root)

    # metadata.json (next to the H5s) gives per-demo task_type so nav demos get
    # bounded by base motion instead of the manipulation heuristic.
    metadata_demos = _load_demo_metadata(args.h5_path)

    def _task_type_for(h5_file):
        key = os.path.basename(h5_file)[:-3]
        entry = metadata_demos.get(key, {}) if isinstance(metadata_demos, dict) else {}
        return entry.get('task_type') if isinstance(entry, dict) else None

    job_args = [(h5_file, args.out_images_path, _task_type_for(h5_file)) for h5_file in h5_files]
    results = pool_map(process_single_h5, job_args, n_workers=args.workers, desc="Extracting IL frames")

    new_dict = {key: val for key, val in results if key is not None}
    out_dict = {**existing, **new_dict}
    with open(args.output_json, 'w') as f:
        json.dump(out_dict, f)
    print(f"Results written to {args.output_json} ({len(new_dict)} new, {len(out_dict)} total)")

    # Wandb: log per-demo start/end PNGs and a summary table of indices.
    if args.out_images_path is not None and wandb_logging.get_run() is not None:
        for demo, (s, e, n) in sorted(new_dict.items()):
            start_png = os.path.join(args.out_images_path, demo + '_start.png')
            end_png = os.path.join(args.out_images_path, demo + '_end.png')
            if os.path.exists(start_png):
                wandb_logging.log_image(f"step2_il_frames/{demo}/start", start_png)
            if os.path.exists(end_png):
                wandb_logging.log_image(f"step2_il_frames/{demo}/end", end_png)

    if wandb_logging.get_run() is not None:
        rows = []
        for demo, (s, e, n) in sorted(out_dict.items()):
            rows.append([demo, int(s), int(e), int(n), int(e - s + 1)])
        wandb_logging.log_table("step2_il_frames_table", rows,
                                columns=["demo", "idx_start", "idx_end", "nav_end", "manip_len"])
