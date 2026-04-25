#!/usr/bin/env python3
import os
import argparse
import re
import h5py

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--original_dir", required=False, default=None,
                        help="Path to folder with original demos (.h5)")
    parser.add_argument("--augmented_dir", required=True,
                        help="Path to folder with augmented demos (.h5)")
    parser.add_argument("--out_dir", required=True,
                        help="Output directory for combined demos")
    parser.add_argument("--start_idx", type=int, default=None,
                        help="Starting index for augmented demos (overrides auto-detection from original_dir)")
    parser.add_argument("--dry_run", action="store_true",
                        help="Print what would be done without actually creating symlinks")
    return parser.parse_args()

def extract_demo_index(fname):
    """
    Extract index from demo_<idx>.h5 if present, else return None
    """
    m = re.match(r"demo_(\d+)\.h5$", fname)
    return int(m.group(1)) if m else None

def extract_original_demo_name(fname):
    """
    Extract original demo name from augmented filename.
    e.g. demo_demo_27_pose_0.4061_-0.1625_0_0.6545.h5 -> demo_27
    """
    m = re.match(r"demo_(demo_\d+)_pose_", fname)
    return m.group(1) if m else None

def main():
    args = parse_args()

    dry = args.dry_run
    if dry:
        print("=== DRY RUN (no symlinks will be created) ===")
    else:
        os.makedirs(args.out_dir, exist_ok=True)

    max_idx = -1
    # ---------------- Original demos ----------------
    if args.original_dir:
        original_files = sorted(
            f for f in os.listdir(args.original_dir) if f.endswith(".h5")
        )

        for fname in original_files:
            src = os.path.abspath(os.path.join(args.original_dir, fname))
            dst = os.path.join(args.out_dir, fname)
            if os.path.lexists(dst):
                print(f"Skipping original file (already exists): {fname}")
                continue
            print(f"{'[DRY] ' if dry else ''}Symlinking original file: {fname}")
            if not dry:
                os.symlink(src, dst)

            idx = extract_demo_index(fname)
            if idx is not None:
                max_idx = max(max_idx, idx)

    if args.start_idx is not None:
        start_idx = args.start_idx
    else:
        start_idx = max_idx + 1

    # ---------------- Augmented demos ----------------
    augmented_files = sorted(
        f for f in os.listdir(args.augmented_dir) if f.endswith(".h5")
    )

    skipped = 0
    for i, fname in enumerate(augmented_files):
        new_name = f"demo_{start_idx + i}.h5"
        src = os.path.abspath(os.path.join(args.augmented_dir, fname))
        dst = os.path.join(args.out_dir, new_name)
        if os.path.lexists(dst):
            print(f"Skipping (already exists): {new_name}")
            skipped += 1
            continue
        original_demo_name = extract_original_demo_name(fname)
        print(f"{'[DRY] ' if dry else ''}Symlinking {fname} -> {new_name} (original: {original_demo_name})")
        if not dry:
            os.symlink(src, dst)
            if original_demo_name:
                with h5py.File(dst, "a") as f:
                    f.attrs["original_demo_name"] = original_demo_name
    if skipped:
        print(f"Skipped {skipped} augmented demos (destination already exists)")

    if args.original_dir:
        print(
            f"{'[DRY] ' if dry else ''}Symlinked {len(original_files)} original demos (kept names) and "
            f"{len(augmented_files)} augmented demos (renamed from demo_{start_idx})"
        )
    else:
        print(
            f"{'[DRY] ' if dry else ''}Symlinked {len(augmented_files)} augmented demos (renamed from demo_{start_idx})"
        )
if __name__ == "__main__":
    main()
