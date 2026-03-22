#!/usr/bin/env python3
import os
import shutil
import argparse
import re

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--original_dir", required=False, default=None,
                        help="Path to folder with original demos (.h5)")
    parser.add_argument("--augmented_dir", required=True,
                        help="Path to folder with augmented demos (.h5)")
    parser.add_argument("--out_dir", required=True,
                        help="Output directory for combined demos")
    return parser.parse_args()

def extract_demo_index(fname):
    """
    Extract index from demo_<idx>.h5 if present, else return None
    """
    m = re.match(r"demo_(\d+)\.h5$", fname)
    return int(m.group(1)) if m else None

def main():
    args = parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    max_idx = -1
    # ---------------- Original demos ----------------
    if args.original_dir:
        original_files = sorted(
            f for f in os.listdir(args.original_dir) if f.endswith(".h5")
        )

        
        for fname in original_files:
            print("Copying original file:", fname)
            src = os.path.join(args.original_dir, fname)
            dst = os.path.join(args.out_dir, fname)
            shutil.copy(src, dst)

            idx = extract_demo_index(fname)
            if idx is not None:
                max_idx = max(max_idx, idx)

    start_idx = max_idx + 1

    # ---------------- Augmented demos ----------------
    augmented_files = sorted(
        f for f in os.listdir(args.augmented_dir) if f.endswith(".h5")
    )

    for i, fname in enumerate(augmented_files):
        print("Copying augmented file:", fname)
        new_name = f"demo_{start_idx + i}.h5"
        src = os.path.join(args.augmented_dir, fname)
        dst = os.path.join(args.out_dir, new_name)
        shutil.copy(src, dst)
    if args.original_dir:
        print(
            f"Copied {len(original_files)} original demos (kept names) and "
            f"{len(augmented_files)} augmented demos (renamed from demo_{start_idx})"
        )
    else:
        print(
            f"Copied {len(augmented_files)} augmented demos (renamed from demo_0)"
        )
if __name__ == "__main__":
    main()
