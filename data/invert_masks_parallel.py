#!/usr/bin/env python3
"""
Parallel version of invert_masks.py.

Invert binary masks and fill missing frames up to end_frame using a thread pool.

Input:
- masks_dir contains masks named like: 000000.png, 000001.png, ...

Output:
- 000000.png  (6-digit zero-padded index)
- Existing masks are inverted (0 <-> 1)
- Missing frames up to end_frame get an all-ones mask

Example:
  python invert_masks_parallel.py \
    --masks_dir masks \
    --out_dir out_masks \
    --global_start_end_json global_start_end_frames.json \
    --workers 16
"""

import argparse
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import tqdm
from natsort import natsorted
import json

IN_RE = re.compile(r"^(?P<frame>\d{6})\.png$")


def read_mask_as_binary_01(path: Path) -> np.ndarray:
    """Read mask and return uint8 array in {0,1}."""
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise RuntimeError(f"Failed to read image: {path}")

    if im.ndim == 3:
        if im.shape[2] == 4:
            im = cv2.cvtColor(im, cv2.COLOR_BGRA2GRAY)
        else:
            im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)

    return (im > 0).astype(np.uint8)


def write_mask_jpg(path: Path, mask01: np.ndarray) -> None:
    """Write {0,1} mask as {0,255} PNG."""
    out = (mask01 * 255).astype(np.uint8)
    ok = cv2.imwrite(str(path), out)
    if not ok:
        raise RuntimeError(f"Failed to write image: {path}")


def process_frame(
    i: int,
    frame_to_paths: dict,
    H: int,
    W: int,
    out_dir: Path,
) -> None:
    """Worker: invert or fill a single frame.

    `frame_to_paths[i]` is a list of mask paths (one per source dir that has
    this frame). They get OR-merged into a single binary mask before
    inversion. Empty list (or missing key) → all-ones output (frame unmasked
    in scene reconstruction).
    """
    out_path = out_dir / f"{i:06d}.png"
    paths = frame_to_paths.get(i, [])

    if paths:
        union = np.zeros((H, W), dtype=np.uint8)
        for p in paths:
            m = read_mask_as_binary_01(p)
            if m.shape != (H, W):
                m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
            union |= m
        write_mask_jpg(out_path, 1 - union)
    else:
        write_mask_jpg(out_path, np.ones((H, W), dtype=np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--masks_dir",
        type=str,
        default=None,
        help="Single combined-mask dir to invert (legacy). Mutually exclusive with --masks_dirs.",
    )
    ap.add_argument(
        "--masks_dirs",
        type=str,
        nargs="+",
        default=None,
        help="One or more per-object mask dirs; OR-merged frame-by-frame before inversion. "
             "Use to drop specific objects from the scene mask (just don't include them here).",
    )
    ap.add_argument("--out_dir", required=True, type=str)
    ap.add_argument("--global_start_end_json", required=True, type=str)
    ap.add_argument(
        "--ref_frame",
        type=int,
        default=None,
        help="Optional reference frame index for size (must exist in one of the input dirs).",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=16,
        help="Number of parallel worker threads. Default: 16",
    )
    args = ap.parse_args()

    if (args.masks_dir is None) == (args.masks_dirs is None):
        raise SystemExit("Pass exactly one of --masks_dir or --masks_dirs")

    src_dirs = [Path(args.masks_dir)] if args.masks_dir else [Path(d) for d in args.masks_dirs]
    out_dir = Path(args.out_dir)
    start_end = json.load(open(args.global_start_end_json, "r"))

    # Collect input masks: frame index → list of source paths (one per src dir)
    frame_to_paths: dict[int, list[Path]] = {}
    for d in src_dirs:
        for p in d.glob("*.png"):
            m = IN_RE.match(p.name)
            if m:
                frame_to_paths.setdefault(int(m.group("frame")), []).append(p)

    if not frame_to_paths:
        raise SystemExit(f"No valid input masks found in: {[str(d) for d in src_dirs]}")

    # Determine reference size from the first frame that has a mask
    if args.ref_frame is not None and args.ref_frame in frame_to_paths:
        ref_path = frame_to_paths[args.ref_frame][0]
    else:
        ref_path = frame_to_paths[min(frame_to_paths.keys())][0]

    ref_mask = read_mask_as_binary_01(ref_path)
    H, W = ref_mask.shape

    demos = natsorted(start_end.keys())
    end_frame = start_end[demos[-1]][3] - 1

    out_dir.mkdir(parents=True, exist_ok=True)

    frame_indices = list(range(end_frame + 1))
    print(f"Processing {len(frame_indices)} frames with {args.workers} workers "
          f"(union of {len(src_dirs)} mask dir(s))...")

    errors = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_to_frame = {
            executor.submit(process_frame, i, frame_to_paths, H, W, out_dir): i
            for i in frame_indices
        }
        with tqdm.tqdm(total=len(frame_indices), desc="invert_masks", unit="frame") as pbar:
            for future in as_completed(future_to_frame):
                i = future_to_frame[future]
                try:
                    future.result()
                except Exception as exc:
                    print(f"Error on frame {i}: {exc}")
                    errors += 1
                finally:
                    pbar.update(1)

    print(f"Wrote {len(frame_indices) - errors} frames to {out_dir} (errors: {errors})")


if __name__ == "__main__":
    main()
