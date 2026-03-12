#!/usr/bin/env python3
"""
Invert binary masks and fill missing frames up to end_frame.

Input:
- masks_dir contains masks named like: 000000.png, 000001.png, ...

Output:
- frame_XXXXXXXXXX.jpg  (10-digit zero-padded index)
- Existing masks are inverted (0 <-> 1)
- Missing frames OR frames > last input mask up to end_frame
  get an all-ones mask

Example:
  python invert_masks_fill.py \
    --masks_dir masks \
    --out_dir out_masks \
    --end_frame 1200
"""

import argparse
import re
from pathlib import Path

import cv2
import numpy as np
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
    """Write {0,1} mask as {0,255} JPG."""
    out = (mask01 * 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), out)
    if not ok:
        raise RuntimeError(f"Failed to write image: {path}")

def find_demo_of_frame(target_frame: int, start_end: dict) -> str:
    #import pdb; pdb.set_trace()
    demo_names = list(start_end.keys())
    demo_names = natsorted(demo_names)
    for i, demo_name in enumerate(demo_names):
        if i > 1:
            prev_demo_end = start_end[demo_names[i-1]][0]
        else:
            prev_demo_end = 0
        curr_demo_end = start_end[demo_name][3]
        if prev_demo_end <= target_frame < curr_demo_end:
            return demo_name
        # if start_end[demo_name][0] <= target_frame < start_end[demo_name][3] or start_end[demo_name][1] <= target_frame and target_frame >= prev_demo_end:
        #     return demo_name
    return None

def find_nearest_existing_frame(target_frame: int, frame_to_path: dict, start_end: dict, max_offset: int =30) -> int:

    demo_of_frame = find_demo_of_frame(target_frame, start_end)
    demo_range = start_end[demo_of_frame]
    _, _, _, demo_end = demo_range
    if (demo_end - target_frame)  < max_offset:
        max_offset = demo_end - target_frame - 1
    for offset in range(1, max_offset + 1):
        # Check forward
        forward_frame = target_frame + offset
        if forward_frame in frame_to_path:
            return forward_frame
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masks_dir", required=True, type=str)
    ap.add_argument("--out_dir", required=True, type=str)
    ap.add_argument("--global_start_end_json", required=True, type=str)
    
    ap.add_argument(
        "--ref_frame",
        type=int,
        default=None,
        help="Optional reference frame index for size (must exist in masks_dir).",
    )
    args = ap.parse_args()

    masks_dir = Path(args.masks_dir)
    out_dir = Path(args.out_dir)
    start_end = json.load(open(args.global_start_end_json, "r"))

    # Collect input masks
    frame_to_path = {}
    for p in masks_dir.glob("*.png"):
        m = IN_RE.match(p.name)
        if m:
            frame_to_path[int(m.group("frame"))] = p

    if not frame_to_path:
        raise SystemExit("No valid input masks found")

    # Determine reference size
    if args.ref_frame is not None and args.ref_frame in frame_to_path:
        ref_path = frame_to_path[args.ref_frame]
    else:
        ref_path = frame_to_path[min(frame_to_path.keys())]

    ref_mask = read_mask_as_binary_01(ref_path)
    H, W = ref_mask.shape
    ones01 = np.ones((H, W), dtype=np.uint8)

    demos = list(start_end.keys())
    demos = natsorted(demos)
    last_demo = demos[-1]
    end_frame = start_end[last_demo][3] - 1

    # Process frames 0 .. end_frame (inclusive)
    for i in range(end_frame + 1):
        out_name = f"{i:06d}.png"
        out_path = out_dir / out_name

        if i in frame_to_path:
            mask01 = read_mask_as_binary_01(frame_to_path[i])

            # Safety resize if needed
            if mask01.shape != (H, W):
                mask01 = cv2.resize(mask01, (W, H), interpolation=cv2.INTER_NEAREST)

            inv01 = 1 - mask01
            write_mask_jpg(out_path, inv01)
        else:
            
            # demo_7_start, demo_7_nav_start, _, _ = start_end["demo_7"]
            # demo_2_start, demo_2_nav_start, _, _ = start_end["demo_2"]
        
            # if (i < demo_2_nav_start or (i >= demo_2_start and i < demo_7_start) or i >= demo_7_nav_start) and (i + 30) in frame_to_path:
            #         frame_index = find_nearest_existing_frame(i, frame_to_path, start_end, max_offset=40)
            #         if frame_index is None:
            #             ones01 = np.ones((H, W), dtype=np.uint8)
            #             write_mask_jpg(out_path, ones01)
            #         else:
            #             mask01 = read_mask_as_binary_01(frame_to_path[frame_index])
            #             inv01 = 1 - mask01
            #             write_mask_jpg(out_path, inv01)
            # else:
            ones01 = np.ones((H, W), dtype=np.uint8)
            write_mask_jpg(out_path, ones01)

    print(f"Wrote frames frame_0000000000.jpg → frame_{end_frame:010d}.jpg")


if __name__ == "__main__":
    main()
