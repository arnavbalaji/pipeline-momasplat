#!/usr/bin/env python3
"""
Pack RGB images with corresponding masks as alpha channel and save as RGBA PNGs.

- Images directory: /path/to/images (e.g., batch_003/images)
- Masks directory: /path/to/masks  (e.g., batch_003/masks)
- Output directory: /path/to/images_rgba (will be created)

Matching strategy:
- For each image, look for a mask with the same stem (filename without extension).
- If not found, skip and warn.
- Mask is resized to match the image using NEAREST to preserve labels.

Usage:
  python scripts/pack_rgba.py \
    --images-dir batch_003/images \
    --masks-dir batch_003/masks \
    --output-dir batch_003/images_rgba

Requires: Pillow
  pip install Pillow
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image

SUPPORTED_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SUPPORTED_MASK_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def build_mask_index(mask_dir: Path) -> Dict[str, Path]:
    """Create a mapping from filename stem -> mask path."""
    index: Dict[str, Path] = {}
    for p in mask_dir.iterdir():
        if p.is_file() and p.suffix.lower() in SUPPORTED_MASK_EXTS:
            index[p.stem] = p
    return index


def find_images(images_dir: Path) -> List[Path]:
    files: List[Path] = []
    for p in images_dir.iterdir():
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMG_EXTS:
            files.append(p)
    return sorted(files)


def to_alpha_band(mask_img: Image.Image, size: Tuple[int, int]) -> Image.Image:
    """Convert any mask to an 8-bit L alpha band of the requested size.

    - Ensures grayscale (L)
    - Resizes with NEAREST
    - If mask has an alpha itself, we ignore it and use luminance
    """
    if mask_img.mode not in ("L", "LA"):
        mask_img = mask_img.convert("L")
    else:
        # Drop alpha if present
        if mask_img.mode == "LA":
            mask_img = mask_img.getchannel(0)
    if mask_img.size != size:
        mask_img = mask_img.resize(size, resample=Image.NEAREST)
    return mask_img


def pack_single(image_path: Path, mask_path: Path, out_path: Path) -> None:
    # Load
    img = Image.open(image_path).convert("RGBA")
    mask = Image.open(mask_path)

    # Prepare alpha
    alpha = to_alpha_band(mask, img.size)

    # Apply alpha
    img.putalpha(alpha)

    # Ensure parent exists
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Pack masks as alpha into RGBA images")
    parser.add_argument("--images-dir", type=Path, required=True, help="Directory with RGB images")
    parser.add_argument("--masks-dir", type=Path, required=True, help="Directory with mask images")
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Directory to save RGBA PNGs"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Overwrite existing outputs if present"
    )

    args = parser.parse_args()

    images_dir: Path = args.images_dir
    masks_dir: Path = args.masks_dir
    output_dir: Path = args.output_dir

    if not images_dir.exists() or not images_dir.is_dir():
        print(f"[ERROR] Images dir not found: {images_dir}", file=sys.stderr)
        return 1
    if not masks_dir.exists() or not masks_dir.is_dir():
        print(f"[ERROR] Masks dir not found: {masks_dir}", file=sys.stderr)
        return 1
    output_dir.mkdir(parents=True, exist_ok=True)

    images = find_images(images_dir)
    mask_index = build_mask_index(masks_dir)

    if not images:
        print("[WARN] No images found.")
        return 0

    total = len(images)
    matched = 0
    skipped = 0
    for i, img_path in enumerate(images, 1):
        stem = img_path.stem
        mask_path = mask_index.get(stem)
        if mask_path is None:
            print(f"[WARN] No mask for {img_path.name}; skipping")
            skipped += 1
            continue

        out_name = f"{stem}.png"  # ensure RGBA preserved
        out_path = output_dir / out_name
        if out_path.exists() and not args.overwrite:
            print(f"[INFO] Exists, skipping (use --overwrite): {out_path}")
            matched += 1
            continue

        try:
            pack_single(img_path, mask_path, out_path)
            matched += 1
            if i % 50 == 0 or i == total:
                print(f"Processed {i}/{total}...")
        except Exception as e:
            print(f"[ERROR] Failed {img_path.name} with {e}", file=sys.stderr)
            skipped += 1

    print(f"Done. Images: {total}, Saved/Existing: {matched}, Skipped: {skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
