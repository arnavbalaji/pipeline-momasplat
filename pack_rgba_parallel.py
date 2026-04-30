#!/usr/bin/env python3
"""
Pack RGB images with corresponding masks as alpha channel and save as RGBA PNGs.
Parallel version of pack_rgba.py using concurrent.futures.ProcessPoolExecutor.

Usage:
  python scripts/pack_rgba_parallel.py \
    --images-dir batch_003/images \
    --masks-dir  batch_003/masks  \
    --output-dir batch_003/images_rgba \
    --workers 16

Requires: Pillow
  pip install Pillow
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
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
    parser = argparse.ArgumentParser(
        description="Pack masks as alpha into RGBA images (parallel)"
    )
    parser.add_argument("--images-dir", type=Path, required=True, help="Directory with RGB images")
    parser.add_argument("--masks-dir", type=Path, required=True, help="Directory with mask images")
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Directory to save RGBA PNGs"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Overwrite existing outputs if present"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=16,
        help="Number of worker processes (default: 16)",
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
    stats = {"matched": 0, "skipped": 0, "errors": 0}

    # Pre-filter: resolve mask lookup and overwrite check before submitting to pool
    work_items: List[Tuple[Path, Path, Path]] = []
    for img_path in images:
        stem = img_path.stem
        mask_path = mask_index.get(stem)
        if mask_path is None:
            print(f"[WARN] No mask for {img_path.name}; skipping")
            stats["skipped"] += 1
            continue

        out_path = output_dir / f"{stem}.png"
        if out_path.exists() and not args.overwrite:
            print(f"[INFO] Exists, skipping (use --overwrite): {out_path}")
            stats["matched"] += 1
            continue

        work_items.append((img_path, mask_path, out_path))

    n_submit = len(work_items)
    print(
        f"[INFO] {total} images found | "
        f"{stats['skipped']} no-mask skips | "
        f"{stats['matched']} already-exist skips | "
        f"{n_submit} to process | "
        f"workers={args.workers}"
    )

    if n_submit == 0:
        print(f"Done. Images: {total}, Saved/Existing: {stats['matched']}, Skipped: {stats['skipped']}")
        return 0

    futures_map: Dict[Future, Path] = {}

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for img_path, mask_path, out_path in work_items:
            future = executor.submit(pack_single, img_path, mask_path, out_path)
            futures_map[future] = img_path

        completed = 0
        for future in as_completed(futures_map):
            src_path = futures_map[future]
            completed += 1
            try:
                future.result()
                stats["matched"] += 1
            except Exception as exc:
                stats["errors"] += 1
                print(f"[ERROR] Failed {src_path.name}: {exc}", file=sys.stderr)

            if completed % 50 == 0 or completed == n_submit:
                print(f"Processed {completed}/{n_submit}...")

    total_skipped = stats["skipped"] + stats["errors"]
    print(
        f"Done. Images: {total}, "
        f"Saved/Existing: {stats['matched']}, "
        f"Skipped/Errors: {total_skipped}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
