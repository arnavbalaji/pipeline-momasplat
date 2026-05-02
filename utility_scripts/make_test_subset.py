#!/usr/bin/env python3
"""
Create per-viewpoint test subsets of merged_demos_<idx>/ with N frames each.

For each viewpoint listed in <root>/vggt_demo_names_<view>.json, picks N evenly-
spaced frames from merged_demos_<idx>/rgb/ that belong to that viewpoint's demos
(determined via the symlink targets) and symlinks rgb / masks_<idx> /
masked_rgb_<idx> / images_rgba_<idx> for those frames into:

  <root>/il_frames_padded_test_<view>/merged_demos_<idx>/{rgb,masks_X,masked_rgb_X,images_rgba_X}/

The reference frame (from <root>/.reference_indices_per_view.json) is always
included if present, so VGGT's --reference_frame_idx still resolves.

Also creates an `all_views` subset that samples N frames across all man+nav demos.

Usage:
  python utility_scripts/make_test_subset.py \
      --root-dir /mnt/efs/drawer_data_merged_processed \
      --object-index 0 \
      --n-frames 50
"""
import argparse
import json
import os
import sys
from pathlib import Path
from collections import defaultdict


def build_symlink_lookup(merged_rgb_dir):
    """{global_filename: demo_name} from symlink targets."""
    out = {}
    if not merged_rgb_dir.exists():
        return out
    for entry in os.listdir(merged_rgb_dir):
        full = merged_rgb_dir / entry
        if not full.is_symlink():
            continue
        target = os.readlink(full)
        parts = Path(target).parts
        try:
            i = parts.index("il_frames_padded")
            demo = parts[i + 1]
            out[entry] = demo
        except (ValueError, IndexError):
            continue
    return out


def evenly_spaced(items, n, must_include=()):
    """Return n evenly-spaced items from a sorted list, ensuring every item in `must_include` is present.

    `must_include` is an iterable of items that must end up in the final pick.
    """
    must_include = [m for m in (must_include or ()) if m in items]
    if not items:
        return []
    if n >= len(items):
        return list(items)
    step = (len(items) - 1) / (n - 1)
    picked = [items[round(i * step)] for i in range(n)]
    picked = list(dict.fromkeys(picked))
    # Force-include every required frame, replacing the closest-index existing pick each time.
    for must in must_include:
        if must in picked:
            continue
        idx_must = items.index(must)
        # Don't displace another must-include — only displace a regular pick.
        regular = [k for k, v in enumerate(picked) if v not in must_include]
        if not regular:
            picked.append(must)  # fallback — exceeds n by one slot
            continue
        replace_at = min(regular, key=lambda k: abs(items.index(picked[k]) - idx_must))
        picked[replace_at] = must
    return picked


def materialize(global_filename, src_merged, dst_merged, obj_idx):
    """For one global frame, symlink rgb + masks_<idx> + masked_rgb_<idx> + images_rgba_<idx>."""
    n_linked = 0
    for sub in ["rgb", f"masks_{obj_idx}", f"masked_rgb_{obj_idx}", f"images_rgba_{obj_idx}"]:
        src = src_merged / sub / global_filename
        if not src.exists() and not src.is_symlink():
            continue
        dst_sub = dst_merged / sub
        dst_sub.mkdir(parents=True, exist_ok=True)
        dst = dst_sub / global_filename
        if dst.exists() or dst.is_symlink():
            continue
        # Resolve to the underlying file so the test dir is portable even if the merged
        # dir's symlinks change. Use absolute paths.
        try:
            target = os.readlink(src) if src.is_symlink() else str(src.resolve())
            os.symlink(target, dst)
            n_linked += 1
        except OSError as e:
            print(f"  [warn] symlink failed for {global_filename}/{sub}: {e}")
    return n_linked


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root-dir", required=True)
    p.add_argument("--object-index", type=int, default=0)
    p.add_argument("--n-frames", type=int, default=50)
    p.add_argument("--force", action="store_true",
                   help="Overwrite existing test subset directories.")
    args = p.parse_args()

    root = Path(args.root_dir).resolve()
    if not root.exists():
        sys.exit(f"root_dir does not exist: {root}")

    src_merged = root / "il_frames_padded" / f"merged_demos_{args.object_index}"
    if not src_merged.exists():
        sys.exit(f"Source merged dir not found: {src_merged}")

    rgb_dir = src_merged / "rgb"
    file_to_demo = build_symlink_lookup(rgb_dir)
    if not file_to_demo:
        sys.exit(f"No symlinks under {rgb_dir} — cannot determine which frames belong to which demo.")
    print(f"[test] Symlink map: {len(file_to_demo)} frames across {len(set(file_to_demo.values()))} demos.")

    # Group frames by demo, sort by global filename.
    by_demo = defaultdict(list)
    for fname, demo in file_to_demo.items():
        by_demo[demo].append(fname)
    for demo in by_demo:
        by_demo[demo].sort()

    # Resolved references — pin the reference frame into each viewpoint's subset.
    ref_path = root / ".reference_indices_per_view.json"
    refs_by_view = {}
    if ref_path.exists():
        ref_data = json.load(open(ref_path))
        for view, rec in ref_data.items():
            if rec.get("global_frame"):
                refs_by_view[view] = rec["global_frame"]

    # Discover per-viewpoint demo lists from the vggt_demo_names files.
    view_demo_files = sorted(root.glob("vggt_demo_names_*.json"))
    if not view_demo_files:
        sys.exit(f"No vggt_demo_names_*.json under {root} — run generate_obj_configs.py first.")

    summary = []
    for f in view_demo_files:
        view = f.stem.replace("vggt_demo_names_", "")
        demos = json.load(open(f))
        # Frames in this viewpoint's demo set (sorted).
        candidate_frames = sorted(fn for fn, d in file_to_demo.items() if d in demos)
        if not candidate_frames:
            print(f"[test] {view}: no frames matched in merged_demos — skipping.")
            continue
        # Any all_views* variant pins every per-viewpoint reference; per-viewpoint includes its own.
        if view.startswith("all_views"):
            must = list(refs_by_view.values())
        elif view in refs_by_view:
            must = [refs_by_view[view]]
        else:
            must = []
        picked = evenly_spaced(candidate_frames, args.n_frames, must_include=must)
        print(f"[test] {view}: picked {len(picked)} of {len(candidate_frames)} frames "
              f"(refs pinned: {must or '—'})")

        dst_subdir = root / f"il_frames_padded_test_{view}" / f"merged_demos_{args.object_index}"
        if dst_subdir.exists() and not args.force:
            print(f"  [skip] {dst_subdir} already exists. Use --force to overwrite.")
            continue
        if dst_subdir.exists() and args.force:
            import shutil
            shutil.rmtree(dst_subdir)

        n_total = 0
        for fname in picked:
            n_total += materialize(fname, src_merged, dst_subdir, args.object_index)
        print(f"  [ok] {dst_subdir}: {n_total} symlinks across rgb/masks/masked_rgb/images_rgba")
        summary.append((view, dst_subdir, len(picked)))

    print(f"\n[test] Done. {len(summary)} viewpoint subsets ready:")
    for view, path, n in summary:
        print(f"  {view}: {n} frames -> {path}")
    print(f"\n[test] To use, set `paths.il_frames_subdir: il_frames_padded_test_<view>` in the obj config "
          f"(or pass `--test` to generate_obj_configs.py if that flag is wired in).")


if __name__ == "__main__":
    main()
