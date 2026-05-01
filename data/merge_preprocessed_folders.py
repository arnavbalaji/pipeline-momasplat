"""
Merge two mutually exclusive preprocessed folders into a single unified folder.

Each preprocessed folder is the output of generate_initial_video_parallel.sh and
contains:
  - start_end_frames.json              (local per-demo frame indices)
  - global_start_end_frames.json       (accumulated global indices into merged.mp4)
  - il_frames_padded/demo_*/           (per-demo frame dirs, locally indexed from 0)
  - videos/demo_*.mp4                  (per-demo video files)

Optionally (produced by run_segmentation.py):
  - {gsam_data_dir}/merged_demos_{i}/ (globally-indexed flat dirs per object;
                                        gsam_data_dir is il_frames_padded/ by default
                                        or the folder root if set in config)
  - {gsam_data_dir}/merged_demos_combined/ (globally-indexed combined masks)
  - scene_colmap/scene_masks/          (globally-indexed inverted masks for wild-gaussians)

The merged output folder contains:
  - meta.json                          (maps each merged demo → source folder + original name)
  - start_end_frames.json              (merged, demos renamed if needed)
  - global_start_end_frames.json       (A unchanged; B entries offset by A's total frames)
  - il_frames_padded/demo_*/           (symlinks → original source demo dirs)
  - videos/demo_*.mp4                  (symlinks → original source video files)
  - merged.mp4                         (A + B merged.mp4 concatenated via ffmpeg)
  - il_frames_padded/merged_demos_{i}/ (A frames as-is + B frames offset-renamed, per object found)
  - il_frames_padded/merged_demos_combined/ (same for combined masks)
  - scene_colmap/scene_masks/          (same for scene masks)
  - shared_frames_merged/              (same; epic-fields COLMAP frame cache — also shared_frames_merged_cropped/ if present)

Frame files inside il_frames_padded/demo_*/ use LOCAL (0-based) indices, so
directory-level symlinks suffice.  merged_demos_* and scene_masks use GLOBAL indices,
so their files are copied with B's filenames shifted by A's total frame count (offset).

merged.mp4 is required by run_segmentation.py and run_scene_gsplat_with_gsam.py.
If either folder lacks a merged.mp4, a warning is printed and merged.mp4 is skipped.
Use --skip_merged_video to suppress the concatenation even when both files exist.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from natsort import natsorted


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def _write_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def _demo_numeric_idx(name: str) -> int | None:
    """Return the trailing integer from 'demo_N', or None if pattern doesn't match."""
    m = re.fullmatch(r"demo_(\d+)", name)
    return int(m.group(1)) if m else None


def _build_rename_map(names_a: list[str], names_b: list[str]) -> dict[str, str]:
    """
    Return a mapping {old_b_name: new_b_name} so that no name in B clashes with A.

    Strategy:
    - If there are no conflicts at all, the map is identity (keep original names).
    - If there are conflicts, remap ALL of B's demo_N demos sequentially starting
      after max(A's numeric indices) + 1.
    - Non-demo_N names that don't conflict are kept as-is.
    - Non-demo_N names that DO conflict raise an error.
    """
    set_a = set(names_a)
    conflicts = set(names_b) & set_a

    if not conflicts:
        return {n: n for n in names_b}

    non_numeric_conflicts = [n for n in conflicts if _demo_numeric_idx(n) is None]
    if non_numeric_conflicts:
        raise ValueError(
            f"Demo name conflicts that cannot be auto-resolved: {non_numeric_conflicts}. "
            "Use --demo_names_b to select a non-conflicting subset or rename demos manually."
        )

    a_indices = [_demo_numeric_idx(n) for n in names_a if _demo_numeric_idx(n) is not None]
    next_idx = (max(a_indices) + 1) if a_indices else 0

    rename_map = {}
    for name in natsorted(names_b):
        if _demo_numeric_idx(name) is not None:
            rename_map[name] = f"demo_{next_idx}"
            next_idx += 1
        else:
            rename_map[name] = name

    return rename_map


def _concat_videos(videos: list[Path] | tuple[Path, Path], out_path: Path):
    """Concatenate video files using ffmpeg stream-copy (no re-encode).

    Accepts either a list of Path objects or a (video_a, video_b) pair for
    backwards compatibility.
    """
    if isinstance(videos, tuple) and len(videos) == 2:
        videos = list(videos)

    def ff_escape(p: str) -> str:
        return p.replace("\\", "\\\\").replace("'", r"\'")

    with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt",
                                     encoding="utf-8") as tf:
        for v in videos:
            tf.write(f"file '{ff_escape(str(v))}'\n")
        concat_list = tf.name

    cmd = ["ffmpeg", "-y", "-f", "concat", "-safe", "0",
           "-i", concat_list, "-c", "copy", str(out_path)]
    print(f"  Running: {' '.join(cmd)}")
    result = subprocess.run(cmd)
    os.unlink(concat_list)
    if result.returncode != 0:
        print(f"  Warning: ffmpeg exited with code {result.returncode}. "
              "merged.mp4 may be incomplete.")
    else:
        print(f"  merged.mp4 → {out_path}")


def _make_symlink(target: Path, link: Path):
    """Create a symlink at `link` pointing to `target` (absolute)."""
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.exists() or link.is_symlink():
        link.unlink()
    os.symlink(target.resolve(), link)


def _compute_demo_segments(global_json: dict) -> dict[str, tuple[int, int]]:
    """
    Compute (seg_start, seg_end_exclusive) for each demo in global_json.

    Each demo's segment starts at the previous demo's demo_end (or 0 for the
    first demo) and ends at this demo's demo_end.
    """
    all_demos = natsorted(global_json.keys())
    segments = {}
    for i, demo in enumerate(all_demos):
        seg_start = global_json[all_demos[i - 1]][3] if i > 0 else 0
        seg_end = global_json[demo][3]
        segments[demo] = (seg_start, seg_end)
    return segments



def _merge_global_index_dir(src_a: Path, src_b: Path, dst: Path,
                             offset: int,
                             remap_a: list | None = None,
                             remap_b: list | None = None):
    """
    Merge two globally-indexed flat image directories into dst.

    When remap_a / remap_b are None (no subset selection), ALL files are symlinked
    with B's frame numbers incremented by `offset` (original behaviour).

    When remap lists are provided, only frames falling inside the selected demo
    segments are symlinked, and their indices are remapped to be contiguous.
    Each remap entry is (src_start, src_end_exclusive, shift) where
    dst_idx = src_idx - shift.  For folder B, `offset` is added on top.
    """
    dst.mkdir(parents=True, exist_ok=True)
    frame_re = re.compile(r"^(\d{6})(\..+)$")

    def _remap_idx(idx: int, remap: list | None, extra_offset: int) -> int | None:
        if remap is None:
            return idx + extra_offset
        for src_start, src_end, shift in remap:
            if src_start <= idx < src_end:
                return idx - shift + extra_offset
        return None   # outside all selected ranges → skip

    def _link_dir(src: Path, remap: list | None, extra_offset: int):
        if not src.is_dir():
            return
        for f in src.iterdir():
            if not f.is_file():
                continue
            m = frame_re.match(f.name)
            if m:
                new_idx = _remap_idx(int(m.group(1)), remap, extra_offset)
                if new_idx is None:
                    continue
                new_name = f"{new_idx:06d}{m.group(2)}"
            else:
                new_name = f.name
            _make_symlink(f, dst / new_name)

    _link_dir(src_a, remap_a, 0)
    _link_dir(src_b, remap_b, offset)


# ---------------------------------------------------------------------------
# Main merge logic
# ---------------------------------------------------------------------------

def merge(folder_a: Path, folder_b: Path, out_dir: Path,
          demo_names_a: list[str] | None, demo_names_b: list[str] | None,
          overwrite: bool, skip_merged_video: bool = False):

    folder_a = folder_a.resolve()
    folder_b = folder_b.resolve()
    out_dir = out_dir.resolve()

    # --- Validate inputs ---
    for folder, label in [(folder_a, "folder_a"), (folder_b, "folder_b")]:
        if not folder.is_dir():
            sys.exit(f"Error: {label} does not exist or is not a directory: {folder}")
        for fname in ("start_end_frames.json", "global_start_end_frames.json"):
            if not (folder / fname).exists():
                sys.exit(f"Error: {fname} not found in {label}: {folder}")

    if out_dir.exists() and not overwrite:
        sys.exit(
            f"Error: out_dir already exists: {out_dir}\n"
            "Use --overwrite to replace it."
        )

    # --- Load meta JSONs ---
    local_a = _load_json(folder_a / "start_end_frames.json")
    local_b = _load_json(folder_b / "start_end_frames.json")
    global_a = _load_json(folder_a / "global_start_end_frames.json")
    global_b = _load_json(folder_b / "global_start_end_frames.json")

    # --- Select demos to include ---
    if demo_names_a is not None:
        missing = set(demo_names_a) - set(local_a)
        if missing:
            sys.exit(f"Error: demo_names_a contains demos not in folder_a: {missing}")
        names_a = demo_names_a
    else:
        names_a = natsorted(local_a.keys())

    if demo_names_b is not None:
        missing = set(demo_names_b) - set(local_b)
        if missing:
            sys.exit(f"Error: demo_names_b contains demos not in folder_b: {missing}")
        names_b = demo_names_b
    else:
        names_b = natsorted(local_b.keys())

    # --- Resolve naming conflicts ---
    rename_map = _build_rename_map(names_a, names_b)
    renamed_names_b = [rename_map[n] for n in names_b]

    # --- Compute offset and demo filters ---
    # offset = total frame count of folder_a's merged.mp4 (always the full video).
    # merged.mp4 is always the concat of both source merged.mp4 files, so global
    # indices are: A original, B original + offset.
    # Only merged_demos_* is filtered to selected demos; scene_masks and
    # shared_frames are copied in full (they index into the full merged.mp4).
    subset_a = demo_names_a is not None
    subset_b = demo_names_b is not None

    a_all_demo_ends = [global_a[n][3] for n in global_a]
    if not a_all_demo_ends:
        sys.exit("Error: no global_start_end_frames entries found in folder_a")
    offset = max(a_all_demo_ends)
    print(f"Global frame offset for folder_b: {offset}")

    # Build zero-shift filter lists for merged_demos_* (filter to selected demo
    # frame ranges but keep original indices).
    if subset_a:
        segments_a = _compute_demo_segments(global_a)
        filter_a = [(segments_a[d][0], segments_a[d][1], 0) for d in natsorted(names_a)]
    else:
        filter_a = None

    if subset_b:
        segments_b = _compute_demo_segments(global_b)
        filter_b = [(segments_b[d][0], segments_b[d][1], 0) for d in natsorted(names_b)]
    else:
        filter_b = None

    # --- Build merged JSON dicts ---
    merged_local = {}
    merged_global = {}
    meta = {}

    for orig in names_a:
        merged_local[orig] = local_a[orig]
        if orig in global_a:
            merged_global[orig] = global_a[orig]
        else:
            print(f"  Warning: {orig} missing from folder_a/global_start_end_frames.json")
        meta[orig] = {"source_folder": str(folder_a), "original_demo": orig}

    for orig, renamed in zip(names_b, renamed_names_b):
        merged_local[renamed] = local_b[orig]
        if orig in global_b:
            entry = global_b[orig]
            merged_global[renamed] = [entry[0] + offset, entry[1] + offset,
                                       entry[2] + offset, entry[3] + offset]
        else:
            print(f"  Warning: {orig} missing from folder_b/global_start_end_frames.json")
        meta[renamed] = {"source_folder": str(folder_b), "original_demo": orig}

    # --- Merge metadata.json (nav/man classification) ---
    merged_metadata = {"nav": [], "man": []}
    for folder, folder_names, folder_rename in [
        (folder_a, names_a, {n: n for n in names_a}),
        (folder_b, names_b, rename_map),
    ]:
        md_path = folder / "metadata.json"
        if md_path.exists():
            md = _load_json(md_path)
            nav_set = set(md.get("nav", []))
            for orig in folder_names:
                renamed = folder_rename[orig]
                if orig in nav_set:
                    merged_metadata["nav"].append(renamed)
                else:
                    merged_metadata["man"].append(renamed)
        else:
            # No metadata — default all to man
            for orig in folder_names:
                renamed = folder_rename[orig]
                merged_metadata["man"].append(renamed)
            print(f"  Warning: {md_path} not found, defaulting all demos to 'man'")

    # --- Write JSON outputs ---
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(out_dir / "meta.json", meta)
    _write_json(out_dir / "metadata.json", merged_metadata)
    _write_json(out_dir / "start_end_frames.json", merged_local)
    _write_json(out_dir / "global_start_end_frames.json", merged_global)
    print(f"Wrote meta.json, metadata.json, start_end_frames.json, global_start_end_frames.json → {out_dir}")

    # --- Symlink il_frames_padded per-demo dirs (locally indexed) ---
    il_out = out_dir / "il_frames_padded"
    il_out.mkdir(exist_ok=True)

    def _link_demo_dir(src_folder: Path, orig: str, merged: str):
        src = src_folder / "il_frames_padded" / orig
        if not src.exists():
            print(f"  Warning: il_frames_padded/{orig} not found in {src_folder}, skipping symlink")
            return
        _make_symlink(src, il_out / merged)
        print(f"  il_frames_padded/{merged} → {src}")

    for orig in names_a:
        _link_demo_dir(folder_a, orig, orig)
    for orig, renamed in zip(names_b, renamed_names_b):
        _link_demo_dir(folder_b, orig, renamed)

    # --- Merge globally-indexed flat dirs (merged_demos_* and merged_demos_combined) ---
    # These may live either at {folder}/il_frames_padded/ (default gsam_data_dir)
    # or directly at {folder}/ root (when gsam_data_dir = input_dir in config).
    # We scan both locations and preserve the same relative placement in out_dir.
    def _is_merged_demos_dir(name: str) -> bool:
        return name.startswith("merged_demos_") or name == "merged_demos_combined"

    # Build set of (relative_parent, dname) pairs across both source folders
    global_flat_dirs: set[tuple[Path, str]] = set()
    for folder in (folder_a, folder_b):
        for search_parent in (Path("."), Path("il_frames_padded")):
            base = folder / search_parent
            if base.is_dir():
                for d in base.iterdir():
                    if d.is_dir() and _is_merged_demos_dir(d.name):
                        global_flat_dirs.add((search_parent, d.name))

    for rel_parent, dname in natsorted(global_flat_dirs, key=lambda x: str(x)):
        src_a = folder_a / rel_parent / dname
        src_b = folder_b / rel_parent / dname
        dst   = out_dir / rel_parent / dname
        present = [str(p) for p in (src_a, src_b) if p.exists()]
        absent  = [str(p) for p in (src_a, src_b) if not p.exists()]
        if absent:
            print(f"  Note: {rel_parent}/{dname} exists in {present} but not in {absent} — "
                  "merging what is available")
        # Each sub-dir inside merged_demos_* is also globally indexed
        all_subdirs: set[str] = set()
        for src in (src_a, src_b):
            if src.is_dir():
                all_subdirs.update(d.name for d in src.iterdir() if d.is_dir())
        for subdir in natsorted(all_subdirs):
            print(f"  Merging {rel_parent}/{dname}/{subdir} ...")
            _merge_global_index_dir(
                src_a / subdir if src_a.is_dir() else src_a,
                src_b / subdir if src_b.is_dir() else src_b,
                dst / subdir,
                offset,
                remap_a=filter_a,
                remap_b=filter_b,
            )

    # --- Merge scene_colmap/scene_masks (globally indexed) ---
    sm_a = folder_a / "scene_colmap" / "scene_masks"
    sm_b = folder_b / "scene_colmap" / "scene_masks"
    if sm_a.exists() or sm_b.exists():
        present = [str(p) for p in (sm_a, sm_b) if p.exists()]
        absent  = [str(p) for p in (sm_a, sm_b) if not p.exists()]
        if absent:
            print(f"  Note: scene_colmap/scene_masks exists in {present} but not in {absent} — "
                  "merging what is available")
        dst_sm = out_dir / "scene_colmap" / "scene_masks"
        print(f"  Merging scene_colmap/scene_masks ...")
        _merge_global_index_dir(sm_a, sm_b, dst_sm, offset,
                                remap_a=None, remap_b=None)

    # --- Merge shared_frames_* dirs (globally indexed, flat, at root level) ---
    # Produced by epic-fields demo.py (--shared_frames_dir).
    # Naming: shared_frames_merged/ or shared_frames_merged_cropped/
    shared_dirs: set[str] = set()
    for folder in (folder_a, folder_b):
        for d in folder.iterdir():
            if d.is_dir() and d.name.startswith("shared_frames_"):
                shared_dirs.add(d.name)

    for dname in natsorted(shared_dirs):
        src_a = folder_a / dname
        src_b = folder_b / dname
        present = [str(p) for p in (src_a, src_b) if p.exists()]
        absent  = [str(p) for p in (src_a, src_b) if not p.exists()]
        if absent:
            print(f"  Note: {dname} exists in {present} but not in {absent} — "
                  "merging what is available")
        print(f"  Merging {dname} ...")
        _merge_global_index_dir(src_a, src_b, out_dir / dname, offset,
                                remap_a=None, remap_b=None)

    # --- Symlink videos ---
    vid_out = out_dir / "videos"
    vid_out.mkdir(exist_ok=True)

    def _link_video(src_folder: Path, orig: str, merged: str):
        for ext in (".mp4", ".avi"):
            src = src_folder / "videos" / f"{orig}{ext}"
            if src.exists():
                _make_symlink(src, vid_out / f"{merged}{ext}")
                print(f"  videos/{merged}{ext} → {src}")
                return
        print(f"  Warning: no video file for {orig} in {src_folder}/videos/, skipping")

    for orig in names_a:
        _link_video(folder_a, orig, orig)
    for orig, renamed in zip(names_b, renamed_names_b):
        _link_video(folder_b, orig, renamed)

    # --- Create merged.mp4 ---
    # Always concat source merged.mp4 files (even in subset mode) so that
    # global frame indices remain valid.
    if not skip_merged_video:
        vid_a = folder_a / "merged.mp4"
        vid_b = folder_b / "merged.mp4"
        if not vid_a.exists():
            print(f"  Warning: {folder_a}/merged.mp4 not found, skipping merged.mp4 concatenation")
        elif not vid_b.exists():
            print(f"  Warning: {folder_b}/merged.mp4 not found, skipping merged.mp4 concatenation")
        else:
                _concat_videos([vid_a, vid_b], out_dir / "merged.mp4")

    # --- Summary ---
    total = len(names_a) + len(names_b)
    print(f"\nMerge complete: {total} demos → {out_dir}")
    print(f"  From folder_a ({folder_a.name}): {names_a}")
    print(f"  From folder_b ({folder_b.name}): {names_b} → renamed {renamed_names_b}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Merge two mutually exclusive preprocessed folders via symlinks + meta JSON.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("folder_a", type=Path, help="First preprocessed folder")
    parser.add_argument("folder_b", type=Path, help="Second preprocessed folder")
    parser.add_argument("--out_dir", type=Path, required=True, help="Output directory")
    parser.add_argument("--demo_names_a", nargs="+", default=None,
                        help="Subset of demos from folder_a to include (default: all)")
    parser.add_argument("--demo_names_b", nargs="+", default=None,
                        help="Subset of demos from folder_b to include (default: all)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Overwrite out_dir if it already exists")
    parser.add_argument("--skip_merged_video", action="store_true",
                        help="Skip concatenating merged.mp4 (e.g. if ffmpeg is unavailable)")
    args = parser.parse_args()

    merge(args.folder_a, args.folder_b, args.out_dir,
          args.demo_names_a, args.demo_names_b, args.overwrite, args.skip_merged_video)


if __name__ == "__main__":
    main()
