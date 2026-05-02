#!/usr/bin/env python3
"""
Resolve per-viewpoint VGGT reference frame indices from <root>/data_params.json.

Given a processed dataset:
- Reads <root>/data_params.json (`reference_index`: {demo_name: local_frame_filename}).
- Reads <root>/metadata.json (rich format) to map demos -> viewpoint.
- For each viewpoint represented in metadata, finds the demo (if any) that has
  a reference index entry, and reports the local frame filename.
- Prompts the user (or honors --missing-policy / --reference flags) for any
  viewpoint without a resolved reference.

Output: writes <root>/.reference_indices_per_view.json with per-viewpoint
records of the form:
  {
    "view1": {"status": "skipped",        "demo": null,    "local_frame": null,  "global_frame": null},
    "view2": {"status": "resolved_local", "demo": "demo_5", "local_frame": "000438.png", "global_frame": null},
    "view3": {"status": "missing",        "demo": null,    "local_frame": null,  "global_frame": null}
  }

`global_frame` is intentionally left null here — the local→global conversion
is a separate step (filename in <obj_model_root>/images/ uses global numbering;
this script only resolves the local form recorded in data_params.json).
"""
import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path


def load_metadata(path):
    """Return (view_of, task_of) dicts mapping demo -> viewpoint and demo -> task_type."""
    md = json.load(open(path))
    if isinstance(md.get("demos"), dict):
        view_of, task_of = {}, {}
        for demo, entry in md["demos"].items():
            if isinstance(entry, dict):
                view_of[demo] = entry.get("viewpoint", "default")
                task_of[demo] = entry.get("task_type", "man")
            else:
                view_of[demo] = "default"
                task_of[demo] = "man"
        return view_of, task_of
    return {}, {}  # flat format has no per-demo viewpoint info


def load_data_params(path):
    if not path.exists():
        return {}
    return json.load(open(path)).get("reference_index", {})


def load_global_start_end(path):
    """Return {demo: [g_man_start, g_man_end, g_nav_end, g_end_exclusive]}.

    Per documentation.md§Data Conventions:
      `global_start_end_frames.json` maps demo names to
      `[man_start, man_end, nav_end, end_exclusive]`.
    """
    if not path.exists():
        return {}
    return json.load(open(path))


def local_to_global_filename(local_filename, demo, local_se, global_se):
    """Convert a local PNG filename to a global filename via global_start_end_frames math.

    Note: merge_demos_parallel.py uses a hybrid placement scheme that diverges
    from this math when demos are skipped between iterations. Prefer
    `lookup_global_filename_via_symlinks` for the actual filename in
    `merged_demos_<idx>/rgb/`. This function is kept as a fallback for cases
    where the merged dir isn't available.
    """
    if demo not in local_se or demo not in global_se:
        raise KeyError(f"{demo} missing from start_end_frames JSON(s)")
    local_idx = int(local_filename.split(".")[0])
    offset = global_se[demo][0] - local_se[demo][0]
    return f"{local_idx + offset:06d}.png", local_idx + offset


def build_symlink_lookup(merged_rgb_dir):
    """Walk merged_demos_<idx>/rgb/ symlinks, return {(demo, local_filename): global_filename}."""
    if not merged_rgb_dir.exists():
        return {}
    import os
    out = {}
    for entry in os.listdir(merged_rgb_dir):
        full = merged_rgb_dir / entry
        if not full.is_symlink():
            continue
        target = os.readlink(full)
        parts = Path(target).parts
        try:
            i = parts.index("il_frames_padded")
            demo = parts[i + 1]
            local = parts[-1]
            out[(demo, local)] = entry
        except (ValueError, IndexError):
            continue
    return out


def lookup_global_filename_via_symlinks(local_filename, demo, symlink_map):
    """Direct lookup of the global filename in merged_demos_<idx>/rgb/. Returns None if not found."""
    return symlink_map.get((demo, local_filename))


def resolve_per_viewpoint(view_of, reference_index):
    """Group the reference_index entries by viewpoint.

    Returns a dict {viewpoint: [(demo, local_frame), ...]}. Multiple demos in
    the same viewpoint with reference indices end up as a list (caller picks one).
    """
    by_view = defaultdict(list)
    orphans = []  # demos in data_params but not in metadata
    for demo, local_frame in reference_index.items():
        view = view_of.get(demo)
        if view is None:
            orphans.append(demo)
            continue
        by_view[view].append((demo, local_frame))
    return dict(by_view), orphans


def parse_inline_reference(s):
    """Parse a CLI --reference token: 'view=demo=frame_filename'."""
    parts = s.split("=", 2)
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            f"Bad --reference {s!r}; expected VIEW=DEMO=FILENAME (e.g. view1=demo_0=000123.png)")
    return parts[0], parts[1], parts[2]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root-dir", required=True)
    p.add_argument("--missing-policy", choices=["prompt", "skip", "error", "last100"], default="prompt",
                   help="What to do when a viewpoint has no reference_index entry. Default: prompt. "
                        "'last100' picks the midpoint of the last 100 man-phase frames of the largest man demo "
                        "in the viewpoint (deterministic; no prompt).")
    p.add_argument("--reference", action="append", default=[], type=parse_inline_reference,
                   metavar="VIEW=DEMO=FILENAME",
                   help="Provide a reference for a viewpoint inline (repeatable). Bypasses prompt for that view.")
    p.add_argument("--output", default=None,
                   help="Output path. Default: <root>/.reference_indices_per_view.json")
    p.add_argument("--object-index", type=int, default=0,
                   help="Object index for locating merged_demos_<idx>/rgb/<global>.png to copy. Default: 0.")
    p.add_argument("--sanity-out", default=None,
                   help="Directory to copy reference frame PNGs for visual review. "
                        "Default: <root>/sam2_sanity_check/reference_frames_obj<idx>/")
    p.add_argument("--no-sanity-copy", action="store_true",
                   help="Skip copying reference frame PNGs into the sanity folder.")
    p.add_argument("--force", action="store_true", help="Overwrite existing output file.")
    args = p.parse_args()

    root = Path(args.root_dir).resolve()
    if not root.exists():
        sys.exit(f"root_dir does not exist: {root}")

    metadata_path = root / "metadata.json"
    if not metadata_path.exists():
        sys.exit(f"metadata.json not found at {metadata_path}")

    view_of, task_of = load_metadata(metadata_path)
    if not view_of:
        sys.exit("metadata.json is in flat format (no per-demo viewpoint info). "
                 "Reference indices are per-viewpoint — switch to the rich format.")

    reference_index = load_data_params(root / "data_params.json")
    if not reference_index:
        print(f"[ref] {root}/data_params.json missing or has no `reference_index` entries.")

    local_se = load_global_start_end(root / "start_end_frames.json")
    global_se = load_global_start_end(root / "global_start_end_frames.json")
    if not local_se or not global_se:
        print(f"[ref] WARNING: missing start_end_frames.json or global_start_end_frames.json; "
              f"math-fallback global_frame conversion will be unavailable.")

    merged_rgb = root / "il_frames_padded" / f"merged_demos_{args.object_index}" / "rgb"
    symlink_map = build_symlink_lookup(merged_rgb)
    if symlink_map:
        print(f"[ref] Symlink map built from {merged_rgb}: {len(symlink_map)} entries.")
    else:
        print(f"[ref] WARNING: {merged_rgb} not found or empty — falling back to global_start_end_frames math "
              f"(may diverge from actual merged_demos numbering).")

    # Iterate only viewpoints that contain at least one man demo. Nav demos are
    # unioned into every viewpoint's VGGT run upstream, so a nav-only viewpoint
    # doesn't need its own resolved reference frame.
    man_viewpoints = sorted({view_of[d] for d, t in task_of.items() if t == "man"})
    nav_only_views = sorted(set(view_of.values()) - set(man_viewpoints))
    print(f"[ref] Man viewpoints (resolving): {man_viewpoints}")
    if nav_only_views:
        print(f"[ref] Nav-only viewpoints (ignored — nav demos union into every man viewpoint): {nav_only_views}")
    viewpoints = man_viewpoints

    by_view, orphans = resolve_per_viewpoint(view_of, reference_index)
    if orphans:
        print(f"[ref] WARNING: data_params references demos not in metadata: {orphans}")

    inline = {v: (d, f) for v, d, f in args.reference}

    def _record(view, demo, local_frame, source, **extra):
        rec = {"status": "resolved_local", "demo": demo,
               "local_frame": local_frame, "global_frame": None,
               "source": source}
        # Primary: scan symlinks in merged_demos_<idx>/rgb/ — authoritative for what VGGT actually sees.
        gname = lookup_global_filename_via_symlinks(local_frame, demo, symlink_map)
        if gname is not None:
            rec["global_frame"] = gname
            rec["status"] = "resolved"
            rec["global_source"] = "symlink_lookup"
        elif local_se and global_se and demo in local_se and demo in global_se:
            # Fallback: math via global_start_end_frames (works when merged dir is absent or
            # the global numbering matches the merge scheme — i.e. no skipped demos between).
            try:
                gname, _ = local_to_global_filename(local_frame, demo, local_se, global_se)
                rec["global_frame"] = gname
                rec["status"] = "resolved"
                rec["global_source"] = "global_start_end_math"
                if symlink_map:
                    print(f"[ref] {view}: WARN — {demo}/{local_frame} not in symlink map; "
                          f"using math fallback {gname}, but the file may not actually exist in "
                          f"merged_demos_{args.object_index}/rgb/.")
            except Exception as e:
                print(f"[ref] {view}: failed to convert local->global for {demo}/{local_frame}: {e}")
        rec.update(extra)
        return rec

    def _pick_last100_frame(view):
        """Pick midpoint of the last 100 man-phase frames of the largest man demo in this viewpoint."""
        view_demos = sorted([d for d, v in view_of.items() if v == view and task_of.get(d) == "man"])
        if not view_demos:
            return None, None
        # Pick the demo with the longest man phase (most stable).
        best, best_len = None, -1
        for d in view_demos:
            if d not in local_se:
                continue
            man_len = local_se[d][1] - local_se[d][0]
            if man_len > best_len:
                best, best_len = d, man_len
        if best is None:
            return None, None
        man_end = local_se[best][1]
        # Midpoint of last 100 man frames -> local index = man_end - 50 (clamped to >= man_start).
        local_idx = max(local_se[best][0], man_end - 50)
        return best, f"{local_idx:06d}.png"

    resolved = {}
    for view in viewpoints:
        if view in inline:
            demo, frame = inline[view]
            resolved[view] = _record(view, demo, frame, "inline")
            print(f"[ref] {view}: resolved via --reference -> {demo}/{frame} "
                  f"-> global={resolved[view]['global_frame']}")
            continue

        candidates = by_view.get(view, [])
        if len(candidates) == 1:
            demo, frame = candidates[0]
            resolved[view] = _record(view, demo, frame, "data_params")
            print(f"[ref] {view}: {demo}/{frame} -> global={resolved[view]['global_frame']}")
        elif len(candidates) > 1:
            demo, frame = candidates[0]
            resolved[view] = _record(view, demo, frame, "data_params",
                                     ambiguous_choices=[{"demo": d, "local_frame": f} for d, f in candidates])
            print(f"[ref] {view}: AMBIGUOUS — picked {demo}/{frame} "
                  f"-> global={resolved[view]['global_frame']}. All candidates: {candidates}")
        else:
            # Missing — apply policy.
            if args.missing_policy == "error":
                sys.exit(f"[ref] ERROR: viewpoint {view!r} has no reference_index entry "
                         f"(missing-policy=error).")
            if args.missing_policy == "skip":
                resolved[view] = {"status": "skipped", "demo": None,
                                  "local_frame": None, "global_frame": None,
                                  "source": "missing-policy=skip"}
                print(f"[ref] {view}: missing — skipping (no reference_frame_idx will be set).")
                continue
            if args.missing_policy == "last100":
                demo, frame = _pick_last100_frame(view)
                if demo is None:
                    resolved[view] = {"status": "skipped", "demo": None,
                                      "local_frame": None, "global_frame": None,
                                      "source": "last100-no-man-demos"}
                    print(f"[ref] {view}: missing AND no eligible man demos with start_end info — skipping.")
                    continue
                resolved[view] = _record(view, demo, frame, "missing-policy=last100")
                print(f"[ref] {view}: missing -> last100 fallback -> {demo}/{frame} "
                      f"-> global={resolved[view]['global_frame']}")
                continue
            # prompt
            print(f"\n[ref] Viewpoint {view!r} has NO reference_index entry in data_params.json.")
            view_demos = sorted(d for d, v in view_of.items() if v == view and task_of.get(d) == "man")
            print(f"      Man demos in this viewpoint: {view_demos}")
            answer = input(f"      Provide one as 'DEMO=FILENAME' (e.g. {view_demos[0]}=000100.png), "
                           f"or hit Enter to skip: ").strip()
            if not answer:
                resolved[view] = {"status": "skipped", "demo": None,
                                  "local_frame": None, "global_frame": None,
                                  "source": "user-skip"}
                print(f"[ref] {view}: skipped per user.")
            else:
                if "=" not in answer:
                    sys.exit(f"[ref] ERROR: bad input {answer!r}, expected DEMO=FILENAME.")
                demo, frame = answer.split("=", 1)
                if demo not in view_demos:
                    sys.exit(f"[ref] ERROR: {demo!r} is not in viewpoint {view!r}.")
                resolved[view] = _record(view, demo.strip(), frame.strip(), "user-prompt")
                print(f"[ref] {view}: resolved via prompt -> {demo}/{frame} "
                      f"-> global={resolved[view]['global_frame']}")

    out_path = Path(args.output) if args.output else (root / ".reference_indices_per_view.json")
    if out_path.exists() and not args.force:
        print(f"\n[ref] {out_path} already exists. Use --force to overwrite.")
        print(f"[ref] In-memory resolution:")
        print(json.dumps(resolved, indent=2))
        return

    with open(out_path, "w") as f:
        json.dump(resolved, f, indent=2)
    print(f"\n[ref] Wrote {out_path}")

    # Copy each resolved global PNG into the sanity folder for visual review.
    if not args.no_sanity_copy:
        sanity_dir = Path(args.sanity_out) if args.sanity_out else (
            root / "sam2_sanity_check" / f"reference_frames_obj{args.object_index}"
        )
        sanity_dir.mkdir(parents=True, exist_ok=True)
        merged_masked = root / "il_frames_padded" / f"merged_demos_{args.object_index}" / "masked_rgb_0"
        # Drop a copy of the resolution JSON next to the PNGs.
        shutil.copy(out_path, sanity_dir / "reference_indices.json")
        for view, rec in resolved.items():
            if rec.get("global_frame") is None:
                continue
            gname = rec["global_frame"]
            for src_dir, suffix in [(merged_rgb, "rgb"), (merged_masked, "masked")]:
                src = src_dir / gname
                if not src.exists():
                    print(f"[ref] {view}: source {src} not found; skipping copy ({suffix}).")
                    continue
                dst = sanity_dir / f"{view}__{rec['demo']}__local{rec['local_frame']}__global{gname.replace('.png', '')}__{suffix}.png"
                shutil.copy(src, dst)
                print(f"[ref] {view}: copied {suffix} -> {dst}")
        print(f"[ref] Reference frame PNGs are at {sanity_dir}/")

    n_resolved = sum(1 for v in resolved.values() if v["status"] == "resolved")
    n_local_only = sum(1 for v in resolved.values() if v["status"] == "resolved_local")
    n_skipped = sum(1 for v in resolved.values() if v["status"] == "skipped")
    print(f"\n[ref] Summary: resolved (with global)={n_resolved}, local-only={n_local_only}, "
          f"skipped={n_skipped}, total_views={len(resolved)}")


if __name__ == "__main__":
    main()
