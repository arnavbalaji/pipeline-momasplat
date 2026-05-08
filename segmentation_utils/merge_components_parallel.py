#!/usr/bin/env python3
"""
Collapse per-component SAM2 masks into per-label "hybrid" masks.

After SAM2 propagation, each demo dir under --root_dir contains
``masks_<i>/`` for every component ``i`` that received clicks. This script:

  1. Moves ``masks_<i>/`` → ``masks_components/<i>/`` (idempotent: if the
     destination already exists and source doesn't, the move is skipped).
  2. For each label ``j`` listed in ``objects.json``, OR-unions the masks
     of its components into a freshly written ``masks_<j>/``.

After this runs, downstream postprocessing (``merge_demos_parallel.py``,
``generate_masked_rgb_parallel.py``, ``invert_masks_parallel.py``,
``sam2_sanity_check.py``) sees the canonical ``masks_<j>/`` layout and
operates on final labels with no awareness of the component split.

``masks_combined/`` is left untouched — SAM2 already wrote it as the
union over every component, which equals the union over every label.
"""

import argparse
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import tqdm


def _component_to_label(objects):
    """Map flat component index → (label_idx, component_name).

    Components are numbered in YAML declaration order: label 0's
    components first, then label 1's, etc. Returns:
        comp_to_label: dict[int, int]                # comp_idx → label_idx
        label_to_comps: dict[int, list[int]]         # label_idx → [comp_idx]
    """
    comp_to_label = {}
    label_to_comps = {j: [] for j in range(len(objects))}
    next_id = 0
    for j, obj in enumerate(objects):
        for _ in obj["components"]:
            comp_to_label[next_id] = j
            label_to_comps[j].append(next_id)
            next_id += 1
    return comp_to_label, label_to_comps


def _move_components_aside(demo_dir: Path, num_components: int, force: bool):
    """Move masks_<i>/ → masks_components/<i>/.

    Idempotent in the steady state: if all C component dirs already exist
    under masks_components/ and force=False, returns immediately. With
    force=True (used after a SAM2 re-run with overwrite=True), the stale
    masks_components/ tree is wiped first so the new masks_<i>/ from SAM2
    becomes the authoritative source.
    """
    comp_root = demo_dir / "masks_components"
    if force and comp_root.is_dir():
        shutil.rmtree(comp_root)
    if (not force
            and comp_root.is_dir()
            and all((comp_root / str(i)).is_dir() for i in range(num_components))):
        return
    comp_root.mkdir(parents=True, exist_ok=True)
    for i in range(num_components):
        src = demo_dir / f"masks_{i}"
        dst = comp_root / str(i)
        if dst.exists():
            # `dst` may exist from a partially-completed prior collapse; the
            # new src (if any) is authoritative.
            if not src.exists():
                continue
            shutil.rmtree(dst)
            shutil.move(str(src), str(dst))
        elif src.exists():
            shutil.move(str(src), str(dst))
        else:
            # SAM2 produced no masks for this component on this demo (e.g.
            # no clicks); leave an empty placeholder so OR-merge skips it.
            dst.mkdir(parents=True, exist_ok=True)


def _read_mask_binary(path: Path) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise RuntimeError(f"Failed to read {path}")
    if im.ndim == 3:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.shape[2] == 3 \
            else cv2.cvtColor(im, cv2.COLOR_BGRA2GRAY)
    return (im > 0).astype(np.uint8)


def _frame_names_for_label(comp_root: Path, comp_ids):
    """Union of frame filenames across the label's component dirs."""
    names = set()
    for c in comp_ids:
        d = comp_root / str(c)
        if not d.is_dir():
            continue
        for p in d.iterdir():
            if p.suffix.lower() == ".png":
                names.add(p.name)
    return sorted(names)


def _merge_one_frame(comp_root: Path, comp_ids, frame_name: str, out_dir: Path):
    union = None
    for c in comp_ids:
        p = comp_root / str(c) / frame_name
        if not p.exists():
            continue
        m = _read_mask_binary(p)
        union = m if union is None else np.logical_or(union, m).astype(np.uint8)
    if union is None:
        return  # no component contributed this frame; skip
    cv2.imwrite(str(out_dir / frame_name), (union * 255).astype(np.uint8))


def _build_label_masks(demo_dir: Path, label_to_comps, workers: int):
    comp_root = demo_dir / "masks_components"
    for label_idx, comp_ids in label_to_comps.items():
        out = demo_dir / f"masks_{label_idx}"
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True, exist_ok=True)
        frame_names = _frame_names_for_label(comp_root, comp_ids)
        if not frame_names:
            continue
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(
                lambda f: _merge_one_frame(comp_root, comp_ids, f, out),
                frame_names,
            ))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root_dir", required=True,
                    help="Dir containing demo_*/ with masks_<i>/ from SAM2")
    ap.add_argument("--objects_json", required=True,
                    help="Path to objects.json: [{name, components}, ...]")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--force", action="store_true",
                    help="Wipe existing masks_components/ and re-collapse from "
                         "the current masks_<i>/ (use after SAM2 re-run with "
                         "overwrite=True).")
    args = ap.parse_args()

    with open(args.objects_json) as f:
        objects = json.load(f)
    if isinstance(objects, dict) and "objects" in objects:
        objects = objects["objects"]

    _, label_to_comps = _component_to_label(objects)
    num_components = sum(len(o["components"]) for o in objects)
    num_labels = len(objects)

    root = Path(args.root_dir)
    demos = sorted(d for d in root.iterdir() if d.is_dir() and d.name.startswith("demo_"))

    print(f"[merge_components] {len(demos)} demos, "
          f"{num_components} components → {num_labels} labels")
    for j, obj in enumerate(objects):
        print(f"   label {j} ({obj['name']}): components {label_to_comps[j]} "
              f"({obj['components']})")

    for d in tqdm.tqdm(demos, desc="merging"):
        _move_components_aside(d, num_components, args.force)
        _build_label_masks(d, label_to_comps, args.workers)


if __name__ == "__main__":
    main()
