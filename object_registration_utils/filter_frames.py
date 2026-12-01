
import argparse
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from natsort import natsorted
import numpy as np
import cv2
import tqdm


# ---------------------------------------------------------------------------
# Image / mask utilities
# ---------------------------------------------------------------------------

def apply_center_crop(img):
    """Center-crop image to square (min(H,W) x min(H,W))."""
    h, w = img.shape[:2]
    crop_size = min(h, w)
    x_offset = (w - crop_size) // 2
    y_offset = (h - crop_size) // 2
    return img[y_offset:y_offset+crop_size, x_offset:x_offset+crop_size]


def pixelwise_rgb_error(img_a, img_b, roi_bbox=None):
    if roi_bbox is not None:
        x, y, w, h = roi_bbox
        img_a, img_b = img_a[y:y+h, x:x+w], img_b[y:y+h, x:x+w]
    A = img_a.astype(np.float32)
    B = img_b.astype(np.float32)
    valid = ~np.all(A == 255, axis=2)
    if not np.any(valid):
        return 0.0
    diff = np.linalg.norm(A[valid] - B[valid], axis=1)
    return float(np.mean(diff) / (255.0 * np.sqrt(3)))


def get_mask_size(mask):
    """Return the normalized foreground area (0-1) for a binary mask."""
    if mask is None:
        raise ValueError("Mask is None; expected a valid numpy array.")
    total_pixels = mask.size
    if total_pixels == 0:
        raise ValueError("Mask contains no pixels; cannot normalize size.")
    return int((mask != 0).sum()) / total_pixels


def calculate_iou(bbox1, bbox2):
    """Calculate IoU of two bounding boxes (x, y, w, h)."""
    x1, y1, w1, h1 = bbox1
    x2, y2, w2, h2 = bbox2
    xi1, yi1 = max(x1, x2), max(y1, y2)
    xi2, yi2 = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    union_area = w1 * h1 + w2 * h2 - inter_area
    return inter_area / float(union_area) if union_area > 0 else 0.0


def _mask_bbox(mask):
    """Return (x, y, w, h) bounding box over all foreground pixels, or None."""
    ys, xs = np.where(mask != 0)
    if xs.size == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))


def _resolve_rgb_path(masks_rgb_dir, name):
    """Return the RGB image path for a given mask filename, or None if not found."""
    for stem in (name, name.replace(".png", ".jpg")):
        p = os.path.join(masks_rgb_dir, stem)
        if os.path.exists(p):
            return p
    # fallback: 4-digit zero-padded name
    index = str(int(name.split(".")[0])).zfill(4) + ".png"
    p = os.path.join(masks_rgb_dir, index)
    return p if os.path.exists(p) else None


# ---------------------------------------------------------------------------
# Interval utilities
# ---------------------------------------------------------------------------

def is_frame_in_intervals(name, intervals):
    idx = int(name.split(".")[0])
    return any(start <= idx <= end for start, end in intervals)


def _load_metadata_normalized(path):
    """Load metadata.json in either format and return {"nav": [...], "man": [...]}.

    Rich format (organize_input_data): {"sources": [...], "demos": {"demo_X": {"task_type": "nav"|"man", ...}}}
    Flat format (merge_preprocessed_folders): {"nav": [...], "man": [...]}
    """
    md = json.load(open(path))
    if isinstance(md.get("demos"), dict):
        nav, man = [], []
        for demo, entry in md["demos"].items():
            tt = entry.get("task_type") if isinstance(entry, dict) else None
            (nav if tt == "nav" else man).append(demo)
        return {"nav": nav, "man": man}
    return md


def build_nav_man_intervals(nav_demos, metadata_json_path, start_end_json_path, man_demos=None, nav_last_n=None):
    """Return (nav_intervals, man_intervals) as lists of (start, end) tuples.

    nav_intervals: full frame range for each demo listed in nav_demos
    man_intervals: manipulation phase (man_start, man_end) for every man demo in metadata.
                   If man_demos is provided, only those demos are included.
    nav_last_n: if set, restrict each nav demo's interval to its last N frames.
    """
    metadata = _load_metadata_normalized(metadata_json_path)
    start_end = json.load(open(start_end_json_path))

    demo_keys = sorted(start_end.keys(), key=lambda k: int(k.split("_")[1]))
    nav_only_set = set(metadata.get('nav', []))
    prev_end = 0
    nav_ranges = {}
    for k in demo_keys:
        end = int(start_end[k][-1])
        if k in nav_only_set:
            # Fully-nav demo: use the full demo span, not the pre-man prefix.
            nav_ranges[k] = (prev_end, end)
        else:
            nav_end = int(start_end[k][2])
            nav_ranges[k] = (prev_end, nav_end)
        prev_end = end

    nav_intervals = [nav_ranges[d] for d in nav_demos if d in nav_ranges]
    if nav_last_n is not None and nav_last_n > 0:
        # Restrict each nav demo's interval to its last N frames.
        nav_intervals = [(max(s, e - int(nav_last_n) + 1), e) for (s, e) in nav_intervals]
        print(f"[filter_frames]   nav_last_n applied: each nav demo restricted to last {nav_last_n} frames")
    all_man = metadata['man']
    if man_demos is not None:
        all_man = [d for d in all_man if d in man_demos]
        print(f"[filter_frames]   man_demos filter applied: {man_demos} -> {all_man}")
    man_intervals = [(int(start_end[d][0]), int(start_end[d][1]))
                     for d in all_man if d in start_end]
    man_demos_missing = [d for d in all_man if d not in start_end]
    print(f"[filter_frames] build_nav_man_intervals:")
    print(f"[filter_frames]   nav_demos requested: {nav_demos}")
    print(f"[filter_frames]   nav_intervals: {nav_intervals}")
    print(f"[filter_frames]   man demos used: {all_man}")
    print(f"[filter_frames]   man demos missing from start_end: {man_demos_missing}")
    print(f"[filter_frames]   man_intervals ({len(man_intervals)}): {man_intervals}")
    return nav_intervals, man_intervals


# ---------------------------------------------------------------------------
# Frame collection helpers
# ---------------------------------------------------------------------------

def _collect_nav_frames(candidates, mask_dir, masks_rgb_dir, center_crop):
    """Return (names, bboxes) for all valid nav frames — no stationary filtering."""
    names, bboxes = [], []
    for name in candidates:
        mask = cv2.imread(os.path.join(mask_dir, name), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        if center_crop:
            mask = apply_center_crop(mask)
        bbox = _mask_bbox(mask)
        if bbox is None:
            continue
        names.append(name)
        bboxes.append(bbox)
    return names, bboxes


def _apply_median_size_filter(candidates, mask_dir, center_crop=False):
    """Keep frames whose mask bbox h > median_h AND w > median_w across all candidates."""
    named_bboxes = []
    for name in candidates:
        mask = cv2.imread(os.path.join(mask_dir, name), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        if center_crop:
            mask = apply_center_crop(mask)
        bbox = _mask_bbox(mask)
        if bbox is not None:
            named_bboxes.append((name, bbox))
    if not named_bboxes:
        return [], []
    heights = [b[3] for _, b in named_bboxes]
    widths  = [b[2] for _, b in named_bboxes]
    med_h = float(np.median(heights)) * 0.8
    med_w = float(np.median(widths))  * 0.8
    print(f"[filter_frames] Median bbox: h={med_h:.1f}, w={med_w:.1f} over {len(named_bboxes)} registered frames")
    print(f"[filter_frames]   Height distribution: min={min(heights)}, max={max(heights)}, mean={np.mean(heights):.1f}, std={np.std(heights):.1f}")
    print(f"[filter_frames]   Width  distribution: min={min(widths)}, max={max(widths)}, mean={np.mean(widths):.1f}, std={np.std(widths):.1f}")
    pass_h = sum(1 for h in heights if h > med_h)
    pass_w = sum(1 for w in widths if w > med_w)
    pass_both = sum(1 for _, b in named_bboxes if b[3] > med_h and b[2] > med_w)
    print(f"[filter_frames]   Pass h>{med_h:.0f}: {pass_h}/{len(named_bboxes)}, pass w>{med_w:.0f}: {pass_w}/{len(named_bboxes)}, pass both: {pass_both}/{len(named_bboxes)}")
    # Show a few examples of frames that fail
    for n, b in named_bboxes[:10]:
        status = "KEEP" if b[3] > med_h and b[2] > med_w else "DROP"
        print(f"[filter_frames]   {status} {n}: w={b[2]}, h={b[3]} (need w>{med_w:.0f} AND h>{med_h:.0f})")
    kept = [(n, b) for n, b in named_bboxes if b[3] > med_h or b[2] > med_w]
    return [n for n, b in kept], [b for n, b in kept]


def _filter_nav_frames_by_scene(nav_cands, mask_dir, colmap_model_path, nav_demos, nav_intervals, center_crop=False, skip_median_filter=False, nav_stride=1):
    """Select nav frames using scene COLMAP registration + mask-size threshold.

    Single demo: intersect nav_cands with registered scene images, then keep
    frames whose bbox h > median_h AND w > median_w.

    Multiple demos: among demos with >50 registered frames, pick the one with
    the highest median bbox area (h*w), then apply single-demo filtering.

    All bbox computations are done on the (optionally center-cropped) mask.

    nav_stride > 1: subsample the kept nav frames to every nav_stride-th frame
    (uniform stride along the natural-sorted order). Default 1 = keep all.
    """
    import pycolmap
    recon = pycolmap.Reconstruction(colmap_model_path)
    scene_names = {img.name for img in recon.images.values()}
    print(f"[filter_frames] Scene COLMAP has {len(scene_names)} registered images.")

    demos_with_intervals = list(zip(nav_demos, nav_intervals))

    if len(demos_with_intervals) == 1:
        _, interval = demos_with_intervals[0]
        demo_cands = [f for f in nav_cands if is_frame_in_intervals(f, [interval])]
        registered = [f for f in demo_cands if f in scene_names]
        print(f"[filter_frames] Single nav demo: {len(registered)}/{len(demo_cands)} frames registered in scene.")
        if skip_median_filter:
            print("[filter_frames] Skipping median size filter (--skip-median-filter).")
            names, bboxes = _collect_nav_frames(registered, mask_dir, None, center_crop)
        else:
            names, bboxes = _apply_median_size_filter(registered, mask_dir, center_crop=center_crop)
        return _apply_nav_stride(names, bboxes, nav_stride)

    # Multiple demos: select best by registration count (>50) and median bbox area.
    #
    # MOMA_NAV_ALL_CLIPS=1 pools the registered frames from EVERY nav clip instead of keeping only
    # the single best one. Picking one clip discards the other 11, which is what left P1's Sim(3)
    # bridge with 29 frames out of 525 available, and left P3's with only 6 frames shared with its
    # scene model (its best single clip barely registered). Pooling is opt-in so every previous run
    # reproduces exactly.
    pool_all = os.environ.get("MOMA_NAV_ALL_CLIPS", "") == "1"
    pooled = []

    best_registered, best_area = None, -1.0
    for demo_name, interval in demos_with_intervals:
        demo_cands = [f for f in nav_cands if is_frame_in_intervals(f, [interval])]
        registered = [f for f in demo_cands if f in scene_names]
        if len(registered) <= 5:
            print(f"[filter_frames]   {demo_name}: {len(registered)} registered frames — skipped (<= 50)")
            continue
        bboxes = []
        for f in registered:
            mask = cv2.imread(os.path.join(mask_dir, f), cv2.IMREAD_GRAYSCALE)
            if mask is not None and center_crop:
                mask = apply_center_crop(mask)
            bboxes.append(_mask_bbox(mask) if mask is not None else None)
        areas = [b[2] * b[3] for b in bboxes if b is not None]
        if not areas:
            continue
        median_area = float(np.median(areas))
        print(f"[filter_frames]   {demo_name}: {len(registered)} registered, median area={median_area:.0f}")
        pooled.extend(registered)
        if median_area > best_area:
            best_area, best_registered = median_area, registered

    if pool_all and pooled:
        pooled = sorted(set(pooled))
        print(f"[filter_frames] MOMA_NAV_ALL_CLIPS=1: pooling {len(pooled)} registered nav frames "
              f"from ALL clips (best single clip had {len(best_registered or [])})")
        if skip_median_filter:
            names, bboxes = _collect_nav_frames(pooled, mask_dir, None, center_crop)
        else:
            names, bboxes = _apply_median_size_filter(pooled, mask_dir, center_crop=center_crop)
        return _apply_nav_stride(names, bboxes, nav_stride)

    if best_registered is None:
        print("[filter_frames] Warning: no nav demo had >50 registered frames; keeping all valid nav frames.")
        names, bboxes = _collect_nav_frames(nav_cands, mask_dir, None, False)
        return _apply_nav_stride(names, bboxes, nav_stride)

    print(f"[filter_frames] Best nav demo: {len(best_registered)} registered frames, median area={best_area:.0f}")
    if skip_median_filter:
        print("[filter_frames] Skipping median size filter (--skip-median-filter).")
        names, bboxes = _collect_nav_frames(best_registered, mask_dir, None, center_crop)
    else:
        names, bboxes = _apply_median_size_filter(best_registered, mask_dir, center_crop=center_crop)
    return _apply_nav_stride(names, bboxes, nav_stride)


def _apply_nav_stride(names, bboxes, stride):
    """Subsample nav (names, bboxes) to every `stride`-th entry in natural-sorted order."""
    if stride is None or stride <= 1 or not names:
        return names, bboxes
    paired = sorted(zip(names, bboxes), key=lambda nb: int(nb[0].split(".")[0]))
    paired = paired[::stride]
    if paired:
        names_out = [n for n, _ in paired]
        bboxes_out = [b for _, b in paired]
    else:
        names_out, bboxes_out = [], []
    print(f"[filter_frames] Nav stride={stride}: kept {len(names_out)} of the originally selected nav frames.")
    return names_out, bboxes_out


def _read_mask_meta(name, mask_dir, center_crop):
    """Worker: read mask at half-res, return (name, bbox_full_res, pixel_count_full_res).

    cv2.IMREAD_REDUCED_GRAYSCALE_2 decodes at 1/2 resolution. Bbox coords and
    pixel counts are scaled back to full-res before threshold gates run.
    Returns (name, None, 0) on read/empty failure.
    """
    path = os.path.join(mask_dir, name)
    mask = cv2.imread(path, cv2.IMREAD_REDUCED_GRAYSCALE_2)
    if mask is None:
        return (name, None, 0)
    if center_crop:
        mask = apply_center_crop(mask)
    bbox = _mask_bbox(mask)
    if bbox is None:
        return (name, None, 0)
    x, y, w, h = bbox
    bbox_full = (x * 2, y * 2, w * 2, h * 2)
    pixel_count_full = int((mask != 0).sum()) * 4
    return (name, bbox_full, pixel_count_full)


def _prefetch_mask_meta(candidates, mask_dir, center_crop, workers):
    """Parallel half-res mask read; returns dict name -> (bbox, pixel_count)."""
    meta = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_read_mask_meta, n, mask_dir, center_crop) for n in candidates]
        with tqdm.tqdm(total=len(candidates), desc="prefetch_masks", unit="img") as bar:
            for fut in futures:
                name, bbox, pix = fut.result()
                meta[name] = (bbox, pix)
                bar.update(1)
    return meta


def _read_rgb_for_cache(name, masks_rgb_dir, center_crop):
    """Worker: read masked_rgb at full res for the pix_err tie-break cache."""
    rgb_path = _resolve_rgb_path(masks_rgb_dir, name)
    if rgb_path is None:
        return (name, None)
    rgb = cv2.imread(rgb_path)
    if rgb is None:
        return (name, None)
    if center_crop:
        rgb = apply_center_crop(rgb)
    return (name, rgb)


def _prefetch_rgbs(candidates, masks_rgb_dir, center_crop, workers):
    """Parallel RGB read for the iou>=0.9 tie-break path.

    Returns dict name -> BGR uint8 array (or None on read failure).
    Memory: ~6 MB per full-res 1920x1080 RGB; budget accordingly. For this
    pipeline (~6500 frames) it's ~38 GB — fits in our host's 745 GB RAM.
    """
    # ★ BOUNDED (2026-09-04). The docstring above budgets ~38 GB for ~6500 frames. The real
    # dataset has 90 manipulation demos = 28,470 candidates = ~171 GB of full-res RGB, on top of
    # whatever else is on the box. It thrashed: 1.2 img/s against 25 img/s measured for the same
    # files read straight from disk, with the GPU idle behind it for hours.
    # Cache only up to RGB_CACHE_MAX; past that `_load_rgb` reads on demand (same images, same
    # decisions -- only the tie-break's read path changes).
    cap = int(os.environ.get("RGB_CACHE_MAX", "6000"))
    if len(candidates) > cap:
        print(f"[filter_frames] {len(candidates)} candidates > RGB_CACHE_MAX={cap}; "
              f"skipping the full-res RGB prefetch and reading tie-break frames on demand",
              flush=True)
        return {}
    rgbs = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_read_rgb_for_cache, n, masks_rgb_dir, center_crop) for n in candidates]
        with tqdm.tqdm(total=len(candidates), desc="prefetch_rgbs", unit="img") as bar:
            for fut in futures:
                name, rgb = fut.result()
                rgbs[name] = rgb
                bar.update(1)
    return rgbs


def _filter_man_frames(candidates, mask_dir, masks_rgb_dir, size_threshold, maximum_gap, center_crop, workers=16, min_mask_pixels=10000):
    """Apply IoU/bbox/pixel stationary-frame filtering to candidates.

    Mask metadata (bbox + pixel count) is prefetched in parallel at half-res
    via cv2.IMREAD_REDUCED_GRAYSCALE_2. RGB images are also prefetched in parallel
    (full-res cache) so the iou>=0.9 pix_err tie-break is an in-memory lookup
    instead of a per-frame disk read. The decision pass remains sequential
    (IoU depends on the previously kept frame).

    Returns (names, bboxes) of kept frames.
    """
    meta = _prefetch_mask_meta(candidates, mask_dir, center_crop, workers)
    # Prefetch RGBs too: tie-break paths fire often on stationary scenes, and
    # a sequential per-frame imread of 1920x1080 PNG dominates wall time.
    rgb_cache = _prefetch_rgbs(candidates, masks_rgb_dir, center_crop, workers)

    def _load_rgb(name):
        if name in rgb_cache:
            return rgb_cache[name]
        # cache bounded out (see _prefetch_rgbs): read this one frame from disk
        return _read_rgb_for_cache(name, masks_rgb_dir, center_crop)[1]

    names, bboxes = [], []
    prev_bbox = None
    prev_rgb = None
    prev_index = -1

    # Debug counters
    skip_mask_none = 0
    skip_rgb_path_none = 0
    skip_rgb_read_none = 0
    skip_bbox_none = 0
    skip_size_small_wh = 0
    skip_size_w_or_h = 0
    skip_mask_pixels = 0
    skip_iou_stationary = 0
    skip_large_jump = 0
    last_kept_name = None

    total = len(candidates)
    for i, name in enumerate(candidates):
        if i % 500 == 0:
            print(f"[filter_frames] Processing frame {i}/{total} ({100*i//total if total else 0}%)...")

        bbox, pix = meta.get(name, (None, 0))
        if bbox is None:
            # _read_mask_meta lumps mask-read fail and empty-bbox together; treat as bbox_none.
            skip_bbox_none += 1
            continue
        x, y, w, h = bbox

        # Size gates
        if w < 200 and h < 250:
            skip_size_small_wh += 1
            if last_kept_name is not None:
                print(f"[filter_frames] SKIP {name}: w={w}, h={h} (both small) | last kept={last_kept_name}")
            continue
        if w < 100 or h < 150:
            skip_size_w_or_h += 1
            if last_kept_name is not None:
                print(f"[filter_frames] SKIP {name}: w={w}, h={h} (w<100 or h<150) | last kept={last_kept_name}")
            continue
        if pix < min_mask_pixels:
            skip_mask_pixels += 1
            if last_kept_name is not None:
                print(f"[filter_frames] SKIP {name}: mask_pixels={pix} < {min_mask_pixels} | last kept={last_kept_name}")
            continue

        if prev_bbox is not None:
            iou = calculate_iou(prev_bbox, bbox)
            rgb = _load_rgb(name)
            if rgb is None:
                skip_rgb_path_none += 1
                continue
            pix_err = pixelwise_rgb_error(prev_rgb, rgb, roi_bbox=bbox)

            # NOTE: previously skipped frames with pix_err >= 0.25 as a "large
            # jump" guard. Removed per user request — the heuristic created
            # 100+ frame gaps within continuous demos (e.g. fast manipulation
            # stretches) that maximum_gap=20 couldn't bridge because skipped
            # frames don't advance prev_index past the keep-by-gap check.

            if iou < size_threshold or i - prev_index >= maximum_gap:
                print(f"[filter_frames] KEEP {name}: iou={iou:.3f} (< {size_threshold}) or gap={i - prev_index} (>= {maximum_gap}) | prev kept={last_kept_name}")
                names.append(name)
                bboxes.append(bbox)
                prev_index, prev_bbox, prev_rgb = i, bbox, rgb
                last_kept_name = name
            elif iou >= 0.9:
                if pix_err > 0.16:
                    print(f"[filter_frames] Keeping due to RGB change: {name} (iou={iou:.3f}, pix_err={pix_err:.3f})")
                    names.append(name)
                    bboxes.append(bbox)
                    prev_index, prev_bbox, prev_rgb = i, bbox, rgb
                    last_kept_name = name
                else:
                    skip_iou_stationary += 1
                    if skip_iou_stationary <= 20 or skip_iou_stationary % 200 == 0:
                        print(f"[filter_frames] SKIP {name}: iou={iou:.3f} >= {size_threshold}, pix_err={pix_err:.3f} <= 0.16 | last kept={last_kept_name}")
            else:
                skip_iou_stationary += 1
                if skip_iou_stationary <= 20 or skip_iou_stationary % 200 == 0:
                    print(f"[filter_frames] SKIP {name}: iou={iou:.3f} >= {size_threshold}, no RGB check (iou < 0.9) | last kept={last_kept_name}")
        else:
            rgb = _load_rgb(name)
            if rgb is None:
                skip_rgb_path_none += 1
                continue
            print(f"[filter_frames] KEEP {name}: first frame")
            names.append(name)
            bboxes.append(bbox)
            prev_index, prev_bbox, prev_rgb = i, bbox, rgb
            last_kept_name = name

    print(f"\n[filter_frames] === Skip summary ===")
    print(f"[filter_frames]   mask_none:       {skip_mask_none}")
    print(f"[filter_frames]   rgb_path_none:   {skip_rgb_path_none}")
    print(f"[filter_frames]   rgb_read_none:   {skip_rgb_read_none}")
    print(f"[filter_frames]   bbox_none:       {skip_bbox_none}")
    print(f"[filter_frames]   size_small_wh:   {skip_size_small_wh}")
    print(f"[filter_frames]   size_w_or_h:     {skip_size_w_or_h}")
    print(f"[filter_frames]   mask_pixels:     {skip_mask_pixels}")
    print(f"[filter_frames]   iou_stationary:  {skip_iou_stationary}")
    print(f"[filter_frames]   large_jump:      {skip_large_jump}")
    print(f"[filter_frames]   TOTAL skipped:   {skip_mask_none + skip_rgb_path_none + skip_rgb_read_none + skip_bbox_none + skip_size_small_wh + skip_size_w_or_h + skip_mask_pixels + skip_iou_stationary + skip_large_jump}")
    print(f"[filter_frames]   TOTAL kept:      {len(names)}")

    return names, bboxes

# ---------------------------------------------------------------------------
# Main filtering entry point
# ---------------------------------------------------------------------------

def _compute_mask_pixel_area(mask_dir, name, center_crop=False):
    """Return the count of non-zero pixels in the mask for `name`, or 0 if unreadable."""
    m = cv2.imread(os.path.join(mask_dir, name), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return 0
    if center_crop:
        m = apply_center_crop(m)
    return int((m > 0).sum())


def remove_stationary_frames(mask_dir, masks_rgb_dir, size_threshold=0.95, maximum_gap=60,
                              return_bboxes=False, center_crop=False,
                              nav_intervals=None, man_intervals=None,
                              nav_demos=None, scene_colmap_model=None,
                              skip_median_filter=False, workers=16,
                              nav_stride=3, vggt_max_frames=400,
                              min_mask_pixels=10000,
                              post_filter_stride=1,
                              nav_min_area_ratio=1.5):
    """Filter frames for object reconstruction.

    When nav_intervals/man_intervals are provided (metadata path):
      - nav frames: COLMAP-based selection if scene_colmap_model is set,
                    otherwise all valid nav frames kept
      - man frames: IoU/bbox/pixel filtering applied
    Otherwise: IoU/bbox/pixel filtering applied to all candidates.
    """
    all_candidates = [f for f in natsorted(os.listdir(mask_dir))
                      if f.lower().endswith((".png", ".jpg", ".jpeg"))]

    if nav_intervals is not None or man_intervals is not None:
        print(f"[filter_frames] Nav intervals: {nav_intervals}")
        print(f"[filter_frames] Man intervals: {man_intervals}")
        nav_cands = [f for f in all_candidates
                     if nav_intervals and is_frame_in_intervals(f, nav_intervals)]
        man_cands = [f for f in all_candidates
                     if man_intervals and is_frame_in_intervals(f, man_intervals)]
        uncovered = [f for f in all_candidates
                     if f not in set(nav_cands) and f not in set(man_cands)]

        print(f"[filter_frames] Nav candidates: {len(nav_cands)}, Man candidates: {len(man_cands)}")
        print(f"[filter_frames] Uncovered frames (in neither nav nor man): {len(uncovered)}")
        if uncovered:
            uncov_indices = [int(f.split(".")[0]) for f in uncovered]
            print(f"[filter_frames] Uncovered frame range: {min(uncov_indices)} - {max(uncov_indices)}")
            # Show first/last few
            print(f"[filter_frames] First 10 uncovered: {uncovered[:10]}")
            print(f"[filter_frames] Last 10 uncovered:  {uncovered[-10:]}")

        if scene_colmap_model is not None and nav_demos is not None and nav_intervals is not None:
            print(f"[filter_frames] nav_stride: {nav_stride} (every Nth nav frame after best-demo selection; 1 = keep all)")
            nav_names, nav_bboxes = _filter_nav_frames_by_scene(
                nav_cands, mask_dir, scene_colmap_model, nav_demos, nav_intervals,
                center_crop=center_crop, skip_median_filter=skip_median_filter,
                nav_stride=nav_stride)
        else:
            # No scene_colmap available: apply the same IoU/stationary/bbox filter that man frames
            # get, instead of keeping every nav frame. Avoids dumping hundreds of redundant nav
            # frames into VGGT when nav-quality validation against scene_colmap isn't possible.
            print(f"[filter_frames] scene_colmap missing — applying man-style IoU filter to "
                  f"{len(nav_cands)} nav candidate(s).")
            nav_names, nav_bboxes = _filter_man_frames(nav_cands, mask_dir, masks_rgb_dir,
                                                       size_threshold, maximum_gap, center_crop,
                                                       workers=workers, min_mask_pixels=min_mask_pixels)
        man_names, man_bboxes = _filter_man_frames(man_cands, mask_dir, masks_rgb_dir,
                                                    size_threshold, maximum_gap, center_crop,
                                                    workers=workers, min_mask_pixels=min_mask_pixels)

        print(f"[filter_frames] Nav kept: {len(nav_names)}, Man kept after filtering: {len(man_names)}")

        # --- Small-object nav filter -------------------------------------------------
        # Discard nav frames whose object mask is much smaller than the median of the
        # selected man frames. Without this, faraway nav frames (where the object is
        # a tiny blob) get into VGGT and contribute weak/noisy tracks. Enabled by
        # default; set nav_min_area_ratio <= 0 to disable.
        if nav_min_area_ratio and nav_min_area_ratio > 0 and len(nav_names) and len(man_names):
            man_areas = np.array([_compute_mask_pixel_area(mask_dir, n, center_crop)
                                  for n in man_names])
            man_median_area = float(np.median(man_areas)) if len(man_areas) else 0.0
            thresh = man_median_area / nav_min_area_ratio
            print(f"[filter_frames] Small-object nav filter: discard nav frames with "
                  f"mask area < man_median_area / {nav_min_area_ratio} "
                  f"= {man_median_area:.0f} / {nav_min_area_ratio} = {thresh:.0f}")
            kept_pairs, dropped = [], []
            for n, b in zip(nav_names, nav_bboxes):
                a = _compute_mask_pixel_area(mask_dir, n, center_crop)
                if a < thresh:
                    dropped.append((n, a))
                else:
                    kept_pairs.append((n, b))
            for n, a in dropped:
                print(f"[filter_frames]   DISCARD small-mask nav {n}: area={a} < thresh={thresh:.0f}")
            print(f"[filter_frames] Small-object nav filter: discarded "
                  f"{len(dropped)}/{len(nav_names)} nav frame(s); "
                  f"kept {len(kept_pairs)}.")
            nav_names = [n for n, _ in kept_pairs]
            nav_bboxes = [b for _, b in kept_pairs]

        # ★★★★★ CAP THE NAV SHARE FIRST, OR NAV STARVES THE CARRY.
        #   `budget_for_man = vggt_max_frames - len(nav_names)` gives nav an UNBOUNDED first
        #   claim on the budget. With one or two nav clips that is harmless; with `nav_all_clips`
        #   over a 15-clip capture the nav frames eat almost the whole 400 and the manipulation
        #   demos get what is left.
        #   MEASURED 2026-10-25 on the 17-demo sim staging: demo_8 came out with **1** VGGT frame
        #   inside its manipulation span (the 4-demo staging gave 27), so §6.4 had one rotation
        #   to interpolate and `object-poses` stopped with "too few constraints to build a
        #   trajectory". The scene got BETTER with more clips and the object got WORSE -- the two
        #   stages want opposite things from the staging, and only this line couples them.
        #   ★ Nav frames are there for SCALE (§6.2.2); a few dozen suffice -- the 4-demo run
        #     submitted ~25 and fitted fine. The carry needs as many manipulation frames as it
        #     can get. So nav is capped at a FRACTION of the budget and uniformly subsampled,
        #     which keeps every clip represented while leaving the rest to the carry.
        _nav_frac = float(os.environ.get("MOMA_NAV_BUDGET_FRAC", "0.5"))
        _nav_cap = max(8, int(round(_nav_frac * vggt_max_frames)))
        if len(nav_names) > _nav_cap:
            _paired_nav = sorted(zip(nav_names, nav_bboxes),
                                 key=lambda nb: int(nb[0].split(".")[0]))
            _idx = np.unique(np.linspace(0, len(_paired_nav) - 1, _nav_cap).round().astype(int))
            _kept = [_paired_nav[i] for i in _idx]
            print(f"[filter_frames] Nav cap: {len(nav_names)} nav frames exceed "
                  f"{_nav_frac:.0%} of the {vggt_max_frames}-frame budget; uniform-subsampled "
                  f"to {len(_kept)} so the manipulation carry is not starved "
                  f"(MOMA_NAV_BUDGET_FRAC to change).")
            nav_names = [n for n, _ in _kept]
            nav_bboxes = [b for _, b in _kept]

        # Cap man-frame count so total stays within VGGT's max budget
        # (ref-frame splice + VGGT's own [:400] truncation can clip the natsort tail
        # otherwise — frame this against vggt_max_frames - len(nav) and uniform-subsample).
        budget_for_man = max(0, vggt_max_frames - len(nav_names))
        if len(man_names) > budget_for_man:
            paired = sorted(zip(man_names, man_bboxes), key=lambda nb: int(nb[0].split(".")[0]))
            if budget_for_man == 0:
                kept_paired = []
            else:
                idx = np.unique(np.linspace(0, len(paired) - 1, budget_for_man).round().astype(int))
                kept_paired = [paired[i] for i in idx]
            man_names = [n for n, _ in kept_paired]
            man_bboxes = [b for _, b in kept_paired]
            print(f"[filter_frames] Man cap: budget={vggt_max_frames} - nav={len(nav_names)} = {budget_for_man}; "
                  f"uniform-subsampled man to {len(man_names)} frames.")

        # Merge and sort by frame index
        combined = sorted(zip(nav_names + man_names, nav_bboxes + man_bboxes),
                          key=lambda x: int(x[0].split(".")[0]))
        names = [x[0] for x in combined]
        filtered_bboxes = [x[1] for x in combined]
    else:
        names, filtered_bboxes = _filter_man_frames(
            all_candidates, mask_dir, masks_rgb_dir, size_threshold, maximum_gap, center_crop,
            workers=workers, min_mask_pixels=min_mask_pixels,
        )

    if post_filter_stride and post_filter_stride > 1:
        before = len(names)
        names = names[::post_filter_stride]
        filtered_bboxes = filtered_bboxes[::post_filter_stride]
        print(f"[filter_frames] post_filter_stride={post_filter_stride}: {before} -> {len(names)} frames")

    return (names, filtered_bboxes) if return_bboxes else names


def filter_masks_by_size(mask_dir, top_percent=10.0):
    """Return mask filenames whose normalized size exceeds the top percentile."""
    if not 0 < top_percent < 100:
        raise ValueError("top_percent must be between 0 and 100.")
    candidates = [f for f in natsorted(os.listdir(mask_dir))
                  if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    if not candidates:
        raise RuntimeError(f"No mask images found in {mask_dir}.")
    mask_sizes, valid_names = [], []
    for name in candidates:
        mask = cv2.imread(os.path.join(mask_dir, name), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        mask_sizes.append(get_mask_size(mask))
        valid_names.append(name)
    if not mask_sizes:
        raise RuntimeError("No valid masks to process; all reads failed.")
    mask_sizes = np.array(mask_sizes, dtype=np.float32)
    threshold = float(np.percentile(mask_sizes, 100 - top_percent))
    return [n for n, s in zip(valid_names, mask_sizes) if s > threshold]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Filter masks based on movement or size.")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--object-index", type=int, default=None)
    parser.add_argument("--iou-threshold", type=float, default=0.8)
    parser.add_argument("--maximum-gap", type=int, default=20)
    parser.add_argument("--drop_last_k", type=int, default=0)
    parser.add_argument("--center-crop", action="store_true", default=False)
    parser.add_argument("--save-bboxes", action="store_true")
    parser.add_argument("--nav_demos", nargs="+", default=None,
                        help="Nav demo names to include. Required when --metadata_json is set.")
    parser.add_argument("--man_demos", nargs="+", default=None,
                        help="Subset of man demo names to process. If omitted, all man demos from metadata are used.")
    parser.add_argument("--metadata_json", type=str, default=None,
                        help="Path to metadata.json with nav/man demo lists.")
    parser.add_argument("--start_end_json", type=str, default=None,
                        help="Path to global_start_end_frames.json.")
    parser.add_argument("--scene_colmap_model", type=str, default=None,
                        help="Path to scene COLMAP sparse model. When set with --nav_demos, "
                             "nav frames are selected by scene registration + mask-size threshold.")
    parser.add_argument("--nav-stride", type=int, default=3,
                        help="Subsample the chosen nav demo's kept frames to every Nth (default: 3 — keep 1/3). "
                             "Set 1 to keep all.")
    parser.add_argument("--nav-last-n", type=int, default=None,
                        help="If set, restrict each nav demo's candidate interval to its last N frames "
                             "before IoU/stride filtering. Useful when only the last portion of a nav clip "
                             "captures the object well (rest is approach/idle).")
    parser.add_argument("--post-filter-stride", type=int, default=1,
                        help="After all IoU/nav/man filtering produces the kept set, take every Nth "
                             "frame (default 1 = no downsample). Halves VGGT input when set to 2.")
    parser.add_argument("--vggt-max-frames", type=int, default=400,
                        help="Total frame budget for VGGT (default 400 = VGGT's hard cap). After nav frames are "
                             "selected and stride-subsampled, man frames are uniform-subsampled to fit "
                             "(budget - len(nav)).")
    parser.add_argument("--keep-first-frame-per-demo", action="store_true", default=True,
                        help="Force-keep the first frame of each demo in the whitelist (man + nav) by "
                             "splicing it into the always-keep set after filtering. Anchors VGGT "
                             "registration to a known frame per demo. Default on.")
    parser.add_argument("--no-keep-first-frame-per-demo", dest="keep_first_frame_per_demo",
                        action="store_false")
    parser.add_argument("--keep-last-frame-per-demo", action="store_true", default=True,
                        help="Force-keep the last frame of each man demo via --always-keep. "
                             "Anchors VGGT registration to the end of the clip. Default on.")
    parser.add_argument("--no-keep-last-frame-per-demo", dest="keep_last_frame_per_demo",
                        action="store_false")
    parser.add_argument("--skip-median-filter", action="store_true", default=False,
                        help="Skip median bbox size filtering for nav frames.")
    parser.add_argument("--always-keep", nargs="+", default=None,
                        help="Frame filenames (e.g. '001171.png') that must survive every filter step. "
                             "Used to preserve reference frames through IoU/median/interval filtering.")
    parser.add_argument("--exclude-frames", nargs="+", default=None,
                        help="Frame filenames (e.g. '003376.png') that must be removed from the filtered "
                             "set, overriding both IoU keep and --always-keep. Use to drop known-bad frames.")
    parser.add_argument("--min-mask-pixels", type=int, default=10000,
                        help="Minimum mask foreground pixel count to keep a man frame. Default 10000.")
    parser.add_argument("--nav-min-area-ratio", type=float, default=1.5,
                        help="Discard nav frames whose mask pixel area is smaller than "
                             "(median man-frame area) / RATIO. Default 1.5 (e.g. man median "
                             "120k => nav threshold 80k). Set <= 0 to disable.")
    parser.add_argument("--workers", type=int, default=48,
                        help="Thread-pool workers for parallel mask prefetch. Default: 48 (host has 96 cores; leave headroom for parallel runs).")
    return parser.parse_args()


def main():
    args = parse_args()

    root_dir = args.input_dir
    out_dir = args.output_dir
    if args.object_index is not None:
        mask_dir = os.path.join(root_dir, f"masks_{args.object_index}")
        masks_rgb_dir = os.path.join(root_dir, f"masked_rgb_{args.object_index}")
    else:
        mask_dir = os.path.join(root_dir, "masks")
        masks_rgb_dir = os.path.join(root_dir, "masked_rgb")

    print(f"[filter_frames] input_dir:     {root_dir}")
    print(f"[filter_frames] mask_dir:      {mask_dir}")
    print(f"[filter_frames] masks_rgb_dir: {masks_rgb_dir}")
    print(f"[filter_frames] output_dir:    {out_dir}")
    print(f"[filter_frames] iou_threshold: {args.iou_threshold}  "
          f"maximum_gap: {args.maximum_gap}  center_crop: {args.center_crop}")

    total_candidates = len([f for f in os.listdir(mask_dir)
                            if f.lower().endswith((".png", ".jpg", ".jpeg"))])
    print(f"[filter_frames] Total candidate frames: {total_candidates}")

    nav_intervals, man_intervals = None, None
    if (args.nav_demos or args.man_demos) and args.metadata_json and args.start_end_json:
        nav_intervals, man_intervals = build_nav_man_intervals(
            args.nav_demos or [], args.metadata_json, args.start_end_json,
            man_demos=args.man_demos,
            nav_last_n=args.nav_last_n,
        )
        print(f"[filter_frames] Nav intervals: {len(nav_intervals)}, "
              f"Man intervals: {len(man_intervals)}")

    if args.scene_colmap_model:
        print(f"[filter_frames] scene_colmap_model: {args.scene_colmap_model}")

    print(f"[filter_frames] Starting frame filtering...")
    filtered_masks, filtered_bboxes = remove_stationary_frames(
        mask_dir, masks_rgb_dir,
        size_threshold=args.iou_threshold,
        maximum_gap=args.maximum_gap,
        return_bboxes=True,
        center_crop=args.center_crop,
        nav_intervals=nav_intervals,
        man_intervals=man_intervals,
        nav_demos=args.nav_demos,
        scene_colmap_model=args.scene_colmap_model,
        skip_median_filter=args.skip_median_filter,
        workers=args.workers,
        nav_stride=args.nav_stride,
        vggt_max_frames=args.vggt_max_frames,
        post_filter_stride=args.post_filter_stride,
        min_mask_pixels=args.min_mask_pixels,
        nav_min_area_ratio=args.nav_min_area_ratio,
    )
    print(f"[filter_frames] Kept {len(filtered_masks)}/{total_candidates} frames.")

    # Force-include the first frame (in merged numbering = global_se[demo][0])
    # of every MAN demo in the whitelist. Provides VGGT one anchor per
    # manipulation clip even if the IoU filter would have dropped them all.
    # Nav demos are excluded because the filter's nav-side logic already
    # picks one demo and stride-subsamples — adding a per-nav-demo anchor
    # would defeat that selection.
    if args.keep_first_frame_per_demo and args.start_end_json:
        try:
            se_full = json.load(open(args.start_end_json))
            whitelist_demos = list(args.man_demos or [])
            if not whitelist_demos:
                # Best-effort fallback: when no explicit man whitelist, try metadata.json
                # to identify man demos. If unavailable, skip rather than anchor every demo.
                if args.metadata_json and os.path.isfile(args.metadata_json):
                    md = _load_metadata_normalized(args.metadata_json)
                    whitelist_demos = list(md.get("man", []))
            first_frames = []
            for d in whitelist_demos:
                if d in se_full:
                    first_frames.append(f"{int(se_full[d][0]):06d}.png")
            existing = set(args.always_keep or [])
            new = [f for f in first_frames if f not in existing]
            args.always_keep = list(args.always_keep or []) + new
            print(f"[filter_frames] keep-first-frame-per-demo: appending {len(new)} man-demo anchor "
                  f"frame(s) to --always-keep.")
        except Exception as e:
            print(f"[filter_frames] keep-first-frame-per-demo skipped ({e}).")

    if args.keep_last_frame_per_demo and args.start_end_json:
        try:
            se_full = json.load(open(args.start_end_json))
            whitelist_demos = list(args.man_demos or [])
            if not whitelist_demos:
                if args.metadata_json and os.path.isfile(args.metadata_json):
                    md = _load_metadata_normalized(args.metadata_json)
                    whitelist_demos = list(md.get("man", []))
            last_frames = []
            for d in whitelist_demos:
                if d in se_full:
                    last_frames.append(f"{int(se_full[d][1]):06d}.png")
            existing = set(args.always_keep or [])
            new = [f for f in last_frames if f not in existing]
            args.always_keep = list(args.always_keep or []) + new
            print(f"[filter_frames] keep-last-frame-per-demo: appending {len(new)} man-demo end "
                  f"frame(s) to --always-keep.")
        except Exception as e:
            print(f"[filter_frames] keep-last-frame-per-demo skipped ({e}).")

    if args.always_keep:
        all_present = set(os.listdir(mask_dir))
        kept_set = set(filtered_masks)
        added = []
        for name in args.always_keep:
            if name not in all_present:
                print(f"[filter_frames] WARN: --always-keep frame {name} not in mask_dir; cannot add.")
                continue
            if name in kept_set:
                continue
            filtered_masks.append(name)
            filtered_bboxes.append(None)  # bbox unknown; downstream code tolerates None
            added.append(name)
        if added:
            print(f"[filter_frames] --always-keep added {len(added)} frame(s) back: {added}")

    if args.exclude_frames:
        excl = set(args.exclude_frames)
        before = len(filtered_masks)
        paired = [(n, b) for n, b in zip(filtered_masks, filtered_bboxes) if n not in excl]
        filtered_masks = [n for n, _ in paired]
        filtered_bboxes = [b for _, b in paired]
        print(f"[filter_frames] --exclude-frames: dropped {before - len(filtered_masks)} frame(s) "
              f"from kept set ({sorted(excl)}).")

    if args.drop_last_k > 0:
        batch_out = f"{out_dir}_no_last_{args.drop_last_k}"
    else:
        batch_out = out_dir

    os.makedirs(f"{batch_out}/images", exist_ok=True)
    os.makedirs(f"{batch_out}/images_cropped", exist_ok=True)
    if args.save_bboxes:
        os.makedirs(f"{batch_out}/bboxes", exist_ok=True)

    print(f"[filter_frames] Copying {len(filtered_masks)} images to {batch_out}/images ...")
    n_copied = 0
    n_missing = 0
    for i, img_name in enumerate(filtered_masks):
        if i % 200 == 0:
            print(f"[filter_frames]   Copying {i}/{len(filtered_masks)}...")

        index = str(int(img_name.split(".")[0])).zfill(6) + ".png"
        src_path = os.path.join(masks_rgb_dir, index)
        if not os.path.exists(src_path):
            index = str(int(index[:-4])).zfill(4) + ".png"
            src_path = os.path.join(masks_rgb_dir, index)

        # Tolerate missing source (e.g. when frames are deleted between iteration and copy):
        # log & skip rather than crashing the whole copy step.
        if not os.path.exists(src_path):
            n_missing += 1
            print(f"[filter_frames] WARN: src missing for {img_name} (tried {index}); skipping copy.")
            continue
        try:
            shutil.copy(src_path, os.path.join(f"{batch_out}/images", img_name))
            n_copied += 1
        except FileNotFoundError as e:
            n_missing += 1
            print(f"[filter_frames] WARN: copy failed for {img_name}: {e}")
            continue

        rgb = cv2.imread(src_path)
        if rgb is not None:
            cv2.imwrite(os.path.join(f"{batch_out}/images_cropped", img_name),
                        apply_center_crop(rgb))

        if args.save_bboxes:
            mask_img = cv2.imread(os.path.join(mask_dir, img_name))
            x, y, w, h = filtered_bboxes[i]
            if x is None or y is None:
                continue  # always-keep entries have no bbox
            boxed = mask_img.copy()
            cv2.rectangle(boxed, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.imwrite(os.path.join(f"{batch_out}/bboxes", img_name), boxed)

    print(f"[filter_frames] Copy summary: copied={n_copied}, missing/skipped={n_missing}")
    print(f"[filter_frames] Done. Output written to {batch_out}")


if __name__ == "__main__":
    main()
