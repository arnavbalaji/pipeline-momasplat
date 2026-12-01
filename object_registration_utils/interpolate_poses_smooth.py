#!/usr/bin/env python3
"""
interpolate_poses_smooth.py

Extended pose interpolation with three improvements over
interpolate_frames_with_outlier_detection.py:

  1. Smoothness filtering: drops keyframes that don't move enough to
     matter (suppresses COLMAP jitter).

  2. Cyclic outlier detection (per segment): removes backtracking
     A→B→A keyframes where B is a transient detour that returns near A.

  3. Ease-in interpolation via global arc-length parameterization:
     changes are bigger towards the END of each segment (slow start,
     fast finish), correcting the front-loaded behaviour of plain
     piecewise-linear interpolation.

Output .npz format is identical to the original script plus extra
metadata keys.

Calibrated defaults for 27th_feb_exp3 object datasets:
  --ease_power      2.0   (quadratic ease-in)
  --cyclic_ratio    0.45  (catches observed ratios 0.311 and 0.413)
  --cyclic_min_dist 0.1   (genuine cyclic had d(A,B)=0.578; filters out tiny wobbles)
  --smooth_trans_thr 0.03  (below 25th pct of keyframe-to-keyframe dist)
  --smooth_rot_thr   2.0   (near median inter-keyframe rotation)
  --se3_rot_weight   1.0   (balances translation & rotation at this scale)
"""

import argparse
import json
import os
import sys

import numpy as np

# ★ This script is launched with its OWN directory as cwd, but `processing_utils` lives at the
#   repo root one level up -- so the import below raised ModuleNotFoundError and killed the last
#   sub-step of the object stage, after VGGT, the Sim(3) and 60k steps of splat training had all
#   succeeded. Put the repo root on sys.path so it works from any cwd.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from processing_utils.gsplat_path_utils import configure_vendored_gsplat_paths

configure_vendored_gsplat_paths(include_repo_root=True)

from examples.datasets.colmap import Parser
from interpolation_utils import (
    get_frame_id_from_name,
    rotmat_to_quat,
    slerp,
    quat_to_rotmat,
)
from detect_outliers import detect_pose_outliers


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def rotation_angle_deg(R0: np.ndarray, R1: np.ndarray) -> float:
    """Geodesic angle (degrees) between two 3x3 rotation matrices."""
    dR = R0.T @ R1
    cos_a = np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_a)))


def se3_distance(T0: np.ndarray, T1: np.ndarray, rot_weight: float = 1.0) -> float:
    """
    Scalar SE(3) distance combining translation and rotation.

        d = ||t0 - t1|| + rot_weight * angle(R0, R1)   [angle in radians]

    Args:
        T0, T1:     (4,4) cam2world transforms.
        rot_weight: weight applied to rotation (radians).
                    1.0 balances translation (units) and rotation (rad)
                    for scenes where typical keyframe translation ~0.1-0.5
                    and rotation ~0.04-0.1 rad.
    """
    t_dist = float(np.linalg.norm(T0[:3, 3] - T1[:3, 3]))
    r_dist = float(np.radians(rotation_angle_deg(T0[:3, :3], T1[:3, :3])))
    return t_dist + rot_weight * r_dist


# ---------------------------------------------------------------------------
# Feature 1: Smoothness filter
# ---------------------------------------------------------------------------

def apply_smoothness_filter(
    kf_indices: list,
    camtoworlds: np.ndarray,
    trans_thr: float,
    rot_thr_deg: float,
) -> tuple:
    """
    Drop keyframes that barely move relative to the previous kept frame.

    A keyframe is dropped if BOTH conditions hold:
        trans_thr  > 0  AND  ||t_curr - t_prev|| < trans_thr
        rot_thr_deg > 0  AND  angle(R_prev, R_curr)  < rot_thr_deg

    First and last keyframes are always kept.

    Returns:
        filtered_indices: pruned list
        n_dropped:        number of dropped keyframes
    """
    if len(kf_indices) <= 2:
        return list(kf_indices), 0
    if trans_thr <= 0.0 and rot_thr_deg <= 0.0:
        return list(kf_indices), 0

    kept = [kf_indices[0]]
    n_dropped = 0
    for i in range(1, len(kf_indices) - 1):
        prev_i = kept[-1]
        curr_i = kf_indices[i]
        T_prev = camtoworlds[prev_i]
        T_curr = camtoworlds[curr_i]

        trans_small = (trans_thr > 0.0) and (
            float(np.linalg.norm(T_curr[:3, 3] - T_prev[:3, 3])) < trans_thr
        )
        rot_small = (rot_thr_deg > 0.0) and (
            rotation_angle_deg(T_prev[:3, :3], T_curr[:3, :3]) < rot_thr_deg
        )

        if trans_small and rot_small:
            n_dropped += 1
        else:
            kept.append(curr_i)

    kept.append(kf_indices[-1])
    return kept, n_dropped


# ---------------------------------------------------------------------------
# Feature 3: Cyclic outlier filter
# ---------------------------------------------------------------------------

def apply_cyclic_filter(
    kf_indices: list,
    camtoworlds: np.ndarray,
    cyclic_ratio: float,
    cyclic_min_dist: float,
    rot_weight: float,
) -> tuple:
    """
    Iteratively remove backtracking (A→B→A) keyframes within a segment.

    Keyframe K_curr (B) is a cyclic outlier when BOTH conditions hold:

        1. se3_distance(A, B) >= cyclic_min_dist
           (the detour was large enough to be a real excursion, not noise)

        2. se3_distance(A, C) < cyclic_ratio * se3_distance(A, B)
           (after the detour, the camera returns close to where it started)

    Iteration proceeds in fixed-point style: one full pass marks all
    current candidates, removes them en-masse, then repeats until stable.
    First and last keyframes are always preserved.

    Returns:
        filtered_indices: pruned list
        n_dropped:        total removed across all iterations
    """
    if cyclic_ratio <= 0.0:
        return list(kf_indices), 0

    indices = list(kf_indices)
    total_dropped = 0

    while True:
        if len(indices) < 3:
            break
        to_remove = set()
        for j in range(1, len(indices) - 1):
            T_prev = camtoworlds[indices[j - 1]]
            T_curr = camtoworlds[indices[j]]
            T_next = camtoworlds[indices[j + 1]]
            d_pc = se3_distance(T_prev, T_curr, rot_weight)
            # condition 1: detour must be large enough to be meaningful
            if d_pc < max(cyclic_min_dist, 1e-9):
                continue
            d_pn = se3_distance(T_prev, T_next, rot_weight)
            # condition 2: camera returns close to start of detour
            if d_pn < cyclic_ratio * d_pc:
                to_remove.add(j)
        if not to_remove:
            break
        indices = [v for k, v in enumerate(indices) if k not in to_remove]
        total_dropped += len(to_remove)

    return indices, total_dropped


# ---------------------------------------------------------------------------
# Feature 2: Per-pair ease-in interpolation
# ---------------------------------------------------------------------------

def interpolate_at_alpha(T0: np.ndarray, T1: np.ndarray, alpha: float) -> np.ndarray:
    """
    Interpolate between T0 and T1 at a single arbitrary alpha ∈ [0, 1].

    Rotation: SLERP in quaternion space.
    Translation: linear.
    """
    alpha = float(np.clip(alpha, 0.0, 1.0))
    q0 = rotmat_to_quat(T0[:3, :3])
    q1 = rotmat_to_quat(T1[:3, :3])
    qi = slerp(q0, q1, alpha)
    Ri = quat_to_rotmat(qi)
    ti = (1.0 - alpha) * T0[:3, 3] + alpha * T1[:3, 3]
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Ri
    T[:3, 3] = ti
    return T


# ---------------------------------------------------------------------------
# Boundary helpers (copied from original script)
# ---------------------------------------------------------------------------

def find_prev_valid_frame(image_names: np.ndarray, target_name: str):
    target_frame_id = get_frame_id_from_name(target_name)
    frame_ids = np.array([get_frame_id_from_name(n) for n in image_names], dtype=np.int32)
    pos = int(np.searchsorted(frame_ids, target_frame_id, side="left") - 1)
    if pos < 0:
        return None
    return int(np.where(image_names == image_names[pos])[-1][0])


def find_next_valid_frame(image_names: np.ndarray, target_name: str):
    target_frame_id = get_frame_id_from_name(target_name)
    frame_ids = np.array([get_frame_id_from_name(n) for n in image_names], dtype=np.int32)
    pos = int(np.searchsorted(frame_ids, target_frame_id, side="right"))
    if pos >= len(image_names):
        return None
    return int(np.where(image_names == image_names[pos])[0][0])


# ---------------------------------------------------------------------------
# Main segment builder
# ---------------------------------------------------------------------------

def build_dense_segment_smooth(
    image_names: np.ndarray,
    camtoworlds: np.ndarray,
    frame_ids: np.ndarray,
    start_name: str,
    end_name: str,
    outlier_indices: set,
    interpolate_to_end: bool,
    smooth_trans_thr: float,
    smooth_rot_thr: float,
    ease_power: float,
    se3_rot_weight: float,
    cyclic_ratio: float,
    cyclic_min_dist: float,
    find_prev_start: bool = False,
    demo_min_frame: int = None,
    demo_max_frame: int = None,
    interpolate_back: int = 0,
) -> tuple:
    """
    Build a dense frame sequence for one segment.

    Returns:
        seg_frames:        List[int]
        seg_Ts:            List[np.ndarray (4,4)]
        start_i:           int or None
        end_i:             int or None
        last_valid_i:      int or None
        desired_end_frame: int or None
        meta_extra:        dict  (n_smoothness_dropped, n_cyclic_dropped,
                                  n_keyframes_after_filtering)
    """
    empty = ([], [], None, None, None, None, {})

    # Inclusive demo window helper (matches forward/backward scan convention).
    def _in_demo(idx):
        if idx is None:
            return False
        f = int(frame_ids[idx])
        if demo_min_frame is not None and f < demo_min_frame:
            return False
        if demo_max_frame is not None and f > demo_max_frame:
            return False
        return True

    # --- resolve start ---
    target_fid = int(get_frame_id_from_name(start_name))
    sorted_fids = np.array(
        [int(get_frame_id_from_name(n)) for n in image_names], dtype=np.int32
    )

    def _scan_forward_non_outlier(start_pos):
        """Walk forward from start_pos, return first non-outlier index inside
        the demo window. Trims the segment to begin at the first available
        registered frame; no fixed-radius bound around target_fid."""
        for i in range(start_pos, len(image_names)):
            f = int(sorted_fids[i])
            if demo_max_frame is not None and f > demo_max_frame:
                return None
            if i in outlier_indices:
                continue
            return i
        return None

    def _scan_backward_non_outlier(start_pos):
        """Walk backward from start_pos, return first non-outlier index inside
        the demo window. Trims the segment to begin at the first available
        registered frame; no fixed-radius bound around target_fid."""
        for i in range(start_pos, -1, -1):
            f = int(sorted_fids[i])
            if demo_min_frame is not None and f < demo_min_frame:
                return None
            if i in outlier_indices:
                continue
            return i
        return None

    used_fallback_start = False
    start_matches = np.where(image_names == start_name)[0]
    if (
        len(start_matches) > 0
        and int(start_matches[0]) not in outlier_indices
        and _in_demo(int(start_matches[0]))
    ):
        start_i = int(start_matches[0])
    else:
        used_fallback_start = True
        # Walk forward and backward from target, skipping outliers, staying
        # inside the demo window and within 100 frames of start_name. Pick the
        # closer of the two surviving candidates.
        next_pos = int(np.searchsorted(sorted_fids, target_fid, side="left"))
        prev_pos = next_pos - 1
        next_idx = _scan_forward_non_outlier(next_pos)
        prev_idx = _scan_backward_non_outlier(prev_pos)

        prev_f = None if prev_idx is None else int(sorted_fids[prev_idx])
        next_f = None if next_idx is None else int(sorted_fids[next_idx])

        if prev_f is None and next_f is None:
            print(
                f"Skipping segment: no non-outlier start frame near {start_name} "
                f"within demo window [{demo_min_frame}, {demo_max_frame}]."
            )
            return empty
        if prev_f is None:
            start_i = int(next_idx)
        elif next_f is None:
            start_i = int(prev_idx)
        else:
            d_prev = abs(prev_f - target_fid)
            d_next = abs(next_f - target_fid)
            if d_prev < d_next or (d_prev == d_next and find_prev_start):
                start_i = int(prev_idx)
            else:
                start_i = int(next_idx)
        print(
            f"  fallback start: requested={start_name} -> "
            f"resolved={image_names[start_i]} (idx={start_i})"
        )

    desired_end_frame = int(get_frame_id_from_name(end_name))

    end_matches = np.where(image_names == end_name)[0]
    if len(end_matches) > 0 and _in_demo(int(end_matches[0])):
        end_i = int(end_matches[0])
    else:
        end_i = None
        if not interpolate_to_end:
            target_eid = int(get_frame_id_from_name(end_name))

            def _end_ok(idx):
                if idx is None:
                    return None
                f = int(get_frame_id_from_name(image_names[idx]))
                if demo_min_frame is not None and f < demo_min_frame:
                    return None
                if demo_max_frame is not None and f > demo_max_frame:
                    return None
                return f

            prev_e = find_prev_valid_frame(image_names, end_name)
            next_e = find_next_valid_frame(image_names, end_name)
            prev_ef = _end_ok(prev_e)
            next_ef = _end_ok(next_e)

            if prev_ef is None and next_ef is None:
                print(
                    f"Skipping segment: no valid end frame near {end_name} "
                    f"within demo window [{demo_min_frame}, {demo_max_frame}]."
                )
                return empty
            if prev_ef is None:
                end_i = int(next_e)
            elif next_ef is None:
                end_i = int(prev_e)
            else:
                # Prefer the closer one; tie-break toward prev (keeps fill
                # bounded by registered keyframes).
                end_i = int(prev_e) if abs(prev_ef - target_eid) <= abs(next_ef - target_eid) else int(next_e)
            print("Using fallback valid frame for end_name:", image_names[end_i])
            desired_end_frame = int(get_frame_id_from_name(image_names[end_i]))

    # Cap the search by the demo window so we never reach across into the
    # next demo's keyframes.
    capped_end = desired_end_frame
    if demo_max_frame is not None:
        capped_end = min(capped_end, int(demo_max_frame))
    pos = int(np.searchsorted(frame_ids, capped_end, side="right") - 1)
    # Walk back into the demo window if searchsorted landed outside it.
    while pos >= 0 and not _in_demo(pos):
        pos -= 1
    if pos < start_i:
        print(
            f"Skipping segment: desired_end_frame={desired_end_frame} (capped={capped_end}) "
            f"is before start frame {frame_ids[start_i]} (start_name={start_name}) "
            f"or outside demo window [{demo_min_frame}, {demo_max_frame}]."
        )
        return empty

    last_valid_i = pos
    while last_valid_i in outlier_indices or not _in_demo(last_valid_i):
        last_valid_i -= 1
        if last_valid_i < start_i:
            raise ValueError("No non-outlier in-demo keyframes up to desired_end_frame.")

    if (end_i is not None) and (not interpolate_to_end):
        if last_valid_i > end_i:
            last_valid_i = end_i

    # --- collect non-outlier in-demo keyframe indices in [start_i, last_valid_i] ---
    kf_indices = [
        i for i in range(start_i, last_valid_i + 1)
        if i not in outlier_indices and _in_demo(i)
    ]

    if len(kf_indices) == 0:
        print("Skipping segment: no valid keyframes.")
        return empty

    # --- Feature 1: smoothness filter ---
    kf_indices, n_smooth = apply_smoothness_filter(
        kf_indices, camtoworlds, smooth_trans_thr, smooth_rot_thr
    )
    if n_smooth:
        print(f"  [smooth] dropped {n_smooth} near-stationary keyframes")

    # --- Feature 3: cyclic outlier filter ---
    kf_indices, n_cyclic = apply_cyclic_filter(
        kf_indices, camtoworlds, cyclic_ratio, cyclic_min_dist, se3_rot_weight
    )
    if n_cyclic:
        print(f"  [cyclic] dropped {n_cyclic} backtracking keyframes")

    meta_extra = dict(
        n_smoothness_dropped=n_smooth,
        n_cyclic_dropped=n_cyclic,
        n_keyframes_after_filtering=len(kf_indices),
    )

    # --- edge case: single keyframe ---
    if len(kf_indices) == 1:
        only_f = int(frame_ids[kf_indices[0]])
        only_T = camtoworlds[kf_indices[0]]
        tail_end = desired_end_frame
        if demo_max_frame is not None:
            tail_end = min(tail_end, int(demo_max_frame))
        seg_frames = list(range(only_f, tail_end + 1))
        seg_Ts = [only_T] * len(seg_frames)
        return seg_frames, seg_Ts, start_i, end_i, last_valid_i, desired_end_frame, meta_extra

    # --- Feature 2: per-pair ease-in interpolation ---
    # Within each consecutive keyframe pair (f0, f1), intermediate frame f gets:
    #   alpha = ((f - f0) / (f1 - f0)) ^ ease_power
    # ease_power > 1 → slow start, bigger changes towards the end of each gap.
    # Keyframe values are reproduced exactly at their own frame times (alpha=0 or 1).
    kf_fids = np.array([int(frame_ids[i]) for i in kf_indices], dtype=np.int32)
    f_start = int(kf_fids[0])
    f_end   = int(kf_fids[-1])

    seg_frames = []
    seg_Ts = []

    # --- Optional back-extrapolation: hold the first kept keyframe pose ---
    # Triggered only when start was resolved via fallback and the requested
    # target frame id is earlier than the first kept keyframe. Prepends up to
    # `interpolate_back` constant-pose frames before f_start.
    if used_fallback_start and interpolate_back > 0 and target_fid < f_start:
        T_first = camtoworlds[kf_indices[0]]
        back_lo = target_fid
        if demo_min_frame is not None:
            back_lo = max(back_lo, int(demo_min_frame))
        back_n = min(interpolate_back, f_start - back_lo)
        back_frames = list(range(f_start - back_n, f_start))
        for f in back_frames:
            seg_frames.append(f)
            seg_Ts.append(T_first)
        print(f"  back-hold {back_n} frames "
              f"[{back_frames[0]}..{back_frames[-1]}] before f_start={f_start} "
              f"(target_fid={target_fid})")

    idx = 0  # current keyframe pointer
    while idx < len(kf_indices) - 1:
        f0 = int(kf_fids[idx])
        f1 = int(kf_fids[idx + 1])
        T0 = camtoworlds[kf_indices[idx]]
        T1 = camtoworlds[kf_indices[idx + 1]]
        gap = f1 - f0
        if gap <= 0:
            raise ValueError(f"Non-positive frame gap ({gap}) between frames {f0} and {f1}")

        # Add the starting keyframe of this pair
        seg_frames.append(f0)
        seg_Ts.append(T0)

        # Fill intermediate frames f0+1 .. f1-1 with eased alpha
        for f in range(f0 + 1, f1):
            t = (f - f0) / gap
            alpha = t ** ease_power
            seg_frames.append(f)
            seg_Ts.append(interpolate_at_alpha(T0, T1, alpha))

        idx += 1

    # Add the final keyframe
    seg_frames.append(int(kf_fids[-1]))
    seg_Ts.append(camtoworlds[kf_indices[-1]])

    # --- hold last pose if interpolate_to_end (clamped to demo window) ---
    T_last = seg_Ts[-1]
    if interpolate_to_end and desired_end_frame > f_end:
        tail_end = desired_end_frame
        if demo_max_frame is not None:
            tail_end = min(tail_end, int(demo_max_frame))
        for f in range(f_end + 1, tail_end + 1):
            seg_frames.append(f)
            seg_Ts.append(T_last)

    return seg_frames, seg_Ts, start_i, end_i, last_valid_i, desired_end_frame, meta_extra


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Interpolate cam2world poses between COLMAP keyframes with:\n"
            "  (1) smoothness filtering,\n"
            "  (2) cyclic (backtracking) outlier detection per segment,\n"
            "  (3) ease-in via per-pair local alpha easing.\n"
            "Drop-in replacement for interpolate_frames_with_outlier_detection.py."
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    # --- original args ---
    ap.add_argument("--data_dir", type=str, required=True)
    ap.add_argument("--factor", type=int, default=1)
    ap.add_argument("--normalize", action="store_true")
    ap.add_argument("--test_every", type=int, default=8)
    ap.add_argument(
        "--il_start_end_frames_path", type=str, default=None,
        help="JSON file with {key: [start_frame_id, end_frame_id]} pairs. "
             "Ignored when --single_segment is set.",
    )
    ap.add_argument(
        "--name_prefix", type=str, default="",
        help="Filter COLMAP images to those whose basename starts with this "
             "prefix (e.g. 'vid3_'). Also used to construct start/end image "
             "names as f'{prefix}{frame_id:06d}.png'.",
    )
    ap.add_argument(
        "--single_segment", action="store_true",
        help="Skip JSON; build one segment spanning "
             "[min..max] of filtered registered frames.",
    )
    ap.add_argument("--out_npz", type=str, default="interp_cam2world_smooth.npz")
    ap.add_argument("--k", type=int, default=10,
                    help="kNN neighbors for global outlier detection")
    ap.add_argument("--perc", type=float, default=90.0,
                    help="Percentile threshold for global outlier detection")
    ap.add_argument(
        "--interpolate_to_end", action="store_true",
        help="If set, end_name may be missing; hold last pose to desired end frame.",
    )
    # --- new args ---
    ap.add_argument(
        "--smooth_trans_thr", type=float, default=0.05,
        help=(
            "Smoothness: drop a keyframe if its translation change from the\n"
            "previous kept keyframe is below this threshold (world units).\n"
            "Set 0 to disable. Both --smooth_trans_thr and --smooth_rot_thr\n"
            "must be exceeded together for a frame to be dropped.\n"
            "Default: 0.05 (calibrated for 27th_feb_exp3 scale)."
        ),
    )
    ap.add_argument(
        "--smooth_rot_thr", type=float, default=3.0,
        help=(
            "Smoothness: drop a keyframe if its rotation change from the\n"
            "previous kept keyframe is below this threshold (degrees).\n"
            "Set 0 to disable.\n"
            "Default: 3.0."
        ),
    )
    ap.add_argument(
        "--ease_power", type=float, default=1.0,
        help=(
            "Ease-in exponent for global arc-length interpolation.\n"
            "1.0 = linear (same as original modulo arc-length vs frame-time).\n"
            "2.0 = quadratic ease-in (slow start, bigger changes towards end).\n"
            "Default: 1.5."
        ),
    )
    ap.add_argument(
        "--se3_rot_weight", type=float, default=1.0,
        help=(
            "Weight on rotation (radians) in the SE(3) distance metric used\n"
            "by arc-length, smoothness, and cyclic detection.\n"
            "1.0 balances translation and rotation at the 27th_feb_exp3 scale.\n"
            "Default: 1.0."
        ),
    )
    ap.add_argument(
        "--cyclic_ratio", type=float, default=0,
        help=(
            "Cyclic outlier threshold: keyframe K_curr is dropped if\n"
            "  se3_distance(K_prev, K_next) < cyclic_ratio * se3_distance(K_prev, K_curr)\n"
            "i.e. the camera returns within cyclic_ratio of its detour distance.\n"
            "Lower = less aggressive. 0 = disabled.\n"
            "Default: 0.45 (catches observed ratios 0.311 and 0.413 in 27th_feb_exp3)."
        ),
    )
    ap.add_argument(
        "--find_prev_start", action="store_true",
        help=(
            "When start_name is not in COLMAP, search backward for the\n"
            "previous valid frame instead of forward. Useful for scene\n"
            "interpolation where the segment starts at nav_start and the\n"
            "nearest keyframe may be before it."
        ),
    )
    ap.add_argument(
        "--interpolate_back", type=int, default=0,
        help=(
            "When start_name is resolved via fallback to a later frame than\n"
            "requested, prepend up to this many frames before the resolved\n"
            "start, each holding the first kept keyframe's pose constant.\n"
            "Default: 0 (disabled)."
        ),
    )
    ap.add_argument(
        "--cyclic_min_dist", type=float, default=0.1,
        help=(
            "Minimum SE(3) distance d(A, B) for B to be considered a cyclic detour.\n"
            "Prevents tiny near-stationary wobbles from being flagged as cyclic outliers.\n"
            "Only keyframes with d(A,B) >= this value are candidates for removal.\n"
            "Default: 0.1 (sits between 25th pct=0.057 and median=0.127 of keyframe\n"
            "distances in 27th_feb_exp3; genuine cyclic case had d(A,B)=0.578)."
        ),
    )
    return ap


def main():
    args = build_arg_parser().parse_args()

    parser = Parser(
        data_dir=args.data_dir,
        factor=args.factor,
        normalize=args.normalize,
        test_every=args.test_every,
    )

    camtoworlds = np.array(parser.camtoworlds, dtype=np.float64)
    image_names = np.array(parser.image_names, dtype=object)

    def _frame_id_tolerant(n: str) -> int:
        import re, os as _os
        stem = _os.path.splitext(_os.path.basename(n))[0]
        m = re.search(r"(\d+)$", stem)
        if m is None:
            raise ValueError(f"No trailing digits in image name: {n}")
        return int(m.group(1))

    # Optional filtering by basename prefix (e.g. 'vid3_')
    if args.name_prefix:
        import os as _os
        keep_mask = np.array([
            _os.path.basename(str(n)).startswith(args.name_prefix)
            for n in image_names
        ])
        n_before = len(image_names)
        image_names = image_names[keep_mask]
        camtoworlds = camtoworlds[keep_mask]
        print(f"[name_prefix] filtered to '{args.name_prefix}*': "
              f"{len(image_names)}/{n_before} images")
        if len(image_names) == 0:
            raise SystemExit("No images match --name_prefix")

    # Use tolerant frame-id extractor so prefixed names like 'vid3_000030.png'
    # work alongside plain '000036.png' / 'frame_0000001632.jpg'.
    try:
        frame_ids = np.array([get_frame_id_from_name(n) for n in image_names], dtype=np.int32)
    except Exception:
        frame_ids = np.array([_frame_id_tolerant(n) for n in image_names], dtype=np.int32)

    # global kNN outlier detection
    outlier_mask, _, thr = detect_pose_outliers(camtoworlds, k=args.k, perc=args.perc)
    outlier_indices = set(int(i) for i in np.where(outlier_mask)[0])
    print(
        f"[outlier detection] {len(outlier_indices)}/{len(camtoworlds)} poses flagged "
        f"(threshold={thr:.4f})"
    )

    # load segment definitions
    if args.single_segment:
        sid_min = int(frame_ids.min())
        sid_max = int(frame_ids.max())
        # Each entry: (man_start, man_end, nav_start, nav_end)
        seg_entries = [(sid_min, sid_max, sid_min, sid_max)]
        print(f"[single_segment] using [{sid_min}..{sid_max}]")
    else:
        if not args.il_start_end_frames_path:
            raise SystemExit("Must provide --il_start_end_frames_path or --single_segment")
        raw = json.load(open(args.il_start_end_frames_path, "r"))
        seg_entries = []
        for key in raw:
            entry = raw[key]
            man_s, man_e = int(entry[0]), int(entry[1])
            nav_s = int(entry[2]) if len(entry) > 2 else man_s
            nav_e = int(entry[3]) if len(entry) > 3 else man_e
            seg_entries.append((man_s, man_e, nav_s, nav_e))

    out_frames, out_Ts, seg_meta = [], [], []
    num_pairs = len(seg_entries)
    use_frame_prefix = "frame" in image_names[0]

    prev_nav_end = None
    for seg_idx in range(num_pairs):
        sid, eid, nav_s, nav_e = seg_entries[seg_idx]
        # Demo window: starts at previous demo's nav_end (chain boundary), or
        # this demo's nav_start for the first demo. Ends at this demo's nav_end.
        demo_min_frame = int(prev_nav_end) if prev_nav_end is not None else int(nav_s)
        demo_max_frame = int(nav_e)
        if args.name_prefix:
            start_name = args.name_prefix + str(sid).zfill(6) + ".png"
            end_name   = args.name_prefix + str(eid).zfill(6) + ".png"
        elif use_frame_prefix:
            start_name = "frame_" + str(sid).zfill(10) + ".jpg"
            end_name   = "frame_" + str(eid).zfill(10) + ".jpg"
        else:
            start_name = str(sid).zfill(6) + ".png"
            end_name   = str(eid).zfill(6) + ".png"

        print(f"\n[seg {seg_idx}] {start_name} -> {end_name}")
        (
            seg_frames, seg_Ts,
            start_i, end_i, last_valid_i, desired_end_frame,
            meta_extra,
        ) = build_dense_segment_smooth(
            image_names=image_names,
            camtoworlds=camtoworlds,
            frame_ids=frame_ids,
            start_name=start_name,
            end_name=end_name,
            outlier_indices=outlier_indices,
            interpolate_to_end=args.interpolate_to_end,
            smooth_trans_thr=args.smooth_trans_thr,
            smooth_rot_thr=args.smooth_rot_thr,
            ease_power=args.ease_power,
            se3_rot_weight=args.se3_rot_weight,
            cyclic_ratio=args.cyclic_ratio,
            cyclic_min_dist=args.cyclic_min_dist,
            find_prev_start=args.find_prev_start,
            demo_min_frame=demo_min_frame,
            demo_max_frame=demo_max_frame,
            interpolate_back=args.interpolate_back,
        )
        prev_nav_end = nav_e

        if not seg_frames:
            print(f"  [INFO] Skipping empty segment.")
            continue

        print(
            f"  dense frames: [{seg_frames[0]} .. {seg_frames[-1]}] "
            f"(count={len(seg_frames)}, "
            f"smooth_dropped={meta_extra.get('n_smoothness_dropped', 0)}, "
            f"cyclic_dropped={meta_extra.get('n_cyclic_dropped', 0)}, "
            f"kf_remaining={meta_extra.get('n_keyframes_after_filtering', '?')})"
        )

        out_frames.extend(seg_frames)
        out_Ts.extend(seg_Ts)
        seg_meta.append(
            dict(
                segment_index=int(seg_idx),
                start_name=str(start_name),
                end_name=str(end_name),
                start_i=None if start_i is None else int(start_i),
                end_i=None if end_i is None else int(end_i),
                last_valid_i=None if last_valid_i is None else int(last_valid_i),
                desired_end_frame=None if desired_end_frame is None else int(desired_end_frame),
                first_frame=int(seg_frames[0]),
                last_frame_inclusive=int(seg_frames[-1]),
                count=int(len(seg_frames)),
                **meta_extra,
            )
        )

    out_frames_arr = np.array(out_frames, dtype=np.int32)
    out_Ts_arr     = np.stack(out_Ts, axis=0)
    out_names      = np.array([f"{args.name_prefix}{int(f):06d}.png" for f in out_frames_arr], dtype=object)

    np.savez(
        args.out_npz,
        camtoworld=out_Ts_arr,
        frame_indices=out_frames_arr,
        image_names=out_names,
        normalize=bool(args.normalize),
        factor=int(args.factor),
        interpolate_to_end=bool(args.interpolate_to_end),
        outlier_indices=np.array(sorted(outlier_indices), dtype=np.int32),
        segment_meta=np.array(seg_meta, dtype=object),
        ease_power=float(args.ease_power),
        smooth_trans_thr=float(args.smooth_trans_thr),
        smooth_rot_thr=float(args.smooth_rot_thr),
        cyclic_ratio=float(args.cyclic_ratio),
        cyclic_min_dist=float(args.cyclic_min_dist),
        se3_rot_weight=float(args.se3_rot_weight),
    )

    print(f"\n[DONE] Saved {out_Ts_arr.shape[0]} camtoworld poses to {args.out_npz}")


if __name__ == "__main__":
    main()
