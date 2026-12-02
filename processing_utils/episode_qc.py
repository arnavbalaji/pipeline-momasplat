"""Post-write validation for a generated episode.

WHY THIS EXISTS (2026-09-11): 33% of generated episodes were unusable and NOTHING detected it.
Three failure shapes, all with a correct row count, a correct joint trajectory and healthy robot
frames on disk:
    BLACK        the writer was interrupted; tiago_head_image is allocated ZERO-FILLED, so a
                 partially written episode is literally black.
    ARM_MISSING  the scene and object composited but the robot layer never made it in -- the
                 bottle appears to move by itself.
    ARM_FROZEN   the arm is drawn but never moves while the object does.
A policy trained on these learns that the object moves on its own and that arm appearance is
unrelated to arm motion.

The root trigger is intermittent (the same demo+pose alternates OK / BLACK / ARM_MISSING across
passes), so the durable fix is not to chase the trigger but to CHECK THE OUTPUT and let a failed
episode be regenerated instead of silently kept.

★ The arm test is calibrated against the RECORDED demos: all 90, across all three viewpoints,
score arm-absent 0.0% and motion range 0.14-0.45. Thresholds here sit well outside that.
"""
import os
import re

import numpy as np


def _arm_stats(img):
    """(fraction, centroid) of the lower-left region that looks like the white Tiago arm shell.

    centroid is in FULL-FRAME pixels, or None when too little arm is visible to locate.
    """
    h, w = img.shape[:2]
    y0, x1 = int(h * 0.45), int(w * 0.55)
    roi = img[y0:, :x1]
    r = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    b = roi[:, :, 2].astype(np.int16)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    m = (mn > 150) & ((mx - mn) < 38)
    frac = float(m.mean())
    if m.sum() < 50:
        return frac, None
    ys, xs = np.nonzero(m)
    return frac, (float(xs.mean()), float(ys.mean()) + y0)


def _arm_fraction(img):
    """Back-compat wrapper: the fraction alone."""
    return _arm_stats(img)[0]


def _max_centroid_travel(cents):
    """Largest distance between any two located arm centroids, in pixels."""
    pts = [c for c in cents if c is not None]
    if len(pts) < 2:
        return None
    P = np.array(pts)
    d = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
    return float(d.max())


# ★ DERIVE THE EXPECTED ROW COUNT OURSELVES (added 2026-09-12).
# The caller passed len(all_common_frames), which spans the WHOLE demo including the
# ~170-frame approach prefix, while the h5 is deliberately trimmed to the manipulation
# segment. A correct episode therefore scored ~60-73% and min_frac=0.80 DELETED it:
# 161 rejects against 31 passes overnight, eight hours of 12 lanes producing nothing.
# A check that destroys good output is worse than no check, so this no longer trusts
# what it is handed -- it reads the same json that drives the trim.
# ★★★ NO DEFAULT PATH HERE, AND THE REASON IS THAT THE OLD ONE DESTROYED A CORRECT RUN.
#     It used to default to /data-local/arnavb21/v20_processed/start_end_frames_maniponly.json
#     -- a SIM path -- and SIM AND REAL SHARE DEMO NAMES. real demo_59 is 157 rows and sim
#     demo_59 is 299, so every correct real episode scored 53% and was DELETED after the IK
#     and compositing had already run. Unset now means "I cannot derive it", so the caller's
#     own expect_rows is used, which `render_cam_delta_nvs.py` takes from the config's
#     `ik_start_end_json` and has done correctly since September. momasplat/cli.py exports
#     MOMASPLAT_TRIM_JSON from that same key, so the derivation still happens through the CLI.
_TRIM_JSON = os.environ.get("MOMASPLAT_TRIM_JSON") or None
_TRIM_CACHE = {}

# Minimum arm-centroid travel, in pixels, for an episode to count as moving. See the calibration
# table at the frozen test below. Override with MOMASPLAT_ARM_TRAVEL_MIN_PX.
_ARM_TRAVEL_MIN_PX = float(os.environ.get("MOMASPLAT_ARM_TRAVEL_MIN_PX", "60"))

def _expected_rows_from_trim(h5_path):
    """Manipulation length for the demo this h5 belongs to, or None."""
    if not _TRIM_JSON:
        return None                 # trust the caller; see the note above _TRIM_JSON
    try:
        if not _TRIM_CACHE:
            import json as _json
            with open(_TRIM_JSON) as f:
                _TRIM_CACHE.update(_json.load(f))
        m = re.search(r"(demo_\d+)", os.path.basename(h5_path))
        if not m:
            return None
        se = _TRIM_CACHE.get(m.group(1))
        if not se:
            return None
        return int(se[1]) - int(se[0])          # [1] is EXCLUSIVE; matches every measured episode
    except Exception:
        return None

def validate_episode(h5_path, n_probe=10, expect_rows=None, min_frac=None):
    """Return (ok, reason). Opens the file read-only and samples n_probe frames.

    expect_rows + min_frac: reject an episode shorter than min_frac of the expected length.
    ★ THIS IS NOT REDUNDANT WITH THE PIPELINE'S OWN GAP GUARD. That guard computes
          full_len = sorted_frames[-1] - sorted_frames[0] + 1
      i.e. the span of the frames THAT EXIST -- so when IK produces only 67 frames of an expected
      296, full_len is 67, the longest run is 67, the ratio is 1.0, and the episode is accepted.
      The guard is structurally blind to "far too few frames"; only an EXPECTED length catches it.
      Measured 2026-09-11: episodes written at 67/296 and 51/299 rows, all passing that guard.

    With expect_rows and no min_frac the check is exact (+/-2), which is what the offline scan wants.
    Disable everything with MOMASPLAT_SKIP_EPISODE_QC=1.
    """
    if os.environ.get("MOMASPLAT_SKIP_EPISODE_QC", "0") in ("1", "true", "True"):
        return True, "qc disabled"
    import h5py
    try:
        with h5py.File(h5_path, "r") as f:
            if "obs" not in f or "tiago_head_image" not in f["obs"]:
                return False, "no image dataset"
            ds = f["obs"]["tiago_head_image"]
            n = int(ds.shape[0])
            if n <= 0:
                return False, "zero rows"
            # ★ ONLY FALL BACK TO _TRIM_JSON WHEN THE CALLER GAVE US NOTHING (fixed 2026-10-19).
            #   This used to override the caller unconditionally, and _TRIM_JSON defaults to a
            #   hardcoded SIM path (v20_processed/start_end_frames_maniponly.json). On the REAL
            #   capture that looks up a demo of the SAME NAME in a DIFFERENT DATASET: real
            #   demo_59 is [386,543] = 157 rows, sim demo_59 is [170,469] = 299. Every correct
            #   real episode was therefore scored 157/299 = 53% and DELETED -- the whole run's
            #   output, five poses, silently destroyed after the IK and compositing had run.
            #   The override was added because the CALL SITE used to pass the untrimmed length;
            #   render_cam_delta_nvs.py now reads ik_start_end_json itself, so trusting the
            #   caller is correct and this guard had outlived its reason.
            if expect_rows is None:
                _trim_exp = _expected_rows_from_trim(h5_path)
                if _trim_exp:
                    expect_rows = _trim_exp
            if expect_rows:
                exp = int(expect_rows)
                if min_frac is not None:
                    if n < min_frac * exp:
                        return False, f"only {n} of ~{exp} rows ({n/exp:.0%})"
                elif abs(n - exp) > 2:
                    return False, f"row count {n} != expected {exp}"
            idx = sorted(set(np.linspace(0, n - 1, n_probe).round().astype(int).tolist()))
            black, arm, cents = [], [], []
            for i in idx:
                img = np.asarray(ds[i])
                black.append(float((img.max(axis=2) < 8).mean()))
                fr, c = _arm_stats(img)
                arm.append(fr)
                cents.append(c)
    except Exception as exc:
        return False, f"unreadable: {exc}"
    black = np.array(black)
    arm = np.array(arm)
    if black.mean() > 0.5:
        return False, f"black frames (mean blank {black.mean():.0%})"
    if black.max() > 0.9:
        return False, f"some frames fully blank (max {black.max():.0%})"
    if float((arm < 0.010).mean()) >= 0.5:
        return False, f"robot absent in {(arm < 0.010).mean():.0%} of probed frames"
    # ★ THE FROZEN TEST IS NO LONGER AREA-ONLY (fixed 2026-11-09). Arm-pixel AREA IS
    #   INVARIANT TO TRANSLATION: an arm that sweeps across the frame at a constant apparent
    #   size reads as frozen. Measured 2026-11-02, a correct pose scored an area range of
    #   0.047 -- below the 0.05 cut -- while its arm centroid travelled y 116 -> 458 px, and
    #   its h5 was DELETED. A check that destroys good output is worse than no check.
    #   So area is now only half the test; the episode must ALSO fail to move.
    #   CALIBRATED 2026-11-09 on this box, 10 probe frames per episode
    #   (scratchpad/calib_armmotion.py):
    #       4 RECORDED demos (p1/p2/p3)   area 0.188-0.507   centroid travel 357-685 px
    #       3 GENERATED episodes          area 0.287-0.298   centroid travel 357-553 px
    #       FROZEN control, one frame
    #         repeated (frozen by
    #         construction)               area 0.000        centroid travel   0.0 px
    #   The cut sits ~6x below the lowest healthy travel and far above the control.
    _travel = _max_centroid_travel(cents)
    if float(arm.max() - arm.min()) < 0.05:
        if _travel is None:
            return False, (f"robot frozen (arm-pixel range {arm.max() - arm.min():.3f}; "
                           f"arm never located, so motion could not be checked)")
        if _travel < _ARM_TRAVEL_MIN_PX:
            return False, (f"robot frozen (arm-pixel range {arm.max() - arm.min():.3f}, "
                           f"centroid travel {_travel:.0f} px)")
    return True, "ok"
