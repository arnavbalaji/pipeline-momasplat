#!/usr/bin/env python3
"""
Estimate Sim(3) using the simplified, robust approach:
1. Estimate scale (s_init) using the median distance ratio of Camera Poses.
2. Estimate Sim(3) (R_init, t_init) using closed-form Umeyama on the scaled Camera Poses.
3. Refine all 7 DoF (s, R, t) using Non-Linear Optimization (Huber) on the Camera Poses.
"""

import argparse
import json
import os
import subprocess
import sys

import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation as R_scipy
from scipy.optimize import least_squares
from typing import List, Tuple

try:
    import wandb
    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False


def _maybe_init_wandb(logger):
    """Resume the parent run when run_object_gsplat propagated WANDB_RUN_ID."""
    if not _WANDB_AVAILABLE or not os.environ.get("WANDB_RUN_ID"):
        return None
    if wandb.run is not None:
        return wandb.run
    try:
        return wandb.init(
            project=os.environ.get("WANDB_PROJECT", "3dmoma_pipeline"),
            id=os.environ["WANDB_RUN_ID"],
            resume="allow",
        )
    except Exception as e:
        logger.warning(f"wandb.init failed ({e}); continuing without wandb.")
        return None


def _log_to_wandb(logger, payload):
    if _WANDB_AVAILABLE and wandb.run is not None:
        try:
            wandb.log(payload)
        except Exception as e:
            logger.warning(f"wandb.log failed ({e}); continuing.")

# --- Robust Parameters ---
MIN_SAMPLES = 4
HUBER_THRESHOLD = 1.0
SCALE_BOUNDS = [1e-5, 1e5] 


import logging

def setup_logger(output_dir):
    log_file = os.path.join(output_dir, "pipeline.log")
    
    # Create logger
    logger = logging.getLogger("PipelineLogger")
    logger.setLevel(logging.INFO)

    # Formatter: [Timestamp] [Level] Message
    formatter = logging.Formatter('[%(asctime)s] [%(levelname)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S')

    # File Handler (Saves to disk)
    fh = logging.FileHandler(log_file)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    # Stream Handler (Prints to terminal)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    return logger


# ----------------- Argument Parsing ----------------- #

def parse_args():
    parser = argparse.ArgumentParser(
        description="Estimate robust Sim(3) using Pose-Only initialization and Huber refinement."
    )
    parser.add_argument("--model_scene", type=str, required=True, help="Path to scene COLMAP sparse model.")
    parser.add_argument("--model_object", type=str, required=True, help="Path to object-only COLMAP sparse model.")
    parser.add_argument("--out_dir", type=str, required=True, help="Directory to save all outputs.")
    parser.add_argument("--start_end_frame_json", type=str, required=True, help="Path to global start/end frame JSON.")
    parser.add_argument("--nav_demo", type=str, nargs="+", required=True, help="Navigation demo name(s) for filtering frames. If multiple, the one with the most common frames is used.")
    parser.add_argument("--use_all_frames", action='store_true', help="If set, use all common frames without filtering.")
    parser.add_argument("--filter_pose_outliers", action='store_true',
                        help="After the initial Sim(3) fit, drop pose pairs whose camera-center "
                             "residual exceeds a z-score threshold and re-fit on the inliers.")
    parser.add_argument("--pose_outlier_zscore", type=float, default=2.0,
                        help="Z-score threshold for pose outlier rejection (default: 2.0).")
    parser.add_argument("--pose_outlier_min_inliers", type=int, default=10,
                        help="Minimum inlier count required for the second-pass refit (default: 10). "
                             "If filtering would drop below this, the original fit is kept.")
    parser.add_argument("--filter_opposite_side", action='store_true',
                        help="Before Sim3 fit, drop common-frame cameras that sit on the opposite "
                             "half-sphere from the bulk (= opposite side of the object). Useful when "
                             "the object's VGGT reconstruction registered cameras around the back "
                             "that drag the alignment.")
    parser.add_argument("--opposite_side_angle_deg", type=float, default=90.0,
                        help="Angle threshold (deg) from the median camera direction. Cameras whose "
                             "direction-from-centroid makes a larger angle than this are dropped. "
                             "Default 90 = drop the strictly-opposite hemisphere; 60 for tighter cone.")
    parser.add_argument("--opposite_side_min_inliers", type=int, default=4,
                        help="Skip the filter (keep all) if it would drop below MIN_SAMPLES (4).")
    parser.add_argument("--exclude_frames", nargs="*", default=[],
                        help="Explicit frame filenames to drop from sim3 (e.g. '001131.png 001133.png'). "
                             "Applied BEFORE the initial fit, so the result is fitted only on the surviving poses.")
    parser.add_argument("--ransac", action='store_true',
                        help="Use RANSAC (with scale prior) for the initial Sim(3) estimate instead of "
                             "the global Umeyama closed-form. Helps when subsets of nav cams produce "
                             "different scale modes (e.g. apex-cluster degeneracy).")
    parser.add_argument("--ransac_scale_min", type=float, default=0.5)
    parser.add_argument("--ransac_scale_max", type=float, default=30.0)
    parser.add_argument("--ransac_res_thresh", type=float, default=0.20,
                        help="Per-cam residual threshold for RANSAC inlier counting (meters; default 0.20).")
    parser.add_argument("--ransac_trials", type=int, default=8000)
    parser.add_argument("--ransac_subset_size", type=int, default=5)
    return parser.parse_args()

def write_aligned_colmap_model(args, sim3_path: str, logger):
    out_model_dir = os.path.join(args.out_dir, "colmap_object_aligned_sim3_pose_only")
    os.makedirs(out_model_dir, exist_ok=True)

    # Parse sim3 compact: scale qw qx qy qz tx ty tz
    with open(sim3_path) as f:
        vals = list(map(float, f.read().split()))
    s, qw, qx, qy, qz, tx, ty, tz = vals
    R_world = R_scipy.from_quat([qx, qy, qz, qw]).as_matrix()
    t_world = np.array([tx, ty, tz])

    recon = pycolmap.Reconstruction(args.model_object)
    new_recon = pycolmap.Reconstruction()
    for cam_id, cam in recon.cameras.items():
        new_recon.add_camera(cam)
    for img_id, img in recon.images.items():
        # Camera center in world: C = -R_cam^T @ t_cam
        R_cam = img.cam_from_world.rotation.matrix()
        t_cam = img.cam_from_world.translation
        C = -R_cam.T @ t_cam
        # Apply sim3: C_new = s * R_world @ C + t_world
        C_new = s * R_world @ C + t_world
        # New rotation: R_new = R_cam @ R_world^T
        R_new = R_cam @ R_world.T
        t_new = -R_new @ C_new
        cam_from_world = pycolmap.Rigid3d(
            pycolmap.Rotation3d(R_new), t_new
        )
        new_img = pycolmap.Image(
            name=img.name,
            cam_from_world=cam_from_world,
            camera_id=img.camera_id,
            id=img_id,
        )
        new_img.registered = True
        new_recon.add_image(new_img)
    for pt_id, pt in recon.points3D.items():
        xyz_new = s * R_world @ pt.xyz + t_world
        new_recon.add_point3D(xyz_new, pycolmap.Track(), pt.color)

    new_recon.write(out_model_dir)
    logger.info(f"Aligned COLMAP model written to: {out_model_dir}")

# ----------------------------------------------------
# -------- Sim(3) & Pose Estimation Helpers ----------
# ----------------------------------------------------



def save_sim3_compact(s: float, R_mat: np.ndarray, t: np.ndarray, out_path: str):
    """
    Save Sim(3) in COLMAP's compact format:
        scale qw qx qy qz tx ty tz

    where the quaternion (qw, qx, qy, qz) encodes R_mat and the transform is
    object_world -> scene_world.
    """
    rot = R_scipy.from_matrix(R_mat)
    # SciPy returns quaternion as [x, y, z, w]
    qx, qy, qz, qw = rot.as_quat()

    with open(out_path, "w") as f:
        f.write(
            f"{s:.9g} {qw:.9g} {qx:.9g} {qy:.9g} {qz:.9g} "
            f"{t[0]:.9g} {t[1]:.9g} {t[2]:.9g}\n"
        )

def get_camera_poses(recon: pycolmap.Reconstruction, image_names: list):
    """
    Extracts camera positions (projection centers) and rotation matrices (R_cw)
    for the specified images.
    """
    name_map = {img.name: img for img in recon.images.values()}
    
    positions = []
    rotations = []
    valid_names = []
    if not image_names:
        image_names = list(name_map.keys())
    
    for name in image_names:

        if name not in name_map:
            continue
        img = name_map[name]
        positions.append(img.projection_center())
        rotations.append(img.cam_from_world.rotation.matrix())
        valid_names.append(name)
        
    return np.array(positions), np.array(rotations), valid_names

def estimate_sim3_closed_form(src_pts: np.ndarray, tgt_pts: np.ndarray):
    """
    Estimates Sim(3) parameters (s, R, t) using Umeyama's method (closed form).
    This can solve for R and t when inputs are already scaled (s ~ 1).
    """
    if len(src_pts) < 3:
        return 1.0, np.eye(3), np.zeros(3) 

    mu_src = np.mean(src_pts, axis=0)
    mu_tgt = np.mean(tgt_pts, axis=0)
    src_c = src_pts - mu_src
    tgt_c = tgt_pts - mu_tgt

    var_src = np.sum(src_c**2) / len(src_pts)
    
    H = src_c.T @ tgt_c / len(src_pts)
    U, D, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[2, :] *= -1
        R = Vt.T @ U.T

    s = np.trace(np.diag(D) @ R.T) / var_src
    t = mu_tgt - s * R @ mu_src
    
    return s, R, t

def collect_point_correspondences_via_2d(
    recon_obj: pycolmap.Reconstruction,
    recon_scene: pycolmap.Reconstruction,
    image_names: list,
    pixel_tol: float = 1.0,
):
    """
    Collect 3D–3D correspondences by matching 2D keypoints (pixel coords)
    across reconstructions.
    """

    name_to_scene_id = {img.name: img_id for img_id, img in recon_scene.images.items()}
    correspondences = []

    for img_id_obj, img_obj in recon_obj.images.items():
        if img_obj.name not in image_names:
            continue
        if img_obj.name not in name_to_scene_id:
            continue

        img_scene = recon_scene.images[name_to_scene_id[img_obj.name]]

        # --- build list of triangulated 2D points in scene ---
        scene_xy = []
        scene_p3d_ids = []
        for p2d in img_scene.points2D:
            if p2d.has_point3D():
                scene_xy.append(p2d.xy)
                scene_p3d_ids.append(p2d.point3D_id)

        if not scene_xy:
            continue

        scene_xy = np.asarray(scene_xy)

        # --- iterate object 2D points (KDTree nearest-neighbour: exact, fast for large scenes) ---
        from scipy.spatial import cKDTree as _cKDTree
        obj_xy = []
        obj_p3d_ids = []
        for p2d_obj in img_obj.points2D:
            if p2d_obj.has_point3D():
                obj_xy.append(p2d_obj.xy)
                obj_p3d_ids.append(p2d_obj.point3D_id)
        if not obj_xy:
            continue
        _tree = _cKDTree(scene_xy)
        _d, _j = _tree.query(np.asarray(obj_xy), distance_upper_bound=pixel_tol)
        for _k in range(len(obj_p3d_ids)):
            if _d[_k] <= pixel_tol and _j[_k] < len(scene_p3d_ids):
                X_obj = recon_obj.points3D[obj_p3d_ids[_k]].xyz
                X_scene = recon_scene.points3D[scene_p3d_ids[_j[_k]]].xyz
                correspondences.append((X_obj, X_scene))

    if not correspondences:
        return np.zeros((0, 3)), np.zeros((0, 3))

    X_obj_pts = np.stack([c[0] for c in correspondences])
    X_scene_pts = np.stack([c[1] for c in correspondences])

    return X_obj_pts, X_scene_pts


# ----------------------------------------------------
# -------- TRF Optimization (Refinement on Poses) ------
# ----------------------------------------------------

def sim3_loss(params: np.ndarray, pos_obj: np.ndarray, rot_obj: np.ndarray, 
              pos_scene: np.ndarray, rot_scene: np.ndarray, rotation_weight: float):
    """Residual function for Non-Linear Least Squares (Sim(3))."""
    r_vec = params[:3]
    t = params[3:6]
    s = params[6]

    if s <= 0:
        s = 1e-6 
        
    R_sim3 = R_scipy.from_rotvec(r_vec).as_matrix()

    # 1. Position Residuals
    pos_est = s * (pos_obj @ R_sim3.T) + t 
    res_pos = (pos_est - pos_scene).ravel()

    # 2. Orientation Residuals
    rot_obj_wc = np.transpose(rot_obj, (0, 2, 1))   
    rot_scene_wc = np.transpose(rot_scene, (0, 2, 1))
    rot_est_wc = R_sim3 @ rot_obj_wc 
    R_diff = rot_scene_wc @ np.transpose(rot_est_wc, (0, 2, 1))
   
    rot_errors = R_scipy.from_matrix(R_diff).as_rotvec() 
    res_rot = rot_errors.ravel() * rotation_weight

    return np.concatenate([res_pos, res_rot])

def refine_sim3_scipy(pos_obj, rot_obj, pos_scene, rot_scene, s_init, R_init, t_init, logger):
    """
    Perform Robust Non-Linear Least Squares Optimization (Huber Loss, TRF method)
    on camera poses.
    """

    # Weighting: Rotation error is scaled by the typical scene size
    avg_radius = np.mean(np.linalg.norm(pos_scene - np.mean(pos_scene, axis=0), axis=1))
    rot_weight = avg_radius * 1.5

    logger.info(f"Refining Sim(3): Huber threshold={HUBER_THRESHOLD:.2f}")

    r_vec_init = R_scipy.from_matrix(R_init).as_rotvec()
    x0 = np.hstack([r_vec_init, t_init, s_init])

    # Bounds for scale (s)
    bounds = (
        [-np.inf, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf, SCALE_BOUNDS[0]], 
        [np.inf, np.inf, np.inf, np.inf, np.inf, np.inf, SCALE_BOUNDS[1]]        
    )

    res = least_squares(
        sim3_loss, 
        x0, 
        args=(pos_obj, rot_obj, pos_scene, rot_scene, rot_weight),
        method='trf',          
        loss='huber',          
        f_scale=HUBER_THRESHOLD, 
        bounds=bounds,
        verbose=0,
        ftol=1e-5,
        xtol=1e-5
    )

    r_vec_opt = res.x[:3]
    t_opt = res.x[3:6]
    s_opt = res.x[6]
    R_opt = R_scipy.from_rotvec(r_vec_opt).as_matrix()

    return s_opt, R_opt, t_opt


# ----------------------------------------------------
# -------- Save & Residual Helper Functions ------
# ----------------------------------------------------

def compute_point_residuals(
    X_obj_pts: np.ndarray, X_scene_pts: np.ndarray,
    s: float, 
    R: np.ndarray, 
    t: np.ndarray
) -> np.ndarray:
    """Computes the residual between corresponding 3D points after Sim(3)."""
    
    if X_obj_pts.size == 0:
        return np.array([])
    X_obj_transformed = s * (X_obj_pts @ R.T) + t
    residuals = np.linalg.norm(X_obj_transformed - X_scene_pts, axis=1)

    return residuals

def save_camera_centers_npz(
    centers: np.ndarray,
    rots_cw: np.ndarray,
    out_path: str,
    names: list,
    residuals: np.ndarray,
):
    """
    Serialize transformed cameras into an NPZ archive in a format compatible
    with the visualizer's load_extra_cameras:

        centers: (N, 3)
        rots_cw: (N, 3, 3)   # world -> camera
        names:   (N,)
        residuals: (N,)
    """
    if not out_path.lower().endswith(".npz"):
        out_path = f"{out_path}.npz"

    names_array = np.array(names, dtype=np.str_)

    np.savez(
        out_path,
        centers=centers.astype(np.float32),
        rots_cw=rots_cw.astype(np.float32),
        names=names_array,
        residuals=residuals.astype(np.float32),
    )
# ----------------------------------------------------
# 🚀 Main Logic 🚀
# ----------------------------------------------------

def find_common_frames_in_nav_intervals(common_frames: List[str], nav_interals: List[Tuple[int, int]]) -> List[str]:
    filtered_frames = []
    for frame in common_frames:
        frame_idx = int(frame.split(".")[0])
        for start, end in nav_interals:
            if start <= frame_idx <= end:
                filtered_frames.append(frame)
                break
    return filtered_frames

def select_best_nav_demo(nav_demos, all_common, start_end_frames, use_all_frames, logger):
    """For each nav demo, compute its interval and count common frames. Returns the interval of the best demo."""
    # Build nav ranges: nav for demo_i spans [prev_demo[-1], current_demo[-1]]
    demo_keys = sorted(start_end_frames.keys(), key=lambda k: int(k.split("_")[1]))
    prev_end = 0
    nav_ranges = {}
    for k in demo_keys:
        end = int(start_end_frames[k][-1])
        nav_ranges[k] = (prev_end, end)
        prev_end = end

    best_demo, best_count, best_interval = None, -1, None
    for demo in nav_demos:
        if demo not in start_end_frames:
            logger.warning(f"Demo {demo} not found in start_end_frames JSON, skipping.")
            continue
        interval = nav_ranges[demo]
        count = len(find_common_frames_in_nav_intervals(all_common, [interval]))
        logger.info(f"Demo {demo}: interval {interval}, common frames = {count}")
        if count > best_count:
            best_demo, best_count, best_interval = demo, count, interval
    logger.info(f"Selected demo: {best_demo} with {best_count} common frames (interval: {best_interval})")
    return best_interval


def estimate_sim3_ransac(src_pts, tgt_pts, scale_min=0.5, scale_max=30.0,
                          res_thresh=0.20, n_trials=8000, subset_size=5,
                          seed=42, logger=None):
    """RANSAC over Sim(3) hypotheses with scale prior. Returns (s, R, t, inlier_mask)."""
    import random as _random
    # ★ MISMATCHED INPUTS CRASHED DEEP IN THE LOOP INSTEAD OF REPORTING THEMSELVES.
    #   With len(src) != len(tgt) the pairwise step raised
    #   "IndexError: index 19 is out of bounds for axis 0 with size 19" from inside the RANSAC,
    #   which names neither array nor the stage that built them. Say it plainly instead.
    src_pts = np.asarray(src_pts); tgt_pts = np.asarray(tgt_pts)
    if len(src_pts) != len(tgt_pts):
        raise ValueError(
            f"Sim(3) inputs are not paired: {len(src_pts)} object points vs "
            f"{len(tgt_pts)} scene points. They must correspond one-to-one. This usually means "
            f"the scene model and the object model share cameras but no 3D point pairs -- check "
            f"which scene model was passed (--model_scene); a tiny COLMAP fragment produces "
            f"exactly this.")
    n = len(src_pts)
    if n < subset_size:
        if logger: logger.warning(f"RANSAC: only {n} pts < subset_size {subset_size}, falling back to Umeyama")
        s, R, t = estimate_sim3_closed_form(src_pts, tgt_pts)
        return s, R, t, np.ones(n, dtype=bool)
    # ★ WIDEN THE SCALE WINDOW TO BRACKET WHAT THE DATA IMPLIES, and print the implied value.
    #   The bounds were a hardcoded [0.5, 30.0]; the real capture fitted at 21.18, which only
    #   just cleared that ceiling, so the constant was one capture away from silently truncating
    #   the search. The ratio of pairwise camera distances is a direct, assumption-free estimate
    #   of the scale, so bracket a decade either side of it. This only ever WIDENS the window --
    #   never narrows what the caller asked for -- so a fit that already had full consensus
    #   keeps it.
    #   ★★ IT IS A SAFETY NET, NOT A FIX, AND I FIRST CLAIMED OTHERWISE. On the from-scratch sim
    #     run the fit returns s=0.6069 with 1 of 7 inliers and the aligned object cloud comes out
    #     ~100x too small; I assumed the true scale lay outside [0.5, 30] and that widening would
    #     recover it. MEASURED: with the window widened to [0.5, 133.7] the answer is UNCHANGED.
    #     The limit is the data -- 7 shared cameras on a 56-frame arc, whose own pairwise
    #     distance ratios spread 4.25 to 98.31, i.e. they disagree about scale by 20x among
    #     themselves. There is no scale for which more than one of them agrees at a 0.2-unit
    #     threshold, so the reported scale is whichever 1-inlier hypothesis was drawn first:
    #     ARBITRARY. That is what the warning below exists to say.
    _i, _j = np.triu_indices(n, 1)
    _ds = np.linalg.norm(src_pts[_i] - src_pts[_j], axis=1)
    _dt = np.linalg.norm(tgt_pts[_i] - tgt_pts[_j], axis=1)
    _ok = _ds > 1e-9
    if _ok.any():
        _r = float(np.median(_dt[_ok] / _ds[_ok]))
        if _r > 0:
            _lo, _hi = min(scale_min, _r / 10.0), max(scale_max, _r * 10.0)
            if logger and (_lo < scale_min or _hi > scale_max):
                logger.info(f"[RANSAC] pairwise distances imply scale ~{_r:.3f}; widening the "
                            f"search from [{scale_min},{scale_max}] to [{_lo:.3f},{_hi:.1f}]")
            scale_min, scale_max = _lo, _hi
    rng = _random.Random(seed)
    best = (-1, None, None, None)
    for _ in range(n_trials):
        idx = rng.sample(range(n), subset_size)
        try:
            s, R, t = estimate_sim3_closed_form(src_pts[idx], tgt_pts[idx])
        except Exception:
            continue
        if s <= 0 or s < scale_min or s > scale_max:
            continue
        pred = (s * src_pts) @ R.T + t
        res = np.linalg.norm(pred - tgt_pts, axis=1)
        n_in = int((res < res_thresh).sum())
        if n_in > best[0]:
            best = (n_in, s, R, t)
    if best[0] < 0:
        if logger: logger.warning(f"RANSAC: no consensus in scale [{scale_min}, {scale_max}]; falling back to Umeyama")
        s, R, t = estimate_sim3_closed_form(src_pts, tgt_pts)
        return s, R, t, np.ones(n, dtype=bool)
    n_in, s, R, t = best
    pred = (s * src_pts) @ R.T + t
    res = np.linalg.norm(pred - tgt_pts, axis=1)
    mask = res < res_thresh
    if logger:
        logger.info(f"[RANSAC] subsets={n_trials} scale_range=[{scale_min},{scale_max}] "
                    f"res_thresh={res_thresh}m -> best scale={s:.4f} inliers={n_in}/{n}")
        # ★ A LOW INLIER COUNT IS NOT A DETAIL. The stage goes on to train a splat on this
        #   alignment for ~40 minutes, and the only earlier symptom of a bad fit was a
        #   collapsed object cloud that nothing inspected.
        if n_in < max(4, int(0.5 * n)):
            logger.warning(f"[RANSAC] ONLY {n_in} OF {n} CAMERAS AGREE WITH THIS Sim(3). "
                           "Treat it as unfitted: too few shared cameras, or they lie on too "
                           "short an arc to determine the transform. Judge the result by OBJECT "
                           "PLACEMENT against the recorded mask, never by this residual.")
    return s, R, t, mask


def run_sim3_estimation(pts_obj, rot_obj, pts_scene, rot_scene, logger,
                         use_ransac=False, ransac_kwargs=None):
    """Closed-form Umeyama (or RANSAC) init followed by Huber-robust non-linear refinement. Returns (s, R, t)."""
    if use_ransac:
        kw = ransac_kwargs or {}
        s_init, R_init, t_init, mask = estimate_sim3_ransac(pts_obj, pts_scene, logger=logger, **kw)
        # Refit on RANSAC inliers for a tighter starting estimate
        if int(mask.sum()) >= 4 and int(mask.sum()) < len(mask):
            s_refit, R_refit, t_refit = estimate_sim3_closed_form(pts_obj[mask], pts_scene[mask])
            if s_refit > 0:
                s_init, R_init, t_init = s_refit, R_refit, t_refit
                logger.info(f"[RANSAC refit] scale={s_init:.6f} inliers used={int(mask.sum())}")
    else:
        s_init, R_init, t_init = estimate_sim3_closed_form(pts_obj, pts_scene)
    logger.info(f"[Step 1] Closed-form sim3: s={s_init:.6f}, R[0]={R_init[0,:3]}")
    if s_init <= 0:
        logger.warning(f"Closed-form returned non-positive scale ({s_init:.6f}); using median-distance ratio fallback.")
        dists_obj = np.linalg.norm(pts_obj - np.mean(pts_obj, axis=0), axis=1)
        dists_scene = np.linalg.norm(pts_scene - np.mean(pts_scene, axis=0), axis=1)
        s_init = float(np.median(dists_scene) / (np.median(dists_obj) + 1e-12))
        s_init = np.clip(s_init, SCALE_BOUNDS[0], SCALE_BOUNDS[1])
        _, R_init, t_init = estimate_sim3_closed_form(pts_obj / s_init, pts_scene)
        t_init = np.mean(pts_scene, axis=0) - s_init * R_init @ np.mean(pts_obj, axis=0)
        logger.info(f"[Step 1 fallback] scale={s_init:.6f}")
    # If RANSAC inlier mask available, restrict refinement to inliers only —
    # the outlier frames (which RANSAC rejected) shouldn't influence the Huber
    # loss anymore. This prevents the apex-cluster minimum from re-pulling scale.
    if use_ransac and 'mask' in dir() and int(mask.sum()) >= 4 and int(mask.sum()) < len(mask):
        _po, _ro, _ps, _rs = pts_obj[mask], rot_obj[mask], pts_scene[mask], rot_scene[mask]
        logger.info(f"[RANSAC refinement] restricting Huber refinement to {int(mask.sum())} inliers")
    else:
        _po, _ro, _ps, _rs = pts_obj, rot_obj, pts_scene, rot_scene
    try:
        s, R, t = refine_sim3_scipy(_po, _ro, _ps, _rs, s_init, R_init, t_init, logger)
        if not (0.2 * s_init <= s <= 5.0 * s_init):
            logger.warning(f"Refined scale {s:.6g} collapsed vs init {s_init:.6g}; keeping init estimate")
            s, R, t = s_init, R_init, t_init
    except ValueError as e:
        if "`x0` is infeasible" in str(e):
            logger.error(f"Optimizer rejected initial guess (s={s_init:.2e}). Check initial data quality.")
            sys.exit(1)
        raise
    return s, R, t


def log_alignment_metrics(s, R, t, pts_obj, pts_scene, X_obj_pts, X_scene_pts, logger):
    """Compute and log camera + 3D point residuals. Returns (pts_transformed, pos_err)."""
    pts_transformed = s * (pts_obj @ R.T) + t
    pos_err = np.linalg.norm(pts_transformed - pts_scene, axis=1)
    logger.info("\n=== Final Sim(3) Alignment ===")
    logger.info(f"Scale: {s:.6f}  |  Translation: {t}")
    logger.info(f"Mean Camera Center Error: {pos_err.mean():.4f}")
    logger.info(f"Median Camera Center Error: {np.median(pos_err):.4f}")

    metrics = {
        "sim3/scale": float(s),
        "sim3/translation_norm": float(np.linalg.norm(t)),
        "sim3/n_camera_pairs": int(len(pos_err)),
        "sim3/camera_center_err_mean": float(pos_err.mean()),
        "sim3/camera_center_err_median": float(np.median(pos_err)),
        "sim3/camera_center_err_max": float(pos_err.max()),
        "sim3/camera_center_err_rms": float(np.sqrt(np.mean(pos_err ** 2))),
    }

    if X_obj_pts.size > 0:
        point_residuals = compute_point_residuals(X_obj_pts, X_scene_pts, s, R, t)
        logger.info(f"\n--- Model Fidelity ({len(point_residuals)} 3D point pairs) ---")
        logger.info(f"RMS: {np.sqrt(np.mean(point_residuals**2)):.6f}  Mean: {point_residuals.mean():.6f}  Median: {np.median(point_residuals):.6f}")
        metrics.update({
            "sim3/n_point_pairs": int(len(point_residuals)),
            "sim3/point_err_mean": float(point_residuals.mean()),
            "sim3/point_err_median": float(np.median(point_residuals)),
            "sim3/point_err_max": float(point_residuals.max()),
            "sim3/point_err_rms": float(np.sqrt(np.mean(point_residuals ** 2))),
        })

    _log_to_wandb(logger, metrics)
    return pts_transformed, pos_err


def save_outputs(out_dir, s, R, t, recon_obj, pts_obj, rot_obj, pts_transformed, rot_obj_scene_cw, common, pos_err, args, logger):
    """Save all outputs: cameras NPZ, point clouds PLY, sim3 matrix, compact sim3, aligned COLMAP model."""
    # Cameras
    save_camera_centers_npz(pts_transformed, rot_obj_scene_cw, os.path.join(out_dir, "object_cameras_transformed_sim3_pose_only.npz"), common, pos_err)
    save_camera_centers_npz(pts_obj, rot_obj, os.path.join(out_dir, "object_cameras_original.npz"), common, np.zeros(len(pts_obj)))
    logger.info(f"Saved {len(pts_transformed)} transformed + original cameras to {out_dir}")

    # Point clouds
    xyz = np.array([p.xyz for p in recon_obj.points3D.values()])
    rgb = np.array([p.color if p.color is not None else [127, 127, 127] for p in recon_obj.points3D.values()])
    header = ["ply", "format ascii 1.0", f"element vertex {len(xyz)}",
              "property float x", "property float y", "property float z",
              "property uchar red", "property uchar green", "property uchar blue", "end_header"]

    def write_ply(path, pts, colors):
        with open(path, "w") as f:
            f.write("\n".join(header) + "\n")
            for p, c in zip(pts, colors):
                f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {c[0]} {c[1]} {c[2]}\n")

    write_ply(os.path.join(out_dir, "object_original.ply"), xyz, rgb)
    write_ply(os.path.join(out_dir, "object_aligned_sim3_pose_only.ply"), s * (xyz @ R.T) + t, rgb)

    # Sim3 matrix + compact
    T = np.eye(4)
    T[:3, :3] = s * R
    T[:3, 3] = t
    np.savetxt(os.path.join(out_dir, "sim3_pose_only.txt"), T, header="Sim3 (4x4) Object->Scene")
    sim3_compact_path = os.path.join(out_dir, "sim3_pose_only_compact.txt")
    save_sim3_compact(s, R, t, sim3_compact_path)
    logger.info(f"Saved point clouds and Sim3 to {out_dir}")

    write_aligned_colmap_model(args, sim3_compact_path, logger)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    logger = setup_logger(args.out_dir)

    _maybe_init_wandb(logger)

    start_end_frames = json.load(open(args.start_end_frame_json)) if args.start_end_frame_json else {}

    logger.info("Loading reconstructions...")
    recon_scene = pycolmap.Reconstruction(args.model_scene)
    recon_obj = pycolmap.Reconstruction(args.model_object)

    _, _, names_s = get_camera_poses(recon_scene, [])
    _, _, names_o = get_camera_poses(recon_obj, [])
    all_common = sorted(set(names_s).intersection(names_o))
    logger.info(f"Total common frames across both models: {len(all_common)}")

    nav_interval = select_best_nav_demo(args.nav_demo, all_common, start_end_frames, args.use_all_frames, logger)
    if args.use_all_frames:
        common = list(all_common)  # PATCH: use ALL common frames across every nav_demo (multi-position baseline for scale)
        logger.info(f"[use_all_frames] using all {len(common)} common frames across nav_demos (not just the best demo's interval)")
    else:
        common = find_common_frames_in_nav_intervals(all_common, [nav_interval])
    logger.info(f"Common frames after filtering: {len(common)}")

    if args.exclude_frames:
        excl = set(args.exclude_frames)
        before = list(common)
        common = [c for c in common if c not in excl]
        dropped = [c for c in before if c in excl]
        logger.info(f"Excluded {len(dropped)} frames via --exclude_frames "
                    f"(dropped: {sorted(dropped)}); common now {len(common)}.")

    pts_scene, rot_scene, _ = get_camera_poses(recon_scene, common)
    pts_obj, rot_obj, _ = get_camera_poses(recon_obj, common)
    X_obj_pts, X_scene_pts = collect_point_correspondences_via_2d(recon_obj, recon_scene, common)

    # --- Optional opposite-side camera filter (operates in object/VGGT frame) ---
    if args.filter_opposite_side and len(pts_obj) >= MIN_SAMPLES:
        obj_pts3d = np.array([p.xyz for p in recon_obj.points3D.values()])
        # Clip outlier object points (VGGT "at infinity" clusters) before
        # computing the centroid — otherwise the centroid drifts to z=-∞ and
        # makes every camera look like it's on the same side.
        if obj_pts3d.shape[0] > 100:
            tmp_centroid = obj_pts3d.mean(axis=0)
            d_pts = np.linalg.norm(obj_pts3d - tmp_centroid, axis=1)
            keep_pts = d_pts <= np.percentile(d_pts, 99)
            obj_pts3d = obj_pts3d[keep_pts]
            logger.info(f"  centroid input: kept {keep_pts.sum()}/{len(keep_pts)} object points "
                        f"(99-percentile distance clip).")
        if obj_pts3d.shape[0] > 0:
            obj_centroid = obj_pts3d.mean(axis=0)
            dirs = pts_obj - obj_centroid
            norms = np.linalg.norm(dirs, axis=1)
            valid = norms > 1e-9
            unit = np.zeros_like(dirs)
            unit[valid] = dirs[valid] / norms[valid, None]
            d_med = np.median(unit, axis=0)
            d_med /= max(np.linalg.norm(d_med), 1e-9)
            cos_thresh = float(np.cos(np.deg2rad(args.opposite_side_angle_deg)))
            cos_with_med = unit @ d_med
            keep = cos_with_med >= cos_thresh
            n_in, n_out = int(keep.sum()), int((~keep).sum())
            logger.info(
                f"\n=== Opposite-side camera filter (angle_deg={args.opposite_side_angle_deg}, "
                f"cos_thresh={cos_thresh:.4f}) ===\n"
                f"  object centroid (VGGT frame): {obj_centroid}\n"
                f"  median direction-from-centroid: {d_med}\n"
                f"  cos(direction, median): mean={cos_with_med.mean():.4f} "
                f"min={cos_with_med.min():.4f}\n"
                f"  inliers: {n_in}  outliers (opposite side): {n_out}"
            )
            if n_in < args.opposite_side_min_inliers:
                logger.warning(
                    f"  filter would leave {n_in} cameras (< {args.opposite_side_min_inliers}); "
                    f"keeping all."
                )
            else:
                pts_scene = pts_scene[keep]
                rot_scene = rot_scene[keep]
                pts_obj   = pts_obj[keep]
                rot_obj   = rot_obj[keep]
                common    = [n for n, k in zip(common, keep) if k]
                _log_to_wandb(logger, {
                    "sim3/opposite_side_inliers": n_in,
                    "sim3/opposite_side_outliers": n_out,
                    "sim3/opposite_side_cos_thresh": cos_thresh,
                })
                # Refresh 3D point correspondences against the surviving common set.
                try:
                    X_obj_pts, X_scene_pts = collect_point_correspondences_via_2d(recon_obj, recon_scene, common)
                except Exception as e:
                    logger.warning(f"  could not refilter 3D pairs after opposite-side filter ({e}); "
                                   f"keeping prior pair set.")
        else:
            logger.warning("  opposite-side filter skipped: object reconstruction has no 3D points.")

    if len(pts_scene) < MIN_SAMPLES:
        logger.error(f"Need at least {MIN_SAMPLES} common camera poses. Got {len(pts_scene)}.")
        sys.exit(1)
    logger.info(f"Found {len(pts_scene)} common camera poses and {len(X_obj_pts)} 3D point pairs.")

    _ransac_kw = dict(scale_min=args.ransac_scale_min, scale_max=args.ransac_scale_max,
                      res_thresh=args.ransac_res_thresh, n_trials=args.ransac_trials,
                      subset_size=args.ransac_subset_size)
    s, R, t = run_sim3_estimation(pts_obj, rot_obj, pts_scene, rot_scene, logger,
                                   use_ransac=args.ransac, ransac_kwargs=_ransac_kw)

    if args.filter_pose_outliers:
        # Compute per-pose camera-center residual on the initial fit.
        init_transformed = s * (pts_obj @ R.T) + t
        init_err = np.linalg.norm(init_transformed - pts_scene, axis=1)
        thresh = init_err.mean() + args.pose_outlier_zscore * init_err.std()
        keep = init_err <= thresh
        n_in, n_out = int(keep.sum()), int((~keep).sum())
        logger.info(
            f"\n=== Pose-outlier rejection (z={args.pose_outlier_zscore}) ===\n"
            f"  init residuals: mean={init_err.mean():.4f} std={init_err.std():.4f} "
            f"max={init_err.max():.4f} thresh={thresh:.4f}\n"
            f"  inliers: {n_in}  outliers: {n_out}"
        )
        _log_to_wandb(logger, {
            "sim3/outlier_thresh": float(thresh),
            "sim3/inliers": n_in,
            "sim3/outliers": n_out,
        })
        if n_in < args.pose_outlier_min_inliers:
            logger.warning(
                f"  too few inliers ({n_in} < min {args.pose_outlier_min_inliers}); "
                f"keeping the original fit."
            )
        else:
            # Filter poses
            pts_scene = pts_scene[keep]
            rot_scene = rot_scene[keep]
            pts_obj   = pts_obj[keep]
            rot_obj   = rot_obj[keep]
            common    = [n for n, k in zip(common, keep) if k]
            # Filter 3D point correspondences: only keep those whose underlying
            # frame names are in the surviving `common` set. The 3D pair set is
            # collected from per-frame 2D matches, so an exact name filter is
            # the safe move; if that's not tracked, skip the X-side filter
            # (keeping all 3D pairs is worse than nothing but not catastrophic).
            try:
                X_obj_pts, X_scene_pts = collect_point_correspondences_via_2d(recon_obj, recon_scene, common)
            except Exception as e:
                logger.warning(f"  could not refilter 3D point pairs ({e}); reusing all.")
            # Refit on inliers
            logger.info(f"  refitting on {len(pts_scene)} inliers ...")
            _ransac_kw = dict(scale_min=args.ransac_scale_min, scale_max=args.ransac_scale_max,
                      res_thresh=args.ransac_res_thresh, n_trials=args.ransac_trials,
                      subset_size=args.ransac_subset_size)
    s, R, t = run_sim3_estimation(pts_obj, rot_obj, pts_scene, rot_scene, logger,
                                   use_ransac=args.ransac, ransac_kwargs=_ransac_kw)

    pts_transformed, pos_err = log_alignment_metrics(s, R, t, pts_obj, pts_scene, X_obj_pts, X_scene_pts, logger)
    rot_obj_scene_cw = np.einsum("nij,jk->nik", rot_obj, R.T)

    save_outputs(args.out_dir, s, R, t, recon_obj, pts_obj, rot_obj, pts_transformed, rot_obj_scene_cw, common, pos_err, args, logger)


if __name__ == "__main__":
    main()