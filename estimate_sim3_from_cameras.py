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

# --- RANSAC & Robust Parameters ---
# RANSAC is no longer needed in this simplified flow, but we keep the robust constants.
MIN_SAMPLES = 4  
HUBER_THRESHOLD = 1.0
SCALE_BOUNDS = [1e-5, 1e5] 


import logging
import sys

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
    parser.add_argument("--image_names", default=[], type=str, nargs="+", required=False, help="Shared image names.")
    parser.add_argument("--max_image_index", type=int, default=None, help="Optional max image index to consider.")
    parser.add_argument("--out_dir", type=str, required=True, help="Directory to save all outputs.")
    parser.add_argument("--start_end_frame_json", type=str, required=True, help="Path to global start/end frame JSON.")
    parser.add_argument("--nav_demo", type=str, required=True, help="Navigation demo name for filtering frames.")
    parser.add_argument("--use_all_frames", action='store_true', help="If set, use all common frames without filtering.")
    return parser.parse_args()

def write_aligned_colmap_model(args, sim3_path: str):
    out_model_dir = os.path.join(args.out_dir, "colmap_object_aligned_sim3_pose_only")
    os.makedirs(out_model_dir, exist_ok=True)

    cmd = [
        "colmap",
        "model_transformer",
        "--input_path", args.model_object,
        "--output_path", out_model_dir,
        "--transform_path", sim3_path,  # compact file
    ]
    print("\nRunning COLMAP model_transformer:")
    print("  " + " ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"Aligned COLMAP model written to: {out_model_dir}")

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

        # --- iterate object 2D points ---
        for p2d_obj in img_obj.points2D:
            if not p2d_obj.has_point3D():
                continue

            xy = p2d_obj.xy
            dists = np.linalg.norm(scene_xy - xy[None, :], axis=1)
            j = np.argmin(dists)

            if dists[j] <= pixel_tol:
                X_obj = recon_obj.points3D[p2d_obj.point3D_id].xyz
                X_scene = recon_scene.points3D[scene_p3d_ids[j]].xyz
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

def refine_sim3_scipy(pos_obj, rot_obj, pos_scene, rot_scene, s_init, R_init, t_init):
    """
    Perform Robust Non-Linear Least Squares Optimization (Huber Loss, TRF method)
    on camera poses.
    """
    
    # Weighting: Rotation error is scaled by the typical scene size
    avg_radius = np.mean(np.linalg.norm(pos_scene - np.mean(pos_scene, axis=0), axis=1))
    rot_weight = avg_radius * 1.5 

    print(f"\nRefining Sim(3) with Joint Robust Optimization on Poses...")
    print(f"  > Hubber Threshold (Cameras): {HUBER_THRESHOLD:.2f}")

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
        verbose=1,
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
    #import pdb; pdb.set_trace()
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
    #import pdb; pdb.set_trace()
    return filtered_frames

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    logger = setup_logger(args.out_dir)
    start_end_frame_json = args.start_end_frame_json
    start_end_frames = json.load(open(start_end_frame_json, "r")) if start_end_frame_json is not None else {}
    nav_interals = []
    for key in start_end_frames.keys():
        if key == args.nav_demo:
            if not args.use_all_frames:
                nav_interals.append((start_end_frames[key][2] - 200, start_end_frames[key][2]))
            else:
                nav_interals.append((start_end_frames[key][0] - 200, start_end_frames[key][-1]))
    print("Using navigation intervals:", nav_interals)
    logger.info("Loading reconstructions...")
    recon_scene = pycolmap.Reconstruction(args.model_scene)
    recon_obj = pycolmap.Reconstruction(args.model_object) 

    # 1. Prepare Data: Poses and 3D Points (Points are only for final metrics/saving)
    pts_scene, rot_scene, names_s = get_camera_poses(recon_scene, args.image_names)
    pts_obj, rot_obj, names_o = get_camera_poses(recon_obj, args.image_names)
    
    #import pdb; pdb.set_trace()
    
    # Filter to common set
    common = sorted(list(set(names_s).intersection(names_o)))
    print("ALL COMMON FRAMES:", common)
    common = find_common_frames_in_nav_intervals(common, nav_interals)#[1:]#[:29]
    #common = [img for img in common if int(img.split(".")[0]) <= args.max_image_index] if args.max_image_index is not None else common
    logger.info(f"Common frames after filtering: {common}")
    pts_scene, rot_scene, _ = get_camera_poses(recon_scene, common)
    pts_obj, rot_obj, _ = get_camera_poses(recon_obj, common)
    
    # Collect 3D points for final quality report and saving
    X_obj_pts, X_scene_pts = collect_point_correspondences_via_2d(recon_obj, recon_scene, common)

    if len(pts_scene) < MIN_SAMPLES:
        logger.error(f"Error: Need at least {MIN_SAMPLES} common camera poses for Sim(3) estimation.")
        sys.exit(1)

    logger.info(f"Found {len(pts_scene)} common camera poses and {len(X_obj_pts)} 3D point pairs (used for reporting only).")

    # # 2. STEP 1: Estimate Scale using median of Camera Poses
    # s_init = estimate_scale_median_robust(pts_obj, pts_scene)
    # s_init = 10.0  # TEMP FIX FOR TESTING
    # print(f"\n[Step 1] Initial Scale estimated via Robust MEDIAN on Camera Poses: s_init={s_init:.6f}")

    # # 3. STEP 2: Estimate Sim(3) (R, t) using closed-form Umeyama on the scaled Poses
    # # Apply the scale to the source poses, then solve for R and t.
    # pts_obj_scaled = pts_obj * s_init
    s_closed, R_init, t_init = estimate_sim3_closed_form(pts_obj, pts_scene)

    
    # We use the median scale (s_init) and the R, t from the closed-form Umeyama
    logger.info(f"[Step 2] Closed-form R, t estimated from scaled poses. R_init: {R_init[0,:3]}...")

    # 4. STEP 3: Tight Refinement (on Camera Poses) - Sim(3) with all 7 DoF
    try:
        #import pdb; pdb.set_trace()
        s_final, R_final, t_final = refine_sim3_scipy(
            pts_obj, rot_obj, pts_scene, rot_scene, s_closed, R_init, t_init
        )
    except ValueError as e:
        if "`x0` is infeasible" in str(e):
             print(f"\n[CRITICAL ERROR] Optimizer rejected initial guess (s={s_init:.2e}). Check initial data quality.")
             sys.exit(1) # Fail if the stable initialization is still rejected
        else:
            raise e

    # 5. Apply Final Transform & Compute Residuals
    pts_transformed = s_final * (pts_obj @ R_final.T) + t_final
    pos_err = np.linalg.norm(pts_transformed - pts_scene, axis=1) # The camera center residuals
    rot_obj_scene_cw = np.einsum("nij,jk->nik", rot_obj, R_final.T)

    
    logger.info("\n=== Final Sim(3) Alignment ===")
    logger.info(f"Scale: {s_final:.6f}")
    logger.info(f"Translation: {t_final}")
    logger.info(f"Mean Camera Center Error: {pos_err.mean():.4f}")
    logger.info(f"Median Camera Center Error: {np.median(pos_err):.4f}")

    # 6. Save Transformed Camera Centers and Residuals
    out_cams_npz = os.path.join(args.out_dir, "object_cameras_transformed_sim3_pose_only.npz")
    save_camera_centers_npz(pts_transformed, rot_obj_scene_cw, out_cams_npz, common, pos_err)
    logger.info(f"\nSaved {len(pts_transformed)} transformed object cameras to {out_cams_npz}")

    # 7. Compute 3D Point Residuals (Model Fidelity Measure)
    if X_obj_pts.size > 0:
        logger.info("\n--- Model Fidelity (3D Point Residuals) ---")
        point_residuals = compute_point_residuals(
            X_obj_pts, X_scene_pts, s_final, R_final, t_final
        )
        
        N = len(point_residuals)
        logger.info(f"Found {N} corresponding 3D point pairs for reporting.")
        logger.info(f"RMS 3D Point Residual: {np.sqrt(np.mean(point_residuals**2)):.6f}")
        logger.info(f"Mean 3D Point Residual: {point_residuals.mean():.6f}")
        logger.info(f"Median 3D Point Residual: {np.median(point_residuals):.6f}")
    
    # 8. Transform and Save Point Cloud
    logger.info("\nTransforming and saving point cloud...")
    xyz = np.array([p.xyz for p in recon_obj.points3D.values()])
    rgb = np.array([p.color if p.color is not None else [127,127,127] for p in recon_obj.points3D.values()])
    
    xyz_new = s_final * (xyz @ R_final.T) + t_final
    
    out_ply = os.path.join(args.out_dir, "object_aligned_sim3_pose_only.ply")
    header = [
        "ply", "format ascii 1.0", f"element vertex {len(xyz)}",
        "property float x", "property float y", "property float z",
        "property uchar red", "property uchar green", "property uchar blue",
        "end_header"
    ]

    # save origginal object points as well and original cameras
    out_ply_orig = os.path.join(args.out_dir, "object_original.ply")
    with open(out_ply_orig, "w") as f:
        f.write("\n".join(header) + "\n")
        for p, c in zip(xyz, rgb):
            f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {c[0]} {c[1]} {c[2]}\n")
    
    out_cams_npz_orig = os.path.join(args.out_dir, "object_cameras_original.npz")
    save_camera_centers_npz(pts_obj, rot_obj, out_cams_npz_orig, common, np.zeros(len(pts_obj)))
    logger.info(f"Saved original object point cloud and cameras to {args.out_dir}")

    with open(out_ply, "w") as f:
        f.write("\n".join(header) + "\n")
        for p, c in zip(xyz_new, rgb):
            f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {c[0]} {c[1]} {c[2]}\n")
            
    T = np.eye(4)
    T[:3, :3] = s_final * R_final
    T[:3, 3] = t_final
    np.savetxt(os.path.join(args.out_dir, "sim3_pose_only.txt"), T, header="Sim3 (4x4) Object->Scene")
    logger.info(f"Saved point cloud and Sim3 matrix to {args.out_dir}")


    # 🔑 New: compact format for model_transformer
    sim3_compact_path = os.path.join(args.out_dir, "sim3_pose_only_compact.txt")
    save_sim3_compact(s_final, R_final, t_final, sim3_compact_path)
    logger.info(f"Saved Sim3 (matrix + compact) to {args.out_dir}")
    write_aligned_colmap_model(args, sim3_compact_path)


if __name__ == "__main__":
    main()