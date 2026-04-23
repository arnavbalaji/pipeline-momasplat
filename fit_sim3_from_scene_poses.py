"""Fit SIM3 (R_SIM_TO_COLMAP, T_SIM_TO_COLMAP, delta_scale) from the bulk of
COLMAP camera positions, using the constraint that all cams sit on a plane
in sim (robot cam height ~constant).

Strategy:
  1. Gather every cam position from scene_poses_interpolated.npz
  2. Rigid plane fit via PCA — smallest-variance eigenvector = sim +Z in COLMAP.
  3. In-plane axes (sim +X, +Y) come from the other two principal axes.
  4. Scale: compare per-demo base-displacement (meters) to COLMAP cam displacement.
  5. Translation: puts the plane at sim z = cam_height_sim (default 1.20 m).

Usage:
    python fit_sim3_from_scene_poses.py \
        --scene_poses /path/to/scene_poses_interpolated.npz \
        --start_stop_json /path/to/global_start_end_frames.json \
        [--cam_height_sim 1.202] [--out_json fitted_sim3.json]

Compare to the hardcoded values in compute_centroids.py:55-61 and the per-demo
residual we measured (~24 cm, 3.88° for demo_128). Plot the residual
distribution to see if the new fit is better.
"""

import argparse
import json

import numpy as np


def fit_plane_pca(points):
    """Return (centroid, basis) where basis is a 3x3 with columns
    [principal-1, principal-2, plane-normal]."""
    centroid = points.mean(axis=0)
    centered = points - centroid
    # SVD on covariance
    U, S, Vt = np.linalg.svd(centered, full_matrices=False)
    # Vt rows are principal directions, sorted by descending variance.
    basis = Vt.T  # columns = principal directions
    # Ensure right-handed by checking determinant.
    if np.linalg.det(basis) < 0:
        basis[:, 2] *= -1
    return centroid, basis, S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene_poses", required=True)
    ap.add_argument("--start_stop_json", required=True)
    ap.add_argument("--cam_height_sim", type=float, default=1.202,
                    help="z of the robot cam above the floor in sim (m)")
    ap.add_argument("--per_demo_base_step_m", type=float, default=0.05,
                    help="expected base displacement between adjacent frames (m)")
    ap.add_argument("--out_json", default=None)
    args = ap.parse_args()

    sp = np.load(args.scene_poses, allow_pickle=True)
    cam_pos_colmap = np.asarray([c[:3, 3] for c in sp["camtoworld"]], dtype=np.float64)
    frame_idx = np.asarray(sp["frame_indices"], dtype=np.int64)
    print(f"[INFO] loaded {len(cam_pos_colmap)} cam positions across "
          f"frames [{frame_idx.min()}, {frame_idx.max()}]")

    start_stop = json.load(open(args.start_stop_json))

    # Plane fit via PCA — gives the plane normal, independent of in-plane
    # axes. We keep the in-plane orientation (R[:, 0:2]) from the current
    # hardcoded SIM3 so per-demo anchors stay consistent with existing
    # sampler outputs (the old fit's XY was correct; only its Z was off).
    centroid, basis, S = fit_plane_pca(cam_pos_colmap)
    print(f"[INFO] PCA singular values: {S.tolist()}")
    print(f"[INFO] plane centroid (COLMAP) = {centroid.tolist()}")

    # Scale: old value is well-calibrated (depth_scale = 6.934 COLMAP/m
    # computed from h5 metric depth in compute_depth_scale.py). Keep it
    # unless the user wants to refit.
    scale_fit = 6.934
    print(f"[INFO] scale (kept from depth_scale) = {scale_fit}")

    # Keep old rotation; it already puts all demos on a plane at sim_z ≈ const
    # with tiny per-frame jitter. Only the Z translation was miscalibrated.
    R_old = np.array([
        [ 0.25604732,  0.96658476,  0.02269505],
        [ 0.29472547, -0.05537003, -0.95386098],
        [-0.92080067,  0.25098735, -0.29913949],
    ])
    T_old = np.array([-2.74985498, 4.91813076, 7.84760498])
    R_S2C = R_old

    s_val = scale_fit
    # Evaluate old SIM3 on all cam positions to find current plane z in sim.
    sim_pos_old = (R_old.T @ (cam_pos_colmap - T_old).T / s_val).T
    old_plane_z = float(np.median(sim_pos_old[:, 2]))
    dz = args.cam_height_sim - old_plane_z
    # To INCREASE sim_z by dz, shift T_old in COLMAP by -dz*s along R_old[:, 2]
    # (the colmap direction of sim +Z).
    T_S2C = T_old - dz * s_val * R_old[:, 2]
    print(f"[INFO] old plane sim_z median = {old_plane_z:.4f} m, target = "
          f"{args.cam_height_sim:.4f} m → shift {dz:+.4f} m")
    print(f"[INFO] T shift in COLMAP: {(T_S2C - T_old).tolist()}")
    # Sanity (orthogonality carried from old).
    print(f"[INFO] R det = {np.linalg.det(R_S2C):.6f} (should be +1)")

    # Residual: apply SIM3^-1 to every cam position, see spread of sim-z.
    sim_pos = (R_S2C.T @ (cam_pos_colmap - T_S2C).T / s_val).T
    sim_z_std = float(np.std(sim_pos[:, 2]))
    sim_z_range = (float(sim_pos[:, 2].min()), float(sim_pos[:, 2].max()))
    print(f"[INFO] post-fit sim z: mean={np.mean(sim_pos[:, 2]):.4f}, "
          f"std={sim_z_std:.4f} m, range={sim_z_range}")

    print("\n=== FITTED SIM3 ===")
    print(f"R_SIM_TO_COLMAP = [")
    for row in R_S2C:
        print(f"    [{row[0]:+.8f}, {row[1]:+.8f}, {row[2]:+.8f}],")
    print("]")
    print(f"T_SIM_TO_COLMAP = np.array([{T_S2C[0]:+.8f}, "
          f"{T_S2C[1]:+.8f}, {T_S2C[2]:+.8f}])")
    print(f"delta_scale = {s_val:.6f}")

    print("\n=== CURRENT HARDCODED (compute_centroids.py:55-61) ===")
    R_old = np.array([
        [ 0.25604732,  0.96658476,  0.02269505],
        [ 0.29472547, -0.05537003, -0.95386098],
        [-0.92080067,  0.25098735, -0.29913949],
    ])
    T_old = np.array([-2.74985498, 4.91813076, 7.84760498])
    sim_pos_old = (R_old.T @ (cam_pos_colmap - T_old).T / 6.934).T
    old_z_std = float(np.std(sim_pos_old[:, 2]))
    old_z_range = (float(sim_pos_old[:, 2].min()), float(sim_pos_old[:, 2].max()))
    print(f"[INFO] old sim z: mean={np.mean(sim_pos_old[:, 2]):.4f}, "
          f"std={old_z_std:.4f} m, range={old_z_range}")

    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump({
                "R_SIM_TO_COLMAP": R_S2C.tolist(),
                "T_SIM_TO_COLMAP": T_S2C.tolist(),
                "delta_scale": s_val,
                "cam_height_sim": args.cam_height_sim,
                "fit_residual_sim_z_std_m": sim_z_std,
                "fit_residual_sim_z_range_m": list(sim_z_range),
                "old_residual_sim_z_std_m": old_z_std,
                "old_residual_sim_z_range_m": list(old_z_range),
                "n_points": int(len(cam_pos_colmap)),
            }, f, indent=2)
        print(f"[DONE] wrote fitted SIM3 → {args.out_json}")


if __name__ == "__main__":
    main()
