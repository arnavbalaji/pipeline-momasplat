"""Fit (R_SIM_TO_COLMAP, T_SIM_TO_COLMAP) via Umeyama between FK-derived
sim-world cam centers and COLMAP cam centers, with scale held fixed at the
known `delta_scale` from the unified config (or CLI override).

Why this script vs. the old pair (`fit_sim3_from_scene_poses.py` +
`fit_sim3_rotation_multi_demo.py`):
  * No `cam_height_sim` assumption (Z translation falls out of the fit).
  * No OG RPC dependency: head_fk.t_base_camera matches the URDF chain that
    OG runs internally, so we get the same sim-world cam pose without
    spawning OG.
  * Single-shot Umeyama on 6 DOF (R, T) with scale fixed.

Per-frame sim-world cam pose:
    1. Demo anchor in sim world is bootstrapped from the current R, T, scale
       (via colmap_c2w_to_sim_anchor on c2w[man_start]).
    2. For each in-window frame g, look up local index i = g - nav_start,
       read base[i] (x, y, yaw) and joints[i] (head_1, head_2, torso) from h5.
    3. Compose:
           T_world_base = anchor ∘ R_z(base_yaw_local) ∘ trans(base_xy_local)
           T_base_cam   = head_fk.t_base_camera(h1, h2, torso, cam_offset_json)
           T_world_cam  = T_world_base @ T_base_cam
       cam_pos_sim_world = T_world_cam[:3, 3].

Pair (cam_pos_sim_world, cam_pos_colmap) across all in-window frames, all
demos. Solve Umeyama with scale fixed → new R, T. Iterate (re-derive anchors
with the new R, T) until R changes by < tol.

Outputs:
    --out_json: fitted R, T plus per-iteration history and residual stats.
    Stdout: side-by-side comparison vs R_OLD, T_OLD from compute_centroids.py.

Usage (validate against the prev "man_merged_3viewpoints" dataset):
    python fit_sim3_umeyama_fk.py \\
        --scene_poses /mnt/efs/man_merged_3viewpoints_processed/scene_colmap_from_prev_v2/colmap_registered/scene_poses_interpolated.npz \\
        --start_stop_json /mnt/efs/man_merged_3viewpoints_processed/global_start_end_frames.json \\
        --h5_demo_dir /mnt/efs/man_merged_3viewpoints \\
        --cam_offset_json /home/ec2-user/3dmoma-action-generation/cam_offsets/cam_offset_26th_feb.json \\
        --delta_scale 6.934 \\
        --out_json /tmp/fitted_sim3_prev.json
"""

import argparse
import json
import os
import sys

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, "/home/ec2-user/3dmoma-action-generation")
from head_fk import t_base_camera  # noqa: E402

# Existing hardcoded reference values (compute_centroids.py:61-66).
R_OLD = np.array([
    [ 0.25604732,  0.96658476,  0.02269505],
    [ 0.29472547, -0.05537003, -0.95386098],
    [-0.92080067,  0.25098735, -0.29913949],
])
T_OLD = np.array([-2.78813192, 6.52689016, 8.35212658])


def colmap_c2w_to_sim_anchor(c2w, R_S2C, T_S2C, scale):
    """Return cam anchor in sim XY+yaw given COLMAP c2w and current Sim3."""
    cam_pos_colmap = c2w[:3, 3]
    cam_pos_sim = R_S2C.T @ (cam_pos_colmap - T_S2C) / float(scale)
    R_cam_colmap = c2w[:3, :3]
    cam_fwd_colmap = R_cam_colmap @ np.array([0.0, 0.0, 1.0])
    cam_fwd_sim = R_S2C.T @ cam_fwd_colmap
    yaw = float(np.arctan2(cam_fwd_sim[1], cam_fwd_sim[0]))
    return float(cam_pos_sim[0]), float(cam_pos_sim[1]), yaw


def base_anchor_from_cam_anchor(cam_xyz, cam_yaw, joints_at_anchor, cam_offset_json):
    """Subtract base→cam offset (FK at anchor joints) from a cam anchor to
    get the corresponding base anchor (x, y, yaw, z=0)."""
    T_b2c = t_base_camera(
        head_1=joints_at_anchor["head_1"],
        head_2=joints_at_anchor["head_2"],
        torso=joints_at_anchor["torso"],
        cam_offset_json=cam_offset_json,
    )
    cam_in_base = T_b2c[:3, 3]
    fwd_local = T_b2c[:3, :3] @ np.array([0.0, 0.0, 1.0])
    cam_yaw_offset = float(np.arctan2(fwd_local[1], fwd_local[0]))
    base_yaw = cam_yaw - cam_yaw_offset
    c, s = np.cos(base_yaw), np.sin(base_yaw)
    base_x = cam_xyz[0] - (cam_in_base[0] * c - cam_in_base[1] * s)
    base_y = cam_xyz[1] - (cam_in_base[0] * s + cam_in_base[1] * c)
    return base_x, base_y, base_yaw


def fk_cam_pos_world(base_anchor_xy, base_anchor_yaw, base_local, joints, cam_offset_json):
    """Compose sim-world cam center from anchor + per-frame base pose + FK.

    base_local: (bx, by, byaw) from h5 obs/base[i] (demo-local).
    joints: dict with head_1, head_2, torso for that frame.
    """
    bx, by, byaw = float(base_local[0]), float(base_local[1]), float(base_local[2])

    # Anchor → demo-local origin in sim world.
    ca, sa = np.cos(base_anchor_yaw), np.sin(base_anchor_yaw)
    base_world_x = base_anchor_xy[0] + ca * bx - sa * by
    base_world_y = base_anchor_xy[1] + sa * bx + ca * by
    base_world_yaw = base_anchor_yaw + byaw

    # Base → cam in ROS-optical (head_fk output).
    T_b2c = t_base_camera(
        head_1=joints["head_1"],
        head_2=joints["head_2"],
        torso=joints["torso"],
        cam_offset_json=cam_offset_json,
    )

    # World ← base SE3.
    T_w2b = np.eye(4)
    cw, sw = np.cos(base_world_yaw), np.sin(base_world_yaw)
    T_w2b[:3, :3] = np.array([[cw, -sw, 0.0], [sw, cw, 0.0], [0.0, 0.0, 1.0]])
    T_w2b[:3, 3] = [base_world_x, base_world_y, 0.0]

    return (T_w2b @ T_b2c)[:3, 3]


def umeyama_fixed_scale(src, tgt, scale):
    """Closed-form R, t such that tgt ≈ scale * R @ src + t.

    src, tgt: (N, 3) arrays.
    """
    src = np.asarray(src, dtype=np.float64)
    tgt = np.asarray(tgt, dtype=np.float64)
    mu_src = src.mean(axis=0)
    mu_tgt = tgt.mean(axis=0)
    Xs = src - mu_src
    Xt = tgt - mu_tgt
    M = Xs.T @ Xt          # 3×3
    U, _, Vt = np.linalg.svd(M)
    D = np.eye(3)
    if np.linalg.det(Vt.T @ U.T) < 0:
        D[2, 2] = -1
    R = Vt.T @ D @ U.T
    t = mu_tgt - scale * R @ mu_src
    return R, t


def gather_pairs(scene_poses_path, start_stop_json, h5_demo_dir,
                 cam_offset_json, R_init, T_init, scale, demo_filter,
                 frame_stride, max_demos):
    """Build pooled (sim_pos, colmap_pos) pairs across demos using current Sim3."""
    sp = np.load(scene_poses_path, allow_pickle=True)
    cam_centers_colmap = np.asarray([c[:3, 3] for c in sp["camtoworld"]])
    rot_colmap = np.asarray([c[:3, :3] for c in sp["camtoworld"]])
    frame_idx = np.asarray(sp["frame_indices"], dtype=np.int64)
    frame_to_pos = {int(f): cam_centers_colmap[i] for i, f in enumerate(frame_idx)}
    frame_to_c2w = {}
    for i, f in enumerate(frame_idx):
        m = np.eye(4)
        m[:3, :3] = rot_colmap[i]
        m[:3, 3] = cam_centers_colmap[i]
        frame_to_c2w[int(f)] = m

    start_stop = json.load(open(start_stop_json))
    demos = sorted(
        [d for d in start_stop if len(start_stop[d]) >= 4 and (demo_filter is None or d in demo_filter)],
        key=lambda d: start_stop[d][0],
    )
    if max_demos is not None:
        demos = demos[:max_demos]

    sim_pts, colmap_pts, demo_for_pt = [], [], []
    skipped = []

    for demo in demos:
        ss = start_stop[demo]
        man_start, man_end, nav_start, nav_end = (int(ss[0]), int(ss[1]), int(ss[2]), int(ss[3]))
        h5_path = os.path.join(h5_demo_dir, f"{demo}.h5")
        if not os.path.isfile(h5_path):
            skipped.append((demo, "no h5"))
            continue
        # Anchor frame: prefer man_start, else the nearest registered frame
        # within [man_start, man_end] (this gives a usable anchor when the
        # scene_poses file is sparse and doesn't contain man_start exactly).
        anchor_frame = man_start
        if anchor_frame not in frame_to_c2w:
            in_window = sorted([f for f in frame_to_c2w if man_start <= f <= man_end])
            if not in_window:
                skipped.append((demo, f"no c2w in [man_start={man_start}, man_end={man_end}]"))
                continue
            anchor_frame = in_window[0]

        with h5py.File(h5_path, "r") as hf:
            obs = hf["obs"]
            if "base" not in obs or "head_joints" not in obs or "torso" not in obs:
                skipped.append((demo, "h5 missing base/head_joints/torso"))
                continue
            base_arr = np.asarray(obs["base"][...], dtype=np.float64)
            head_arr = np.asarray(obs["head_joints"][...], dtype=np.float64)
            torso_arr = np.asarray(obs["torso"][...], dtype=np.float64)

        n_local = len(base_arr)
        local_man_start = anchor_frame - nav_start
        if local_man_start < 0 or local_man_start >= n_local:
            skipped.append((demo, f"local_anchor {local_man_start} OOB ({n_local})"))
            continue

        # Anchor at anchor_frame: cam anchor (from R_init, T_init), then back out
        # base anchor using FK at the joints recorded at anchor_frame.
        joints_anchor = {
            "head_1": float(head_arr[local_man_start, 0]),
            "head_2": float(head_arr[local_man_start, 1]),
            "torso":  float(torso_arr[local_man_start]),
        }
        cam_x, cam_y, cam_yaw = colmap_c2w_to_sim_anchor(
            frame_to_c2w[anchor_frame], R_init, T_init, scale)
        base_ax, base_ay, base_ayaw = base_anchor_from_cam_anchor(
            (cam_x, cam_y), cam_yaw, joints_anchor, cam_offset_json)
        # Subtract demo-local base[man_start] so the *world* base anchor is
        # the position the demo was actually started at, not the post-motion
        # pose at man_start.
        bx0, by0, byaw0 = (
            float(base_arr[local_man_start, 0]),
            float(base_arr[local_man_start, 1]),
            float(base_arr[local_man_start, 2]),
        )
        # If demo-local base evolves from origin: anchor refers to base[0]=0,
        # so invert: world @ base[0] = anchor; world @ base[man_start] gives
        # the cam anchor we just placed. We need the world transform that
        # maps base[man_start] → (base_ax, base_ay, base_ayaw).
        # Equivalent: anchor for base[0] = anchor for base[man_start] minus
        # R_z(base_ayaw - byaw0) applied to (bx0, by0).
        anchor_yaw0 = base_ayaw - byaw0
        c0, s0 = np.cos(anchor_yaw0), np.sin(anchor_yaw0)
        anchor_x0 = base_ax - (c0 * bx0 - s0 * by0)
        anchor_y0 = base_ay - (s0 * bx0 + c0 * by0)

        added = 0
        for g in range(nav_start, nav_end + 1, frame_stride):
            if g not in frame_to_pos:
                continue
            i = g - nav_start
            if i < 0 or i >= n_local:
                continue
            joints = {
                "head_1": float(head_arr[i, 0]),
                "head_2": float(head_arr[i, 1]),
                "torso":  float(torso_arr[i]),
            }
            cam_pos_sim = fk_cam_pos_world(
                (anchor_x0, anchor_y0), anchor_yaw0,
                base_arr[i], joints, cam_offset_json,
            )
            sim_pts.append(cam_pos_sim)
            colmap_pts.append(frame_to_pos[g])
            demo_for_pt.append(demo)
            added += 1
        if added == 0:
            skipped.append((demo, "no in-window frames in scene_poses"))

    return (
        np.asarray(sim_pts), np.asarray(colmap_pts),
        np.asarray(demo_for_pt), skipped,
    )


def rotation_change_deg(R_a, R_b):
    dR = R_a @ R_b.T
    return float(np.degrees(np.linalg.norm(Rotation.from_matrix(dR).as_rotvec())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene_poses", required=True)
    ap.add_argument("--start_stop_json", required=True)
    ap.add_argument("--h5_demo_dir", required=True)
    ap.add_argument("--cam_offset_json", required=True)
    ap.add_argument("--delta_scale", type=float, required=True,
                    help="depth_scale from unified_config (COLMAP units / m)")
    ap.add_argument("--max_demos", type=int, default=None)
    ap.add_argument("--frame_stride", type=int, default=5,
                    help="sample every Nth in-window frame to keep #pairs manageable")
    ap.add_argument("--n_iters", type=int, default=5)
    ap.add_argument("--tol_rot_deg", type=float, default=0.05)
    ap.add_argument("--tol_trans_m", type=float, default=0.005)
    ap.add_argument("--R_init", type=str, default=None,
                    help="path to JSON with R_SIM_TO_COLMAP/T_SIM_TO_COLMAP. Default: hardcoded R_OLD/T_OLD.")
    ap.add_argument("--demo_subset", type=str, default=None,
                    help="comma-separated list of demos to use (e.g. demo_0,demo_1)")
    ap.add_argument("--out_json", default=None)
    args = ap.parse_args()

    if args.R_init is not None:
        with open(args.R_init) as f:
            init = json.load(f)
        R = np.asarray(init["R_SIM_TO_COLMAP"], dtype=np.float64)
        T = np.asarray(init["T_SIM_TO_COLMAP"], dtype=np.float64)
    else:
        R = R_OLD.copy()
        T = T_OLD.copy()
    scale = float(args.delta_scale)

    demo_filter = None
    if args.demo_subset:
        demo_filter = set(args.demo_subset.split(","))

    print(f"[INFO] scale (fixed) = {scale}")
    print(f"[INFO] R_init = R_OLD; T_init = T_OLD" if args.R_init is None else f"[INFO] R_init from {args.R_init}")

    # Baseline pass: residuals using R_OLD, T_OLD as the actual transform
    # (anchors derived from R_OLD/T_OLD, fit not applied). Tells us whether
    # the old hardcoded values are themselves a good Sim3 for the FK
    # trajectories, independent of any refit.
    sim_pts0, col_pts0, _, _ = gather_pairs(
        args.scene_poses, args.start_stop_json, args.h5_demo_dir,
        args.cam_offset_json, R_OLD, T_OLD, scale, demo_filter,
        args.frame_stride, args.max_demos,
    )
    res0 = col_pts0 - (scale * (R_OLD @ sim_pts0.T).T + T_OLD)
    rms0 = float(np.sqrt(np.mean(np.sum(res0 ** 2, axis=1)))) / scale * 1000
    max0 = float(np.max(np.linalg.norm(res0, axis=1))) / scale * 1000
    print(f"[BASELINE] R_OLD/T_OLD direct: rms={rms0:.1f} mm  max={max0:.1f} mm  (n={len(sim_pts0)})")

    history = []
    for it in range(args.n_iters):
        sim_pts, col_pts, demo_for_pt, skipped = gather_pairs(
            args.scene_poses, args.start_stop_json, args.h5_demo_dir,
            args.cam_offset_json, R, T, scale, demo_filter,
            args.frame_stride, args.max_demos,
        )
        if len(sim_pts) < 10:
            print(f"[FAIL] only {len(sim_pts)} pairs; skipped={skipped}")
            return
        R_new, T_new = umeyama_fixed_scale(sim_pts, col_pts, scale)

        residuals = col_pts - (scale * (R_new @ sim_pts.T).T + T_new)
        rms = float(np.sqrt(np.mean(np.sum(residuals ** 2, axis=1))))
        max_err = float(np.max(np.linalg.norm(residuals, axis=1)))
        rot_change = rotation_change_deg(R_new, R)
        trans_change = float(np.linalg.norm(T_new - T))

        history.append({
            "iter": it, "n_pairs": int(len(sim_pts)),
            "rms_m": rms / scale, "rms_colmap": rms,
            "max_err_m": max_err / scale,
            "rot_change_deg": rot_change,
            "trans_change_colmap": trans_change,
            "n_demos_used": int(len(set(demo_for_pt))),
            "skipped": skipped,
        })
        print(f"[iter {it}] pairs={len(sim_pts)} demos={len(set(demo_for_pt))} "
              f"rms={rms / scale * 1000:.1f} mm  max={max_err / scale * 1000:.1f} mm  "
              f"ΔR={rot_change:.4f}° ΔT={trans_change / scale * 1000:.2f} mm")

        R, T = R_new, T_new
        if rot_change < args.tol_rot_deg and trans_change / scale < args.tol_trans_m:
            print(f"[INFO] converged at iter {it}")
            break

    print("\n=== FITTED Sim3 ===")
    print("R_SIM_TO_COLMAP = [")
    for row in R:
        print(f"    [{row[0]:+.8f}, {row[1]:+.8f}, {row[2]:+.8f}],")
    print("]")
    print(f"T_SIM_TO_COLMAP = np.array([{T[0]:+.8f}, {T[1]:+.8f}, {T[2]:+.8f}])")
    print(f"delta_scale = {scale}")

    print("\n=== COMPARED TO R_OLD / T_OLD ===")
    print(f"ΔR vs R_OLD = {rotation_change_deg(R, R_OLD):.4f}°")
    print(f"ΔT vs T_OLD = {(T - T_OLD).tolist()}  ‖ΔT‖ = "
          f"{np.linalg.norm(T - T_OLD) / scale * 1000:.2f} mm in sim units")

    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump({
                "R_SIM_TO_COLMAP": R.tolist(),
                "T_SIM_TO_COLMAP": T.tolist(),
                "delta_scale": scale,
                "history": history,
                "R_OLD_dot_R_deg": rotation_change_deg(R, R_OLD),
                "T_minus_T_OLD": (T - T_OLD).tolist(),
                "scene_poses": args.scene_poses,
                "h5_demo_dir": args.h5_demo_dir,
                "cam_offset_json": args.cam_offset_json,
            }, f, indent=2)
        print(f"\n[DONE] wrote {args.out_json}")


if __name__ == "__main__":
    main()
