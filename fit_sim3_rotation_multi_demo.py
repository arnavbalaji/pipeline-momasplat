"""Multi-demo refit of R_SIM_TO_COLMAP.

For each demo:
  1. Compute anchor_sim via colmap_c2w_to_sim_anchor(scene_c2w[first_frame]).
  2. Place robot in OG at anchor_sim, H5 joints at man_start frame, no retarget.
  3. Read cam pose in OG world → (pC_sim, qC_sim_usd).
  4. Read scene_c2w[first_frame] → R_cw_colmap_opt.

Then for each demo: candidate R_S2C = R_cw_colmap_opt · FLIP · R_cw_sim_usd^T.
Median / average across demos gives a globally-consistent R that folds the
rotational calibration offset into R_SIM_TO_COLMAP, so zero base_delta →
zero cam_delta for every demo.

Requires OG RPC server on 127.0.0.1:5556. Intended to run in the 'behavior'
env so it can import OG helpers.
"""

import argparse
import json
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, "/home/ec2-user/3dmoma-action-generation")
sys.path.insert(0, "/home/ec2-user/pipeline-momasplat")

from og_rpc import OGSession  # noqa: E402
from og_rpc_client_debug_cam import set_named_joints  # noqa: E402
from h5_utils import parse_h5_from_dsets  # noqa: E402
from sample_base_deltas_ik_colmap import colmap_c2w_to_sim_anchor  # noqa: E402
from cam_utils import apply_cam_offset, load_cam_offset  # noqa: E402
import h5py  # noqa: E402


FLIP = np.diag([1.0, -1.0, -1.0])
R_OLD = np.array([
    [ 0.25604732,  0.96658476,  0.02269505],
    [ 0.29472547, -0.05537003, -0.95386098],
    [-0.92080067,  0.25098735, -0.29913949],
])


def chordal_average(rotations):
    """Return the chordal-distance mean rotation of a list of 3×3 rotations."""
    M = np.zeros((3, 3))
    for R in rotations:
        M += R
    U, _, Vt = np.linalg.svd(M)
    Rmean = U @ Vt
    if np.linalg.det(Rmean) < 0:
        U[:, -1] *= -1
        Rmean = U @ Vt
    return Rmean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene_poses", required=True)
    ap.add_argument("--start_stop_json", required=True,
                    help="global start_end_frames with nav window")
    ap.add_argument("--h5_demo_dir", required=True)
    ap.add_argument("--cam_extrinsics_json", default="/home/ec2-user/3dmoma-action-generation/cam_extrinsics/cam_extrinsics_jan_28.json")
    ap.add_argument("--cam_offset_json", default="/home/ec2-user/3dmoma-action-generation/cam_offsets/cam_offset_26th_feb.json")
    ap.add_argument("--delta_scale", type=float, default=6.934)
    ap.add_argument("--n_demos", type=int, default=15)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5556)
    ap.add_argument("--out_json", default=None)
    args = ap.parse_args()

    sp = np.load(args.scene_poses, allow_pickle=True)
    pos_list = [np.asarray(c[:3, 3]) for c in sp["camtoworld"]]
    rot_list = [np.asarray(c[:3, :3]) for c in sp["camtoworld"]]
    frame_idx = np.asarray(sp["frame_indices"], dtype=np.int64)
    frame_to_c2w = {int(f): np.eye(4) for f in frame_idx}
    for f, p, R in zip(frame_idx, pos_list, rot_list):
        m = np.eye(4); m[:3, :3] = R; m[:3, 3] = p
        frame_to_c2w[int(f)] = m

    start_stop = json.load(open(args.start_stop_json))
    demos = sorted(
        [d for d in start_stop if len(start_stop[d]) >= 4],
        key=lambda d: start_stop[d][0],
    )[:args.n_demos]
    print(f"[INFO] evaluating {len(demos)} demos")

    cam_off = load_cam_offset(args.cam_offset_json)

    candidates = []
    demo_rows = []

    with OGSession(host=args.host, port=args.port) as sess:
        robot = sess.robot
        cam = sess.cam
        og = sess.og
        sim_step = og.sim.step
        sim_render = og.sim.render
        joint_names = list(robot.joints)
        get_jpos = robot.get_joint_positions
        set_jpos = robot.set_joint_positions
        set_robot_pos = robot.set_position_orientation
        set_cam_pose = cam.set_position_orientation
        get_cam_pose = cam.get_position_orientation

        for demo in demos:
            ss = start_stop[demo]
            first_frame = int(ss[0])
            if first_frame not in frame_to_c2w:
                print(f"  [SKIP] {demo}: no scene_c2w[{first_frame}]")
                continue
            scene_c2w = frame_to_c2w[first_frame]
            try:
                cam_anchor = colmap_c2w_to_sim_anchor(scene_c2w, args.delta_scale)
            except Exception as e:
                print(f"  [SKIP] {demo}: colmap_c2w_to_sim_anchor failed: {e}")
                continue
            # Mirror _capture_origin_cam: place robot at origin with H5 head at
            # probe frame, read its cam pose to derive head_offset and
            # cam_yaw_offset, then subtract both from the colmap-derived cam
            # anchor to get the BASE anchor the sampler uses.
            h5_path_origin = os.path.join(args.h5_demo_dir, f"{demo}.h5")
            if not os.path.isfile(h5_path_origin):
                print(f"  [SKIP] {demo}: no h5 at {h5_path_origin}")
                continue
            h5_local_start = int(ss[0]) - int(ss[2])
            with h5py.File(h5_path_origin, "r") as hf:
                dsets_origin = {
                    "left_arm":  hf['obs']['left_arm_joints'][...],
                    "right_arm": hf['obs']['right_arm_joints'][...],
                    "left_grip": hf['obs']['left_gripper_joint'][...],
                    "head_joints": hf['obs']['head_joints'][...],
                    "torso":     hf['obs']['torso'][...],
                }
            if h5_local_start >= len(dsets_origin["head_joints"]):
                print(f"  [SKIP] {demo}: h5 frames < local_start")
                continue
            joints_origin = parse_h5_from_dsets(dsets_origin, h5_local_start)
            # Place at world origin, H5 head
            set_robot_pos([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
            sim_step()
            set_named_joints(robot, joint_names, get_jpos, set_jpos, sim_step,
                             joints_origin, settle=3)
            sim_step(); sim_render()
            p_x0, q_x0 = robot.links["xtion_rgb_optical_frame"].get_position_orientation()
            R_x0 = Rotation.from_quat(np.asarray(q_x0)).as_matrix()
            R_cam0_usd = R_x0 @ np.diag([1.0, -1.0, -1.0])
            q_cam0 = Rotation.from_matrix(R_cam0_usd).as_quat()
            cam_p0 = np.asarray(p_x0, dtype=np.float64)
            cam_q0 = np.asarray(q_cam0, dtype=np.float64)
            if cam_off is not None:
                cam_p0, cam_q0 = apply_cam_offset(cam_p0, cam_q0, *cam_off)
            fwd0 = Rotation.from_quat(cam_q0).as_matrix() @ np.array([0.0, 0.0, -1.0])
            cam_yaw_offset = float(np.arctan2(fwd0[1], fwd0[0]))
            hx_robot, hy_robot = float(cam_p0[0]), float(cam_p0[1])

            # Now adjust the colmap-derived cam anchor into a BASE anchor.
            ayaw_cam = float(cam_anchor["yaw"])
            base_yaw = ayaw_cam - cam_yaw_offset
            c, s = np.cos(base_yaw), np.sin(base_yaw)
            anchor = {
                "x": float(cam_anchor["x"]) - (hx_robot * c - hy_robot * s),
                "y": float(cam_anchor["y"]) - (hx_robot * s + hy_robot * c),
                "yaw": base_yaw,
            }

            h5_path = os.path.join(args.h5_demo_dir, f"{demo}.h5")
            if not os.path.isfile(h5_path):
                print(f"  [SKIP] {demo}: no h5 at {h5_path}")
                continue
            h5_local_start = int(ss[0]) - int(ss[2])  # same convention as sampler
            with h5py.File(h5_path, "r") as hf:
                dsets = {
                    "left_arm":  hf['obs']['left_arm_joints'][...],
                    "right_arm": hf['obs']['right_arm_joints'][...],
                    "left_grip": hf['obs']['left_gripper_joint'][...],
                    "head_joints": hf['obs']['head_joints'][...],
                    "torso":     hf['obs']['torso'][...],
                }
            if h5_local_start >= len(dsets["head_joints"]):
                print(f"  [SKIP] {demo}: h5 has fewer frames than local start {h5_local_start}")
                continue
            joints = parse_h5_from_dsets(dsets, h5_local_start)

            # place robot at anchor
            ayaw = float(anchor["yaw"])
            reset_quat = [0.0, 0.0, float(np.sin(ayaw / 2)), float(np.cos(ayaw / 2))]
            set_robot_pos([float(anchor["x"]), float(anchor["y"]), 0.0], reset_quat)
            sim_step()
            set_named_joints(robot, joint_names, get_jpos, set_jpos, sim_step,
                             joints, settle=3)
            sim_step(); sim_render()
            # derive cam from xtion link → apply cam_offset → set cam pose
            p_x, q_x = robot.links["xtion_rgb_optical_frame"].get_position_orientation()
            # xtion_pose_to_cam_pose (inline here)
            R_x = Rotation.from_quat(np.asarray(q_x)).as_matrix()
            R_cam_usd = R_x @ np.diag([1.0, -1.0, -1.0])
            q_cam_usd = Rotation.from_matrix(R_cam_usd).as_quat()
            cam_pos = np.asarray(p_x, dtype=np.float64)
            cam_quat = np.asarray(q_cam_usd, dtype=np.float64)
            if cam_off is not None:
                cam_pos, cam_quat = apply_cam_offset(cam_pos, cam_quat, *cam_off)
            set_cam_pose(cam_pos.tolist(), cam_quat.tolist())
            sim_step(); sim_step(); sim_render()
            pC_sim, qC_sim = get_cam_pose()
            pC_sim = np.asarray(pC_sim, dtype=np.float64)
            qC_sim = np.asarray(qC_sim, dtype=np.float64)

            R_cw_sim_usd = Rotation.from_quat(qC_sim).as_matrix()
            R_cw_col_opt = scene_c2w[:3, :3]

            # candidate R_S2C = R_cw_col_opt @ FLIP @ R_cw_sim_usd^T
            R_cand = R_cw_col_opt @ FLIP @ R_cw_sim_usd.T
            det = float(np.linalg.det(R_cand))
            if abs(det - 1.0) > 0.02:
                print(f"  [SKIP] {demo}: candidate R det={det:.4f}")
                continue

            # Compare to old to get per-demo rotation residual
            R_old_estimate = R_OLD @ R_cw_sim_usd @ FLIP
            R_err = R_old_estimate @ R_cw_col_opt.T  # should be identity if SIM3 exact
            err_deg = float(np.degrees(
                np.linalg.norm(Rotation.from_matrix(R_err).as_rotvec())
            ))
            candidates.append(R_cand)
            demo_rows.append({"demo": demo, "first_frame": first_frame,
                              "residual_old_deg": err_deg})
            print(f"  [OK]  {demo} f={first_frame}: old R residual = {err_deg:.3f} deg")

    if not candidates:
        print("[FAIL] no candidates collected")
        return

    R_mean = chordal_average(candidates)
    # Per-demo residual under new R
    new_residuals = []
    for i, R_cand in enumerate(candidates):
        dR = R_mean @ R_cand.T
        new_residuals.append(float(np.degrees(
            np.linalg.norm(Rotation.from_matrix(dR).as_rotvec())
        )))
        demo_rows[i]["residual_new_deg"] = new_residuals[i]

    print(f"\n[SUMMARY] old residual: median={np.median([r['residual_old_deg'] for r in demo_rows]):.3f} "
          f"max={np.max([r['residual_old_deg'] for r in demo_rows]):.3f} deg")
    print(f"[SUMMARY] new residual: median={np.median(new_residuals):.3f} "
          f"max={np.max(new_residuals):.3f} deg  (across {len(candidates)} demos)")
    print(f"\n=== FITTED R_SIM_TO_COLMAP ===")
    for row in R_mean:
        print(f"  [{row[0]:+.8f}, {row[1]:+.8f}, {row[2]:+.8f}]")

    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump({
                "R_SIM_TO_COLMAP": R_mean.tolist(),
                "n_demos": len(candidates),
                "old_residual_deg_median": float(np.median([r['residual_old_deg'] for r in demo_rows])),
                "new_residual_deg_median": float(np.median(new_residuals)),
                "demo_rows": demo_rows,
            }, f, indent=2)
        print(f"[DONE] {args.out_json}")


if __name__ == "__main__":
    main()
