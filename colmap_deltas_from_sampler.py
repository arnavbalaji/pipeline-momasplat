"""Post-processor: rewrite a sampler's perturbed_cam_deltas.json so that
its cam_deltas are in the COLMAP cam-local OPT frame relative to
scene_c2w[ref_frame], instead of the sampler's sim cam-local OPT frame.

This lets the renderer apply them via the existing
``apply_cam_delta(scene_c2w, delta)`` path — but now the reconstructed
cam pose equals ``SIM3(sampler_cam_sim)``, which sidesteps the
per-demo SIM3 residual that breaks raw sim-frame cam_deltas.

Translation units remain metric (meters) so the renderer's
``delta * delta_scale`` multiplier keeps working.

Usage:
    python colmap_deltas_from_sampler.py \\
        --sampler_dir /path/to/sampler_output \\
        --scene_poses /path/to/scene_poses_interpolated.npz \\
        [--ref_frame_key man_start | first_nav]
"""

import argparse
import json
import os
import shutil

import numpy as np
from scipy.spatial.transform import Rotation


# Fixed SIM3 (legacy demo-21 calibration; same constants as compute_centroids.py)
R_SIM_TO_COLMAP = np.array([
    [ 0.25604732,  0.96658476,  0.02269505],
    [ 0.29472547, -0.05537003, -0.95386098],
    [-0.92080067,  0.25098735, -0.29913949],
])
T_SIM_TO_COLMAP = np.array([-2.78813192, 6.52689016, 8.35212658])
FLIP = np.diag([1.0, -1.0, -1.0])


def sim_to_colmap_cam(pos_sim, quat_sim_xyzw, delta_scale):
    pos_colmap = T_SIM_TO_COLMAP + delta_scale * R_SIM_TO_COLMAP @ np.asarray(pos_sim, dtype=np.float64)
    R_cw_sim_usd = Rotation.from_quat(np.asarray(quat_sim_xyzw, dtype=np.float64)).as_matrix()
    R_cw_colmap_opt = R_SIM_TO_COLMAP @ R_cw_sim_usd @ FLIP
    return pos_colmap, R_cw_colmap_opt


def compute_colmap_delta(cam_pos_sim, cam_quat_sim, scene_R, scene_t, delta_scale):
    """Return [tx, ty, tz, rx, ry, rz] in meters + degrees, cam-local OPT of scene_c2w."""
    pos_colmap, R_cw_colmap = sim_to_colmap_cam(cam_pos_sim, cam_quat_sim, delta_scale)
    dp_world = pos_colmap - scene_t
    dp_local_colmap = scene_R.T @ dp_world
    dp_local_meters = dp_local_colmap / delta_scale
    R_delta = scene_R.T @ R_cw_colmap
    euler = Rotation.from_matrix(R_delta).as_euler("xyz", degrees=True)
    return [round(float(v), 6) for v in dp_local_meters.tolist() + euler.tolist()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sampler_dir", required=True,
                    help="Dir with base_delta_ik_perturbed.json and perturbed_cam_deltas.json")
    ap.add_argument("--scene_poses", required=True)
    ap.add_argument("--start_stop_json",
                    default="/mnt/efs/man_merged_3viewpoints_processed/global_start_end_frames.json")
    ap.add_argument("--delta_scale", type=float, default=6.934)
    ap.add_argument("--ref_frame_key", choices=["man_start", "nav_start"], default="man_start",
                    help="man_start -> start_stop[0], nav_start -> start_stop[2]")
    ap.add_argument("--backup", action="store_true", default=True,
                    help="Keep a *.sim_backup.json copy of the original perturbed_cam_deltas.json")
    args = ap.parse_args()

    base_path = os.path.join(args.sampler_dir, "base_delta_ik_perturbed.json")
    cam_path = os.path.join(args.sampler_dir, "perturbed_cam_deltas.json")
    if not os.path.isfile(base_path):
        raise SystemExit(f"missing {base_path}")
    if not os.path.isfile(cam_path):
        raise SystemExit(f"missing {cam_path}")

    base_data = json.load(open(base_path))
    cam_data = json.load(open(cam_path))
    start_stop = json.load(open(args.start_stop_json))

    sp = np.load(args.scene_poses, allow_pickle=True)
    frame_to_c2w = {int(fi): np.asarray(c2w) for fi, c2w in zip(sp["frame_indices"], sp["camtoworld"])}

    for demo_name, demo_cam in cam_data.items():
        demo_base = base_data["demos"].get(demo_name)
        if demo_base is None:
            print(f"[WARN] {demo_name}: missing in base_delta_ik_perturbed.json; skipping")
            continue
        if demo_name not in start_stop:
            print(f"[WARN] {demo_name}: not in start_stop_json; skipping")
            continue
        ss = start_stop[demo_name]
        ref_frame = int(ss[0]) if args.ref_frame_key == "man_start" else int(ss[2])
        if ref_frame not in frame_to_c2w:
            print(f"[WARN] {demo_name}: scene_c2w[{ref_frame}] missing; skipping")
            continue
        sc = np.asarray(frame_to_c2w[ref_frame], dtype=np.float64)
        if sc.shape == (3, 4):
            sc = np.vstack([sc, [[0, 0, 0, 1]]])
        R_scene = sc[:3, :3]
        t_scene = sc[:3, 3]

        anchor = demo_base.get("anchor_sim", {}) or demo_cam.get("anchor_sim", {})
        ayaw = float(anchor.get("yaw", 0.0)) if anchor else 0.0

        # Build lookup: rounded (dx, dy, dyaw_wrapped) -> (cam_pos_sim, cam_quat_sim)
        lookup = {}
        for s in demo_base.get("samples", []):
            if "cam_pos_local" not in s or "cam_quat_local" not in s:
                continue
            dx = round(float(s["dx"]), 4)
            dy = round(float(s["dy"]), 4)
            dyaw_raw = float(s["yaw"]) - ayaw
            dyaw = round(float(np.arctan2(np.sin(dyaw_raw), np.cos(dyaw_raw))), 4)
            lookup[(dx, dy, dyaw)] = (s["cam_pos_local"], s["cam_quat_local"])

        # Origin cam (base@anchor, H5 head at probe frame). The sampler stores
        # first_cam_pos_local / first_cam_quat_local captured with base @ origin.
        # Rotate/translate by anchor_sim to get the cam pose at base @ anchor,
        # which is what pC0 is for cam_delta computation.
        origin_pos_base0 = demo_base.get("first_cam_pos_local")
        origin_quat_base0 = demo_base.get("first_cam_quat_local")
        origin_pos = origin_quat = None
        if (origin_pos_base0 is not None and origin_quat_base0 is not None
                and anchor is not None):
            ax = float(anchor.get("x", 0.0))
            ay = float(anchor.get("y", 0.0))
            c, s = np.cos(ayaw), np.sin(ayaw)
            R_yaw = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            p0 = np.asarray(origin_pos_base0, dtype=np.float64)
            origin_pos = (R_yaw @ p0 + np.array([ax, ay, 0.0])).tolist()
            # Quaternion composition: R_yaw * R_first (apply first, then yaw).
            q_yaw = np.array([0.0, 0.0, np.sin(ayaw / 2.0), np.cos(ayaw / 2.0)])
            q_first = np.asarray(origin_quat_base0, dtype=np.float64)
            R_first = Rotation.from_quat(q_first)
            R_combined = Rotation.from_quat(q_yaw) * R_first
            origin_quat = R_combined.as_quat().tolist()

        base_deltas = demo_cam.get("base_deltas", [])
        new_cam_deltas = []
        missing = 0
        for bd in base_deltas:
            is_zero = all(abs(v) < 1e-9 for v in bd)
            if is_zero:
                # Keep zero base → zero cam_delta. The composed zero-delta
                # frame then matches scene_c2w[ref] exactly (what COLMAP
                # reconstructed). Robot pose is rendered by IK at pC_A_sim
                # in OG; any SIM3 residual shows up as robot-vs-scene
                # misalignment, which is the honest signal for calibration.
                new_cam_deltas.append([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                continue
            key = (round(float(bd[0]), 4), round(float(bd[1]), 4), round(float(bd[3]), 4))
            if key not in lookup:
                missing += 1
                new_cam_deltas.append(None)
                continue
            pos_sim, quat_sim = lookup[key]
            new_cam_deltas.append(
                compute_colmap_delta(pos_sim, quat_sim, R_scene, t_scene, args.delta_scale)
            )

        # Drop entries we couldn't convert
        keep = [(bd, cd) for bd, cd in zip(base_deltas, new_cam_deltas) if cd is not None]
        if len(keep) != len(base_deltas):
            print(f"[INFO] {demo_name}: dropped {len(base_deltas) - len(keep)} samples with no cam_pos_local")
        demo_cam["base_deltas"] = [bd for bd, _ in keep]
        demo_cam["cam_deltas"] = [cd for _, cd in keep]
        print(f"[INFO] {demo_name}: wrote {len(keep)} colmap-frame cam_deltas "
              f"(ref_frame={ref_frame}, missing={missing})")

    if args.backup:
        shutil.copy2(cam_path, cam_path + ".sim_backup.json")
    with open(cam_path, "w") as f:
        json.dump(cam_data, f, indent=2)
    print(f"[DONE] wrote colmap-frame cam_deltas -> {cam_path}")


if __name__ == "__main__":
    main()
