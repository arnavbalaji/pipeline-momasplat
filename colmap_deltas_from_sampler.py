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
        --sim3_json /path/to/dataset/sim3.json \\
        [--ref_frame_key man_start | first_nav]
"""

import argparse
import json
import os
import shutil

import numpy as np
from scipy.spatial.transform import Rotation

import sim3_io


FLIP = np.diag([1.0, -1.0, -1.0])


def sim_to_colmap_cam(pos_sim, quat_sim_xyzw, delta_scale):
    s3 = sim3_io.get_active()
    pos_colmap = s3.T + delta_scale * s3.R @ np.asarray(pos_sim, dtype=np.float64)
    R_cw_sim_usd = Rotation.from_quat(np.asarray(quat_sim_xyzw, dtype=np.float64)).as_matrix()
    R_cw_colmap_opt = s3.R @ R_cw_sim_usd @ FLIP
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


def postprocess_cam_deltas_to_colmap(
    cam_data,
    base_data,
    frame_to_c2w,
    start_stop,
    delta_scale,
    ref_frame_key="man_start",
):
    """Rewrite per-demo ``cam_deltas`` in ``cam_data`` to COLMAP cam-local OPT
    deltas relative to ``scene_c2w[ref_frame]``.

    Mutates ``cam_data`` in place and returns it. Samples without
    ``cam_pos_local`` in ``base_data`` are dropped (both from ``base_deltas``
    and ``cam_deltas``). Zero base_delta rows are hardcoded to
    ``[0, 0, 0, 0, 0, 0]``.

    Parameters
    ----------
    cam_data : dict
        Parsed ``perturbed_cam_deltas.json`` (per-demo format).
    base_data : dict
        Parsed ``base_delta_ik_perturbed.json``.
    frame_to_c2w : dict[int, np.ndarray]
        ``{frame_idx: c2w(4,4 or 3,4)}``, e.g. from ``build_pose_dict``.
    start_stop : dict
        Parsed ``global_start_end_frames.json``.
    delta_scale : float
        Sim-meters → COLMAP units conversion factor.
    ref_frame_key : {"man_start", "nav_start"}
        ``man_start`` picks ``start_stop[demo][0]``; ``nav_start`` picks ``[2]``.
    """
    for demo_name, demo_cam in cam_data.items():
        demo_base = base_data["demos"].get(demo_name)
        if demo_base is None:
            print(f"[WARN] {demo_name}: missing in base_delta_ik_perturbed.json; skipping")
            continue
        if demo_name not in start_stop:
            print(f"[WARN] {demo_name}: not in start_stop_json; skipping")
            continue
        ss = start_stop[demo_name]
        ref_frame = int(ss[0]) if ref_frame_key == "man_start" else int(ss[2])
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

        lookup = {}
        for s in demo_base.get("samples", []):
            if "cam_pos_local" not in s or "cam_quat_local" not in s:
                continue
            dx = round(float(s["dx"]), 4)
            dy = round(float(s["dy"]), 4)
            dyaw_raw = float(s["yaw"]) - ayaw
            dyaw = round(float(np.arctan2(np.sin(dyaw_raw), np.cos(dyaw_raw))), 4)
            lookup[(dx, dy, dyaw)] = (s["cam_pos_local"], s["cam_quat_local"])
            # ★ ANCHOR-YAW FALLBACK (2026-09-22). bd[3] is the TRUE perturbation -- the sampler has
            # already subtracted self._anchor_yaw_shift from it. This dyaw does NOT, because it is
            # recomputed here from the stored `yaw` field. On the sim captures the derived and the
            # recorded anchor agree and the shift is ~0, so the keys match and nobody noticed. On the
            # real bottle capture the anchor moved 66.75 cm / +52.43 deg, so the key NEVER matches,
            # every novel pose is dropped as "no cam_pos_local", and the compositor silently runs the
            # origin instead. (dx, dy) alone identifies a sample whenever it is unique, which it is
            # for every run that does not draw two poses at the same translation.
            lookup.setdefault(("xy", dx, dy), []).append(
                (s["cam_pos_local"], s["cam_quat_local"]))

        base_deltas = demo_cam.get("base_deltas", [])
        new_cam_deltas = []
        missing = 0
        for bd in base_deltas:
            is_zero = all(abs(v) < 1e-9 for v in bd)
            if is_zero:
                new_cam_deltas.append([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                continue
            key = (round(float(bd[0]), 4), round(float(bd[1]), 4), round(float(bd[3]), 4))
            if key in lookup:
                pos_sim, quat_sim = lookup[key]
            else:
                _xy = lookup.get(("xy", round(float(bd[0]), 4), round(float(bd[1]), 4)), [])
                if len(_xy) != 1:
                    missing += 1
                    new_cam_deltas.append(None)
                    continue
                print(f"[INFO] {demo_name}: dyaw key missed for bd={bd}; matched on (dx, dy) "
                      f"-- the sampler's anchor-yaw shift is not in the stored `yaw` field")
                pos_sim, quat_sim = _xy[0]
            new_cam_deltas.append(
                compute_colmap_delta(pos_sim, quat_sim, R_scene, t_scene, delta_scale)
            )

        keep = [(bd, cd) for bd, cd in zip(base_deltas, new_cam_deltas) if cd is not None]
        if len(keep) != len(base_deltas):
            print(f"[INFO] {demo_name}: dropped {len(base_deltas) - len(keep)} samples with no cam_pos_local")
        demo_cam["base_deltas"] = [bd for bd, _ in keep]
        demo_cam["cam_deltas"] = [cd for _, cd in keep]
        print(f"[INFO] {demo_name}: wrote {len(keep)} colmap-frame cam_deltas "
              f"(ref_frame={ref_frame}, missing={missing})")

    return cam_data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sampler_dir", required=True,
                    help="Dir with base_delta_ik_perturbed.json and perturbed_cam_deltas.json")
    ap.add_argument("--scene_poses", required=True)
    ap.add_argument("--start_stop_json",
                    default="/mnt/efs/man_merged_3viewpoints_processed/global_start_end_frames.json")
    ap.add_argument("--delta_scale", type=float, default=None,
                    help="overrides sim3.scale; default uses the JSON's value")
    ap.add_argument("--sim3_json", required=True,
                    help="path to fitted sim3.json (R, T, scale)")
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

    s3 = sim3_io.set_active(args.sim3_json)
    delta_scale = float(args.delta_scale) if args.delta_scale is not None else s3.scale

    base_data = json.load(open(base_path))
    cam_data = json.load(open(cam_path))
    start_stop = json.load(open(args.start_stop_json))

    sp = np.load(args.scene_poses, allow_pickle=True)
    frame_to_c2w = {int(fi): np.asarray(c2w) for fi, c2w in zip(sp["frame_indices"], sp["camtoworld"])}

    postprocess_cam_deltas_to_colmap(
        cam_data,
        base_data,
        frame_to_c2w,
        start_stop,
        delta_scale=delta_scale,
        ref_frame_key=args.ref_frame_key,
    )

    if args.backup:
        shutil.copy2(cam_path, cam_path + ".sim_backup.json")
    with open(cam_path, "w") as f:
        json.dump(cam_data, f, indent=2)
    print(f"[DONE] wrote colmap-frame cam_deltas -> {cam_path}")


if __name__ == "__main__":
    main()
