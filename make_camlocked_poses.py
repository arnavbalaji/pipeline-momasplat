"""Lock the scene render camera to the robot's actual head camera (arm-offset root fix).

The generated frames composite two layers: the scene/object gsplat, rendered from the COLMAP
camera, and the robot, rendered by OmniGibson from its own `xtion_rgb_optical_frame`. Those two
cameras are derived independently and differ by the Sim3 placement residual (~29 mm sim,
~30 mm real). Parallax turns that into ~90 px on the near gripper but only ~15 px on the far
background -- hence "background fine, arm offset".

This rewrites each covered frame's scene pose to the robot's own camera (FK, then Sim3 into
COLMAP), so both layers use one camera and the mismatch is 0 by construction.

  python make_camlocked_poses.py --root /data-local/arnavb21/ds2_moma \
      --h5_dir /data-local/arnavb21/momasplat_dataset_2
"""
import argparse, json, os, sys
import numpy as np, h5py
sys.path.insert(0, "/data-local/arnavb21/3dmoma-action-generation")   # head_fk
from fit_sim3_umeyama_fk import t_base_camera

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True, help="dataset dir holding sim3.json + scene_colmap/")
ap.add_argument("--h5_dir", required=True)
ap.add_argument("--scene_poses", default=None, help="defaults to the one recorded in sim3.json")
ap.add_argument("--out", default=None)
ap.add_argument("--cam_offset", default=None, help="defaults to the one recorded in sim3.json")
ap.add_argument("--sample", type=int, default=0, help="which generated sample (0 = origin)")
ap.add_argument("--cam_deltas_json", required=True,
                help="generation's perturbed_cam_deltas.json — supplies each demo's anchor_sim")
a = ap.parse_args()

sim3 = json.load(open(f"{a.root}/sim3.json"))
R = np.array(sim3["R_SIM_TO_COLMAP"], float)
T = np.array(sim3["T_SIM_TO_COLMAP"], float)
sc = float(sim3["delta_scale"])
src = a.scene_poses or sim3["scene_poses"]
cam_off = a.cam_offset if a.cam_offset is not None else sim3.get("cam_offset_json")
if cam_off and not os.path.isfile(cam_off):
    cam_off = None                      # sim: no empirical offset, URDF nominal is the truth
out = a.out or f"{a.root}/scene_colmap/scene_poses_CAMLOCKED.npz"

d = dict(np.load(src, allow_pickle=True))
c2w = np.array(d["camtoworld"], float)
fidx = np.array(d["frame_indices"]).astype(int)
where = {int(g): i for i, g in enumerate(fidx)}     # global frame -> row in camtoworld

ss = json.load(open(f"{a.root}/global_start_end_frames.json"))
deltas = json.load(open(a.cam_deltas_json))
moved, n_done, done_demos = [], 0, []
for demo, v in ss.items():
    h5p = f"{a.h5_dir}/{demo}.h5"
    anchor = (deltas.get(demo) or {}).get("anchor_sim")
    if not os.path.isfile(h5p) or anchor is None:
        continue                        # only demos the generation actually places/renders
    ax, ay, ayaw = float(anchor["x"]), float(anchor["y"]), float(anchor["yaw"])
    with h5py.File(h5p, "r") as hf:
        obs = hf["obs"]
        if "base" not in obs or "head_joints" not in obs:
            continue
        base = np.asarray(obs["base"][...], float)
        head = np.asarray(obs["head_joints"][...], float)
        torso = np.asarray(obs["torso"][...], float).reshape(-1) if "torso" in obs \
            else np.zeros(len(base))
    g0 = int(v[3]) - len(base)                     # h5 index 0 lands on this global frame
    # render_pose places the base at anchor ⊕ base_delta (the h5 base pose is already baked
    # into the anchor). For the origin sample the delta is zero.
    bd = (deltas[demo].get("base_deltas") or [[0.0, 0.0, 0.0, 0.0]])[a.sample]
    ca, sa = np.cos(ayaw), np.sin(ayaw)
    wx, wy = ax + ca * float(bd[0]) - sa * float(bd[1]), ay + sa * float(bd[0]) + ca * float(bd[1])
    wyaw = ayaw + float(bd[3]) if len(bd) > 3 else ayaw
    cw, sw = np.cos(wyaw), np.sin(wyaw)
    for g in range(int(v[0]), int(v[1]) + 1):      # manipulation frames: where the robot renders
        row, i = where.get(g), g - g0
        if row is None or not (0 <= i < len(base)):
            continue
        Rb = np.array([[cw, -sw, 0.], [sw, cw, 0.], [0., 0., 1.]])
        # robot camera in sim world (ROS-optical), from FK
        Tb = t_base_camera(head_1=float(head[i, 0]), head_2=float(head[i, 1]),
                           torso=float(torso[i]), cam_offset_json=cam_off)
        Rw = Rb @ Tb[:3, :3]
        tw = Rb @ Tb[:3, 3] + np.array([wx, wy, 0.0])
        # -> COLMAP via Sim3
        M = np.eye(4)
        M[:3, :3] = R @ Rw
        M[:3, 3] = sc * (R @ tw) + T
        moved.append(np.linalg.norm(M[:3, 3] - c2w[row][:3, 3]) / sc)
        c2w[row] = M
        n_done += 1
    done_demos.append(demo)

d["camtoworld"] = c2w
np.savez(out, **d)
mv = np.array(moved) * 1000
print(f"corrected {n_done} frames across {len(done_demos)} demos {done_demos} -> {out}")
print(f"camera moved: median {np.median(mv):.1f} mm | mean {mv.mean():.1f} mm | max {mv.max():.1f} mm")
