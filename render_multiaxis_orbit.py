"""Orbit the camera around the object splat about all 3 axes (yaw/pitch/roll) -> one video.
Usage: python render_multiaxis_orbit.py <ckpt> <data_dir> <out_mp4>
"""
import sys, os, numpy as np, cv2
sys.path.insert(0, "/data-local/arnavb21/pipeline-momasplat")
sys.path.insert(0, "/data-local/arnavb21/object-gsplat/examples")
from processing_utils.object_render_utils import (
    load_runner, get_intrinsics, render_single_pose, orbit_poses,
    compute_look_at_point, get_sorted_parser_poses)

CKPT, DATA, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
N = 60  # frames per axis
runner, cfg = load_runner(CKPT, DATA, os.path.dirname(OUT))
K, H, W = get_intrinsics(runner)
_, c2w = get_sorted_parser_poses(runner)          # (N,4,4)
base = c2w[len(c2w) // 2].astype(np.float64)      # a mid training camera
look_at = compute_look_at_point(c2w)
print(f"[setup] {len(c2w)} cams, look_at={look_at}, base_t={base[:3,3]}", flush=True)

# camera axes (OpenCV c2w: col0=right, col1=down, col2=fwd)
right = base[:3, 0]; down = base[:3, 1]; fwd = base[:3, 2]
AXES = [
    ("yaw / azimuth (left-right)", -down / np.linalg.norm(down)),   # orbit around up
    ("pitch / elevation (top-bottom)", right / np.linalg.norm(right)),  # orbit around right
    ("roll (spin)", fwd / np.linalg.norm(fwd)),                     # orbit around forward
]

frames = []
for label, axis in AXES:
    print(f"[orbit] {label}  axis={np.round(axis,3)}", flush=True)
    for p in orbit_poses(base, N, look_at, axis, full_360=True):
        pose44 = np.eye(4); pose44[:3, :] = p     # orbit_poses returns 3x4 -> make 4x4
        pil = render_single_pose(runner, cfg, K, H, W, pose44, white_bg=True)
        img = np.array(pil)[:, :, ::-1].copy()     # RGB->BGR for cv2
        cv2.rectangle(img, (0, 0), (img.shape[1], 40), (0, 0, 0), -1)
        cv2.putText(img, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        frames.append(img)

h, w = frames[0].shape[:2]
vw = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*"mp4v"), 15, (w, h))
for f in frames:
    vw.write(f)
vw.release()
print(f"[SAVED] {OUT}  ({len(frames)} frames, {os.path.getsize(OUT)//1024} KB)", flush=True)
