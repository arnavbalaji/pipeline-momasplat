"""
Circular trajectory sampler with OmniGibson rendering.

For each demo:
  1. Reads pre-computed object centroid (from compute_centroids.py, auto-invoked)
  2. Loads demo joints from HDF5
  3. Generates a CW+ACW circular sweep around the centroid (single round)
  4. For each step, moves the robot in OmniGibson, captures robot + top-down views
  5.dsds Computes cam deltas from actual OG camera poses
  6. Saves collage GIF and deltas JSON

Optional per-step randomizations:
  --randomize_radius: radial base offset N(0, 1.5cm) clamped ±5cm
  --randomize_torso:  torso offset N(0, 1.5cm) clamped ±5cm

Output:
  {out_dir}/centroids.json                          — from compute_centroids.py
  {out_dir}/circular_traj_deltas.json               — per-demo base_deltas + cam_deltas
  {out_dir}/visualizations/{demo}_centroid_vis.png   — centroid on original RGB
  {out_dir}/visualizations/{demo}_trajectory_collage.gif

Usage (behavior env — server must be running):
    /data/sateesh/miniconda3/bin/conda run -n behavior \\
      python circular_trajectory_sampler.py \\
        --config configs/circular_traj_config.yaml \\
        [--demo_names demo_21] [--num_deltas 30]
"""

import sys
sys.path.insert(0, "/data/sateesh/3D-moma/3dmoma-action-generation")
sys.path.insert(0, "/home/ec2-user/3dmoma-action-generation")

import argparse
import json
import os
import subprocess
import time

import cv2
import h5py
import numpy as np
import yaml
from PIL import Image
from scipy.spatial.transform import Rotation

from og_rpc import OGSession, RemoteObject

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# USD camera frame → optical frame (flip Y and Z)
_USD_TO_OPT = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)


# ---------------------------------------------------------------------------
# Inlined from h5_utils.parse_h5_from_dsets (avoid transitive images_utils import)
# ---------------------------------------------------------------------------

def _parse_h5_joints(h5_path, frame=0):
    """Load one frame's joints from an HDF5 demo file."""
    with h5py.File(h5_path, "r") as hf:
        left_arm  = np.asarray(hf["obs"]["left_arm_joints"][frame],  dtype=np.float32)
        right_arm = np.asarray(hf["obs"]["right_arm_joints"][frame], dtype=np.float32)
        left_grip = np.asarray(hf["obs"]["left_gripper_joint"][frame], dtype=np.float32)
        torso_joint = float(np.asarray(hf["obs"]["torso"][frame], dtype=np.float32))

        if "head_joints" in hf["obs"]:
            head_1 = float(np.asarray(hf["obs"]["head_joints"][frame][0], dtype=np.float32))
            head_2 = float(np.asarray(hf["obs"]["head_joints"][frame][1], dtype=np.float32))
        else:
            head_1, head_2 = 0.0023, -0.727

    if left_grip[0] < 0.0064:
        left_grip[0] = 0.002
    if left_grip[1] < 0.0064:
        left_grip[1] = 0.002

    joints = {
        "head_1_joint":                    head_1,
        "head_2_joint":                    head_2,
        "torso_lift_joint":                torso_joint,
        "gripper_left_left_finger_joint":  float(left_grip[0]),
        "gripper_left_right_finger_joint": float(left_grip[1]),
    }
    left_keys = [f"arm_left_{i}_joint" for i in range(1, 8)]
    right_keys = [f"arm_right_{i}_joint" for i in range(1, 8)]
    for i, k in enumerate(left_keys):
        joints[k] = float(left_arm[i])
    for i, k in enumerate(right_keys):
        joints[k] = float(right_arm[i])
    return joints


# ---------------------------------------------------------------------------
# Observation helpers (from tiago_topdown_rpc_client.py)
# ---------------------------------------------------------------------------

def _get_obs_dict(obs_info):
    return obs_info[0] if isinstance(obs_info, (list, tuple)) else obs_info

def _get_rgb(obs):
    return np.array(obs["rgb"], dtype=np.uint8)[:, :, :3]


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class CircularTrajectorySampler:
    """OG-integrated circular trajectory sampler."""

    def __init__(self, config, config_path=None):
        if isinstance(config, str):
            config_path = config
            with open(config) as f:
                config = yaml.safe_load(f)
        self.config = config
        self.config_path = config_path

        # Defaults
        config.setdefault("num_deltas", 100)
        config.setdefault("max_angle_deg", 30)
        config.setdefault("demo_names", [])
        config.setdefault("og_host", "127.0.0.1")
        config.setdefault("og_port", 5558)
        config.setdefault("connect_retry_interval", 5.0)
        config.setdefault("randomize_radius", False)
        config.setdefault("radius_noise_std", 0.015)
        config.setdefault("radius_noise_clamp", 0.05)
        config.setdefault("randomize_torso", False)
        config.setdefault("torso_noise_std", 0.015)
        config.setdefault("torso_noise_clamp", 0.05)
        config.setdefault("cam_extrinsics_json", None)
        config.setdefault("cam_offset_json", None)

        # Load start/stop
        with open(config["start_stop_json"]) as f:
            self.start_stop = json.load(f)

    # ------------------------------------------------------------------
    # Centroid computation (subprocess in gsplat_wg)
    # ------------------------------------------------------------------

    def _compute_centroids(self):
        """Invoke compute_centroids.py in gsplat_wg env, return centroids dict."""
        centroids_path = os.path.join(self.config["out_dir"], "centroids.json")

        if os.path.exists(centroids_path) and not self.config.get("recompute_centroids", False):
            print(f"[INFO] Using existing centroids: {centroids_path}", flush=True)
        else:
            demo_arg = ""
            if self.config.get("demo_names"):
                demo_arg = " --demo_names " + " ".join(self.config["demo_names"])

            gsplat_gpu = self.config.get("gsplat_cuda_device", "2")
            conda_bin = self.config.get("conda_bin", "/home/ec2-user/miniconda3/bin/conda")
            gsplat_env = self.config.get("gsplat_env", "gsplat_wg_og")
            cuda_home = self.config.get("cuda_home", "/usr/local/cuda")
            cmd = (
                f"CUDA_HOME={cuda_home} "
                f"PATH={cuda_home}/bin:$PATH "
                f"CUDA_VISIBLE_DEVICES={gsplat_gpu} "
                f"{conda_bin} run --no-capture-output -n {gsplat_env} "
                f"python compute_centroids.py "
                f"--config {self.config_path} "
                f"--out_dir {self.config['out_dir']}"
                f"{demo_arg}"
            )
            print(f"[INFO] Running compute_centroids.py in {gsplat_env} env...", flush=True)
            print(f"  Command: {cmd}", flush=True)

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            result = subprocess.run(cmd, shell=True, cwd=SCRIPT_DIR, env=env)
            if result.returncode != 0:
                raise RuntimeError(f"compute_centroids.py failed with code {result.returncode}")

        with open(centroids_path) as f:
            return json.load(f)

    # ------------------------------------------------------------------
    # OG connection
    # ------------------------------------------------------------------

    def _connect_og(self):
        """Connect to OmniGibson RPC server with retry."""
        host = self.config["og_host"]
        port = self.config["og_port"]
        retry = self.config["connect_retry_interval"]

        print(f"[INFO] Connecting to OG server at {host}:{port}...", flush=True)
        while True:
            try:
                sess = OGSession(host, port)
                print("[INFO] Connected to OG server.", flush=True)
                return sess
            except ConnectionRefusedError:
                if retry <= 0:
                    raise
                print(f"  Connection refused — retrying in {retry:.0f}s...", flush=True)
                time.sleep(retry)

    # ------------------------------------------------------------------
    # OG scene setup per demo
    # ------------------------------------------------------------------

    def _setup_og_demo(self, sess, joints, centroid_sim):
        """Set up OG scene for one demo. Returns helpers dict."""
        import torch as th

        og    = sess.og
        robot = sess.robot
        cam   = sess.cam

        # Set joints
        print("  Setting joints...", flush=True)
        sess._rpc({"cmd": "set_joints", "joints": joints})

        # Optionally apply camera extrinsics
        if self.config.get("cam_extrinsics_json"):
            with open(self.config["cam_extrinsics_json"]) as f:
                cam_ext = json.load(f)
            cam.set_position_orientation(cam_ext[:3])
            print(f"  Applied cam_extrinsics position: {cam_ext[:3]}", flush=True)

        # Optionally apply camera offset
        if self.config.get("cam_offset_json"):
            from cam_utils import load_cam_offset, apply_cam_offset
            R_off, t_off = load_cam_offset(self.config["cam_offset_json"])
            cam_pos, cam_quat = cam.get_position_orientation()
            cam_pos  = np.array(cam_pos, dtype=np.float64)
            cam_quat = np.array(cam_quat, dtype=np.float64)
            cam_pos, cam_quat = apply_cam_offset(cam_pos, cam_quat, R_off, t_off)
            cam.set_position_orientation(cam_pos.tolist(), cam_quat.tolist())
            print("  Applied cam_offset", flush=True)

        # Get camera pose and compute yaw offset
        _p, _q = cam.get_position_orientation()
        _p = np.array(_p, dtype=np.float64)
        _q = np.array(_q, dtype=np.float64)
        _R_cam = Rotation.from_quat(_q).as_matrix()
        _cam_fwd = _R_cam @ np.array([0.0, 0.0, -1.0])
        _cam_yaw = float(np.arctan2(_cam_fwd[1], _cam_fwd[0]))
        _base_quat = np.array(robot.get_position_orientation()[1], dtype=np.float64)
        _base_yaw = float(Rotation.from_quat(_base_quat).as_euler("xyz")[2])
        cam_yaw_offset = _cam_yaw - _base_yaw
        print(f"  cam_yaw={np.degrees(_cam_yaw):.1f}°, base_yaw={np.degrees(_base_yaw):.1f}°, "
              f"offset={np.degrees(cam_yaw_offset):.1f}°", flush=True)

        # Position breakfast table near centroid
        table = RemoteObject(sess, "table")
        cx_sim, cy_sim, cz_sim = float(centroid_sim[0]), float(centroid_sim[1]), float(centroid_sim[2])
        table_cx = cx_sim + 0.25
        table_cy = cy_sim + 0.45
        table_cz = cz_sim - 0.3
        table.set_position_orientation(
            th.tensor([table_cx, table_cy, table_cz], dtype=th.float32),
            th.tensor([0.0, 0.0, 0.5, 0.866], dtype=th.float32),
        )
        print(f"  Table at [{table_cx:.3f}, {table_cy:.3f}, {table_cz:.3f}]", flush=True)

        # Create top-down camera
        print("  Creating top-down camera...", flush=True)
        sess._rpc({
            "cmd": "create_top_camera",
            "pos": [0.5, 0.0, 3.0],
            "quat": [0.0, 0.0, 0.0, 1.0],
            "modalities": ["rgb", "depth_linear"],
        })
        top_cam = RemoteObject(sess, "top_cam")

        # Settle physics
        sim_step   = og.sim.step
        sim_render = og.sim.render
        set_robot_pos = robot.set_position_orientation

        print("  Settling physics...", flush=True)
        for _ in range(10):
            sim_step()
        # Re-pin table
        table.set_position_orientation(
            th.tensor([table_cx, table_cy, table_cz], dtype=th.float32),
            th.tensor([0.0, 0.0, 0.5, 0.866], dtype=th.float32),
        )
        sim_step()
        sim_render()

        # Get original torso value
        original_torso = joints["torso_lift_joint"]

        return {
            "sim_step": sim_step,
            "sim_render": sim_render,
            "set_robot_pos": set_robot_pos,
            "cam": cam,
            "top_cam": top_cam,
            "table": table,
            "table_pos": [table_cx, table_cy, table_cz],
            "cam_yaw_offset": cam_yaw_offset,
            "original_torso": original_torso,
        }

    # ------------------------------------------------------------------
    # Trajectory generation
    # ------------------------------------------------------------------

    def _generate_trajectory_poses(self, centroid_sim, cam_yaw_offset, original_torso):
        """Generate circular trajectory poses in sim world. Single round.

        For each angular step generates 4 poses:
          1. Base pose
          2. Lateral shift only (±5 cm perpendicular to heading)
          3. Orientation change only (±5 deg yaw)
          4. Both lateral shift and orientation change

        Angular steps use quadratic spacing (denser near base position).

        Returns list of (pos_3, quat_4, torso_value, base_delta_4).
        """
        cx_sim, cy_sim = float(centroid_sim[0]), float(centroid_sim[1])
        radius = np.sqrt(cx_sim ** 2 + cy_sim ** 2)
        start_angle = np.arctan2(-cy_sim, -cx_sim)
        origin_yaw = np.arctan2(cy_sim, cx_sim)

        max_angle = np.radians(self.config["max_angle_deg"])
        num_deltas = self.config["num_deltas"]

        # Number of unique angular steps per direction (each will expand to 4 poses)
        num_steps = max(2, (num_deltas + 3) // 4)

        # Quadratic spacing: denser near base (angle=0), sparser near max_angle
        t = np.linspace(0, 1, num_steps)
        nonuniform = t ** 2  # t^2 gives smaller gaps near t=0

        cw_angles = -nonuniform * max_angle
        cw_angles_full = np.concatenate([cw_angles, cw_angles[-2::-1]])
        acw_angles = nonuniform * max_angle
        acw_angles_full = np.concatenate([acw_angles, acw_angles[-2::-1]])
        all_angles = np.concatenate([cw_angles_full, acw_angles_full[1:]])

        print(f"    Centroid sim: [{cx_sim:.4f}, {cy_sim:.4f}], radius={radius:.4f}, "
              f"{len(all_angles)} angular steps -> {len(all_angles)*4} total poses", flush=True)

        randomize_radius = self.config["randomize_radius"]
        randomize_torso = self.config["randomize_torso"]
        radius_std = self.config["radius_noise_std"]
        radius_clamp = self.config["radius_noise_clamp"]
        torso_std = self.config["torso_noise_std"]
        torso_clamp = self.config["torso_noise_clamp"]

        lateral_range = 0.05         # ±5 cm
        orient_range = np.radians(5.0)  # ±5 deg

        poses = []
        for delta_angle in all_angles:
            angle = start_angle + delta_angle

            # Radius randomization: radial offset
            r = radius
            if randomize_radius:
                noise = np.clip(np.random.normal(0, radius_std), -radius_clamp, radius_clamp)
                r = radius + noise

            bx_sim = cx_sim + r * np.cos(angle)
            by_sim = cy_sim + r * np.sin(angle)
            yaw = np.arctan2(cy_sim - by_sim, cx_sim - bx_sim) - cam_yaw_offset

            # Torso randomization
            torso = original_torso
            dtorso = 0.0
            if randomize_torso:
                dtorso = np.clip(np.random.normal(0, torso_std), -torso_clamp, torso_clamp)
                torso = original_torso + dtorso

            # Base delta reference values
            dyaw_from_origin = yaw - (origin_yaw - cam_yaw_offset)

            # Lateral direction perpendicular to robot heading (robot's left)
            lat_x = -np.sin(yaw)
            lat_y = np.cos(yaw)

            # Sample perturbations once; reuse across variants 2, 3, 4
            dy_lat = np.random.uniform(-lateral_range, lateral_range)
            dyaw_orient = np.random.uniform(-orient_range, orient_range)

            # --- Variant 1: base pose ---
            pos1 = [float(bx_sim), float(by_sim), 0.0]
            quat1 = [0.0, 0.0, float(np.sin(yaw / 2)), float(np.cos(yaw / 2))]
            bd1 = [round(float(bx_sim), 6), round(float(by_sim), 6),
                   round(float(dtorso), 4), round(float(dyaw_from_origin), 6)]
            poses.append((pos1, quat1, torso, bd1))

            # --- Variant 2: lateral shift only ---
            bx_lr = bx_sim + lat_x * dy_lat
            by_lr = by_sim + lat_y * dy_lat
            pos2 = [float(bx_lr), float(by_lr), 0.0]
            bd2 = [round(float(bx_lr), 6), round(float(by_lr), 6),
                   round(float(dtorso), 4), round(float(dyaw_from_origin), 6)]
            poses.append((pos2, quat1, torso, bd2))

            # --- Variant 3: orientation change only ---
            yaw3 = yaw + dyaw_orient
            quat3 = [0.0, 0.0, float(np.sin(yaw3 / 2)), float(np.cos(yaw3 / 2))]
            dyaw3 = yaw3 - (origin_yaw - cam_yaw_offset)
            bd3 = [round(float(bx_sim), 6), round(float(by_sim), 6),
                   round(float(dtorso), 4), round(float(dyaw3), 6)]
            poses.append((pos1, quat3, torso, bd3))

            # --- Variant 4: both lateral shift and orientation change ---
            bd4 = [round(float(bx_lr), 6), round(float(by_lr), 6),
                   round(float(dtorso), 4), round(float(dyaw3), 6)]
            poses.append((pos2, quat3, torso, bd4))

        print(f"    Generated {len(poses)} trajectory poses", flush=True)
        return poses

    # ------------------------------------------------------------------
    # OG rendering loop
    # ------------------------------------------------------------------

    def _render_trajectory(self, sess, poses, helpers, demo_name):
        """Render trajectory in OG, compute cam deltas from actual poses.

        Returns (base_deltas, cam_deltas, video_frames).
        """
        import torch as th

        sim_step = helpers["sim_step"]
        sim_render = helpers["sim_render"]
        set_robot_pos = helpers["set_robot_pos"]
        cam = helpers["cam"]
        top_cam = helpers["top_cam"]
        table = helpers["table"]
        table_pos = helpers["table_pos"]

        base_deltas = []
        cam_deltas = []
        video_frames = []

        origin_cam_pos = None
        origin_cam_quat = None

        for i, (pos, quat, torso, base_delta) in enumerate(poses):
            # Set torso
            sess._rpc({"cmd": "set_joints", "joints": {"torso_lift_joint": torso}})

            # Move robot
            set_robot_pos(pos, quat)

            # Settle physics
            for _ in range(5):
                sim_step()
            # Re-pin table
            table.set_position_orientation(
                th.tensor(table_pos, dtype=th.float32),
                th.tensor([0.0, 0.0, 0.5, 0.866], dtype=th.float32),
            )
            sim_render()

            # Get actual camera pose
            pC, qC = cam.get_position_orientation()
            pC = np.array(pC, dtype=np.float64)
            qC = np.array(qC, dtype=np.float64)

            # Store origin on first pose
            if origin_cam_pos is None:
                origin_cam_pos = pC.copy()
                origin_cam_quat = qC.copy()

            # Compute cam delta from actual poses (optical frame)
            R_origin = Rotation.from_quat(origin_cam_quat)
            cam_delta_local = R_origin.as_matrix().T @ (pC - origin_cam_pos)
            cam_delta_opt = _USD_TO_OPT @ cam_delta_local

            R_cur = Rotation.from_quat(qC)
            R_delta = R_origin.inv() * R_cur
            R_delta_opt = _USD_TO_OPT @ R_delta.as_matrix() @ _USD_TO_OPT.T
            euler_opt = Rotation.from_matrix(R_delta_opt).as_euler("xyz", degrees=True)

            cam_delta = (
                [round(float(v), 6) for v in cam_delta_opt]
                + [round(float(v), 6) for v in euler_opt]
            )

            base_deltas.append(base_delta)
            cam_deltas.append(cam_delta)

            # Capture observations
            r_obs = _get_obs_dict(cam.get_obs())
            t_obs = _get_obs_dict(top_cam.get_obs())
            robot_rgb = _get_rgb(r_obs)
            top_rgb = _get_rgb(t_obs)
            video_frames.append((robot_rgb, top_rgb))

            if i % 10 == 0 or i == len(poses) - 1:
                print(f"    Pose {i:3d}/{len(poses)-1}: "
                      f"pos=[{pos[0]:.3f}, {pos[1]:.3f}], torso={torso:.3f}", flush=True)

        return base_deltas, cam_deltas, video_frames

    # ------------------------------------------------------------------
    # Collage GIF
    # ------------------------------------------------------------------

    def _save_collage_gif(self, video_frames, demo_name):
        """Save side-by-side robot + topdown collage as animated GIF (full + low-res)."""
        gif_frames = []
        lowres_frames = []
        for robot_rgb, top_rgb in video_frames:
            r_img = Image.fromarray(robot_rgb)
            t_img = Image.fromarray(top_rgb)
            hw, hh = r_img.width // 2, r_img.height // 2
            collage = Image.new("RGB", (hw * 2, hh))
            collage.paste(r_img.resize((hw, hh), Image.LANCZOS), (0, 0))
            collage.paste(t_img.resize((hw, hh), Image.LANCZOS), (hw, 0))
            gif_frames.append(collage.quantize(colors=256, method=Image.Quantize.MEDIANCUT))
            # Low-res version (320px wide)
            lowres = collage.resize((320, int(320 * hh / (hw * 2))), Image.LANCZOS)
            lowres_frames.append(lowres.quantize(colors=64, method=Image.Quantize.MEDIANCUT))

        vis_dir = os.path.join(self.config["out_dir"], "visualizations")
        os.makedirs(vis_dir, exist_ok=True)
        gif_path = os.path.join(vis_dir, f"{demo_name}_trajectory_collage.gif")
        gif_frames[0].save(
            gif_path, save_all=True, append_images=gif_frames[1:],
            duration=200, loop=0,
        )
        print(f"    Saved collage GIF ({len(gif_frames)} frames): {gif_path}", flush=True)

        lowres_path = os.path.join(vis_dir, f"{demo_name}_trajectory_lowres.gif")
        lowres_frames[0].save(
            lowres_path, save_all=True, append_images=lowres_frames[1:],
            duration=150, loop=0,
        )
        print(f"    Saved low-res GIF: {lowres_path}", flush=True)

    # ------------------------------------------------------------------
    # Per-demo processing
    # ------------------------------------------------------------------

    def process_demo(self, demo_name, sess, centroids):
        """Process one demo: set up OG, generate trajectory, render, save.

        Returns dict with centroid_world, base_deltas, cam_deltas, or None.
        """
        if demo_name not in centroids:
            print(f"  [SKIP] {demo_name}: no centroid computed", flush=True)
            return None

        centroid_info = centroids[demo_name]
        centroid_sim = np.array(centroid_info["centroid_sim"])

        # Load demo joints
        h5_path = os.path.join(self.config["h5_demo_dir"], f"{demo_name}.h5")
        if not os.path.exists(h5_path):
            print(f"  [SKIP] {demo_name}: H5 file not found: {h5_path}", flush=True)
            return None
        joints = _parse_h5_joints(h5_path, frame=0)

        # Set up OG scene
        helpers = self._setup_og_demo(sess, joints, centroid_sim)

        # Generate trajectory poses
        poses = self._generate_trajectory_poses(
            centroid_sim, helpers["cam_yaw_offset"], helpers["original_torso"],
        )

        # Render trajectory
        base_deltas, cam_deltas, video_frames = self._render_trajectory(
            sess, poses, helpers, demo_name,
        )

        # Sort cam deltas by ascending distance of base position from origin
        if base_deltas:
            pairs = sorted(zip(base_deltas, cam_deltas),
                           key=lambda p: p[0][0] ** 2 + p[0][1] ** 2)
            base_deltas, cam_deltas = map(list, zip(*pairs))

        # Save collage GIF
        self._save_collage_gif(video_frames, demo_name)

        return {
            "centroid_world": centroid_info["centroid_world"],
            "centroid_sim": centroid_info["centroid_sim"],
            "base_deltas": base_deltas,
            "cam_deltas": cam_deltas,
        }

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run(self):
        """Run the sampler: compute centroids, connect to OG, process demos."""
        # Step 1: Compute centroids (subprocess in gsplat_wg)
        centroids = self._compute_centroids()
        print(f"[INFO] Loaded centroids for {len(centroids)} demos", flush=True)

        # Step 2: Determine demos to process
        demo_names = self.config["demo_names"]
        if not demo_names:
            # Process demos that have both centroids and H5 files
            h5_dir = self.config["h5_demo_dir"]
            all_demos = sorted(self.start_stop.keys(),
                               key=lambda k: self.start_stop[k][0])
            demo_names = [d for d in all_demos
                          if d in centroids
                          and os.path.exists(os.path.join(h5_dir, f"{d}.h5"))]
        print(f"[INFO] Will process {len(demo_names)} demos: {demo_names}", flush=True)

        # Step 3: Connect to OG
        sess = self._connect_og()

        # Load existing results for resume
        os.makedirs(self.config["out_dir"], exist_ok=True)
        out_path = os.path.join(self.config["out_dir"], "circular_cam_deltas_v4.json")
        if os.path.exists(out_path):
            with open(out_path) as f:
                results = json.load(f)
            print(f"[INFO] Loaded existing results for {len(results)} demos from {out_path}", flush=True)
        else:
            results = {}

        # Skip already-completed demos
        remaining = [d for d in demo_names if d not in results]
        if remaining:
            print(f"[INFO] Resuming: {len(demo_names) - len(remaining)} done, {len(remaining)} remaining", flush=True)
        else:
            print(f"[INFO] All {len(demo_names)} demos already completed.", flush=True)
            return results

        try:
            for idx, demo_name in enumerate(remaining):
                if demo_name not in self.start_stop:
                    print(f"[WARN] {demo_name} not in start_stop_json, skipping", flush=True)
                    continue

                print(f"\n[INFO] Processing {demo_name} ({idx+1}/{len(remaining)})...",
                      flush=True)

                result = self.process_demo(demo_name, sess, centroids)
                if result is not None:
                    results[demo_name] = result

                    # Save after each demo
                    with open(out_path, "w") as f:
                        json.dump(results, f, indent=2)
                    print(f"  [SAVE] Wrote {len(results)} demos to {out_path}", flush=True)

                # Reset OG between demos (except after last)
                if idx < len(remaining) - 1:
                    print(f"  Resetting OG for next demo...", flush=True)
                    sess._rpc({"cmd": "reinit"})
        finally:
            sess.close()
            print("[INFO] OG session closed.", flush=True)

        print(f"\n[DONE] Saved results for {len(results)} demos to {out_path}", flush=True)

        # Also save to /mnt/efs if available
        efs_dir = "/mnt/efs"
        if os.path.isdir(efs_dir):
            efs_path = os.path.join(efs_dir, "circular_cam_deltas_v4.json")
            with open(efs_path, "w") as f:
                json.dump(results, f, indent=2)
            print(f"[DONE] Also saved to {efs_path}", flush=True)

        return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Circular trajectory sampler with OmniGibson rendering"
    )
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--demo_names", nargs="+", default=None)
    parser.add_argument("--num_deltas", type=int, default=None)
    parser.add_argument("--max_angle_deg", type=float, default=None)
    parser.add_argument("--og_host", default=None)
    parser.add_argument("--og_port", type=int, default=None)
    parser.add_argument("--h5_demo_dir", default=None)
    parser.add_argument("--randomize_radius", action="store_true", default=None)
    parser.add_argument("--randomize_torso", action="store_true", default=None)
    parser.add_argument("--cam_extrinsics_json", default=None)
    parser.add_argument("--cam_offset_json", default=None)

    cli = parser.parse_args()

    with open(cli.config) as f:
        config = yaml.safe_load(f)

    # CLI overrides
    override_keys = [
        "out_dir", "demo_names", "num_deltas", "max_angle_deg",
        "og_host", "og_port", "h5_demo_dir",
        "randomize_radius", "randomize_torso",
        "cam_extrinsics_json", "cam_offset_json",
    ]
    for key in override_keys:
        val = getattr(cli, key)
        if val is not None:
            config[key] = val

    sampler = CircularTrajectorySampler(config, config_path=os.path.abspath(cli.config))
    sampler.run()


if __name__ == "__main__":
    main()
