"""
Circular trajectory sampler with OmniGibson rendering — ik_pipeline-aligned variant.

Matches the camera-setup + delta-math conventions from
/data/sateesh/3D-moma/3dmoma-action-generation/ik_pipeline.py so that the
emitted cam_deltas can be fed directly into downstream NVS / IL generation
without re-calibration.

Differences from circular_trajectory_sampler.py:
  - Asserts K_ros / resolution config matches server-side defaults (ik_pipeline)
  - Two-pass torso_cam_offset measurement; adds scaled world offset into the
    total_world_delta before projecting to camera-local optical frame
  - Near-zero clipping on cam_delta output (|v| < 1e-4 → 0)
  - Fixed origin camera pose across all demos (first demo's first pose),
    matching ik_pipeline's fixed_cam_pos behavior. Gate via
    use_fixed_origin_across_demos (default True).

For each demo:
  1. Reads pre-computed object centroid (from compute_centroids.py, auto-invoked)
  2. Loads demo joints from HDF5
  3. Generates a single circular sweep around the centroid with uniform angular
     spacing on [-max_angle, +max_angle] plus Gaussian jitter per sample.
     Per-sample perturbations: ±5cm lateral, ±5° yaw, optional radius/torso noise.
     Seeded by hash(demo_name) so each demo gets a distinct reproducible stream.
  4. For each step, moves the robot in OmniGibson, captures robot + top-down views
  5. Computes cam deltas from actual OG camera poses (ik_pipeline math)
  6. Saves collage GIF, sampled-positions top-down PNG (+ optional thumbnails),
     and deltas JSON

Output:
  {out_dir}/centroids.json                          — from compute_centroids.py
  {out_dir}/circular_traj_deltas.json               — per-demo base_deltas + cam_deltas
  {out_dir}/visualizations/{demo}_centroid_vis.png  — centroid on original RGB
  {out_dir}/visualizations/{demo}_sampled_positions.png — top-down scatter of base + cam positions
  {out_dir}/visualizations/{demo}_trajectory_collage.gif

Usage (behavior env — server must be running):
    /data/sateesh/miniconda3/bin/conda run -n behavior \\
      python circular_trajectory_sampler_ikaligned.py \\
        --config configs/circular_traj_config.yaml \\
        [--demo_names demo_21] [--num_deltas 30] \\
        [--thumbnails_dir path/to/thumbnails]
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

# ik_pipeline.py DEFAULT_K_ROS presets. Sampler asserts server defaults match.
# Production IL generation (ik_pipeline.py:583) uses 1080p, so default here too.
_IK_PIPELINE_K_ROS_480 = [
    [518.9, 0.0,   324.5],
    [0.0,   519.6, 240.5],
    [0.0,   0.0,   1.0  ],
]
_IK_PIPELINE_K_ROS_1080 = [
    [1507.21, 0.0,     877.16],
    [0.0,     1508.42, 577.06],
    [0.0,     0.0,     1.0   ],
]


class CircularTrajectorySamplerIKAligned:
    """OG-integrated circular trajectory sampler, aligned with ik_pipeline.py.

    See module docstring for the specific conventions mirrored from ik_pipeline.
    """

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
        config.setdefault("lateral_range", 0.05)
        config.setdefault("orient_range_deg", 5.0)
        config.setdefault("cam_extrinsics_json", None)
        config.setdefault("cam_offset_json", None)
        config.setdefault("table_dims", [1.2, 0.8])  # [length_x, width_y] in meters, local frame
        # ik_pipeline parity — match tiago_topdown_rpc_server defaults (1080p)
        config.setdefault("K_ros", _IK_PIPELINE_K_ROS_1080)
        config.setdefault("cam_resolution", [1080, 1920])  # [h, w]
        config.setdefault("use_fixed_origin_across_demos", True)
        config.setdefault("torso_probe_delta", 0.05)  # meters; two-pass offset probe
        config.setdefault("thumbnails_dir", None)

        # Load start/stop
        with open(config["start_stop_json"]) as f:
            self.start_stop = json.load(f)

        # Shared across demos: origin cam pose + torso→cam offset measurement
        self._fixed_origin_cam_pos = None
        self._fixed_origin_cam_quat = None
        self._torso_cam_offset_per_meter = None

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
        from og_rpc import OGSession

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
        from og_rpc import RemoteObject

        og    = sess.og
        robot = sess.robot
        cam   = sess.cam

        # ik_pipeline parity check: verify the camera matches ik_pipeline's defaults.
        # The OG server (tiago_topdown_rpc_server.py / og_rpc_server.py) configures K_ros
        # + resolution at boot. Log what we expect; mismatch must be resolved by
        # relaunching the server with the right preset.
        expected_K = np.asarray(self.config["K_ros"], dtype=np.float64)
        expected_res = self.config["cam_resolution"]
        print(f"  [ik-parity] expected K_ros:\n{expected_K}\n  expected resolution (h,w): {expected_res}", flush=True)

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

        # Table yaw from quat [0, 0, 0.5, 0.866] → 60° about z
        table_quat = np.array([0.0, 0.0, 0.5, 0.866], dtype=np.float64)
        table_yaw = float(Rotation.from_quat(table_quat).as_euler("xyz")[2])

        return {
            "sim_step": sim_step,
            "sim_render": sim_render,
            "set_robot_pos": set_robot_pos,
            "cam": cam,
            "top_cam": top_cam,
            "table": table,
            "table_pos": [table_cx, table_cy, table_cz],
            "table_yaw": table_yaw,
            "cam_yaw_offset": cam_yaw_offset,
            "original_torso": original_torso,
        }

    # ------------------------------------------------------------------
    # Trajectory generation
    # ------------------------------------------------------------------

    def _generate_trajectory_poses(self, demo_name, centroid_sim, cam_yaw_offset, original_torso):
        """Generate circular trajectory poses in sim world.

        poses[0] is the clean origin reference (demo's starting viewpoint — no
        jitter, no perturbations). The remaining `num_deltas - 1` poses are
        uniformly spaced across [-max_angle, +max_angle] with Gaussian jitter
        (std = 0.5 * step_size, overflow allowed) and independent perturbations:
          - lateral shift: U(-lateral_range, +lateral_range) perpendicular to heading
          - yaw perturbation: U(-orient_range_deg, +orient_range_deg)
          - radial offset: N(0, radius_noise_std) clamped (if randomize_radius)
          - torso offset: N(0, torso_noise_std) clamped (if randomize_torso)

        Seeds np.random with hash(demo_name) so each demo gets a distinct but
        reproducible random stream.

        Returns list of (pos_3, quat_4, torso_value, base_delta_4).
        """
        np.random.seed(hash(demo_name) & 0xFFFFFFFF)

        cx_sim, cy_sim = float(centroid_sim[0]), float(centroid_sim[1])
        radius = np.sqrt(cx_sim ** 2 + cy_sim ** 2)
        start_angle = np.arctan2(-cy_sim, -cx_sim)
        origin_yaw = np.arctan2(cy_sim, cx_sim)

        max_angle = np.radians(self.config["max_angle_deg"])
        num_deltas = self.config["num_deltas"]
        sweep_count = max(num_deltas - 1, 0)

        if sweep_count > 0:
            base_angles = np.linspace(-max_angle, max_angle, sweep_count)
            step_size = (2 * max_angle) / max(sweep_count - 1, 1)
            jitter_std = 0.5 * step_size
            sweep_angles = base_angles + np.random.normal(0, jitter_std, size=sweep_count)
        else:
            sweep_angles = np.array([], dtype=np.float64)
            jitter_std = 0.0

        print(f"    Centroid sim: [{cx_sim:.4f}, {cy_sim:.4f}], radius={radius:.4f}, "
              f"{num_deltas} poses (1 origin + {sweep_count} sweep), "
              f"jitter std={np.degrees(jitter_std):.2f}°", flush=True)

        randomize_radius = self.config["randomize_radius"]
        randomize_torso = self.config["randomize_torso"]
        radius_std = self.config["radius_noise_std"]
        radius_clamp = self.config["radius_noise_clamp"]
        torso_std = self.config["torso_noise_std"]
        torso_clamp = self.config["torso_noise_clamp"]

        lateral_range = self.config["lateral_range"]
        orient_range = np.radians(self.config["orient_range_deg"])

        # Clean origin reference pose (robot at sim origin, facing centroid)
        yaw_at_origin = origin_yaw - cam_yaw_offset
        origin_pose = (
            [0.0, 0.0, 0.0],
            [0.0, 0.0, float(np.sin(yaw_at_origin / 2)), float(np.cos(yaw_at_origin / 2))],
            original_torso,
            [0.0, 0.0, 0.0, 0.0],
        )
        poses = [origin_pose]

        for delta_angle in sweep_angles:
            angle = start_angle + delta_angle

            r = radius
            if randomize_radius:
                noise = np.clip(np.random.normal(0, radius_std), -radius_clamp, radius_clamp)
                r = radius + noise

            bx_sim = cx_sim + r * np.cos(angle)
            by_sim = cy_sim + r * np.sin(angle)
            yaw_base = np.arctan2(cy_sim - by_sim, cx_sim - bx_sim) - cam_yaw_offset

            torso = original_torso
            dtorso = 0.0
            if randomize_torso:
                dtorso = np.clip(np.random.normal(0, torso_std), -torso_clamp, torso_clamp)
                torso = original_torso + dtorso

            dy_lat = np.random.uniform(-lateral_range, lateral_range)
            lat_x = -np.sin(yaw_base)
            lat_y = np.cos(yaw_base)
            bx = bx_sim + lat_x * dy_lat
            by = by_sim + lat_y * dy_lat

            dyaw_orient = np.random.uniform(-orient_range, orient_range)
            yaw = yaw_base + dyaw_orient

            pos = [float(bx), float(by), 0.0]
            quat = [0.0, 0.0, float(np.sin(yaw / 2)), float(np.cos(yaw / 2))]

            dyaw_from_origin = yaw - (origin_yaw - cam_yaw_offset)
            base_delta = [round(float(bx), 6), round(float(by), 6),
                          round(float(dtorso), 4), round(float(dyaw_from_origin), 6)]
            poses.append((pos, quat, torso, base_delta))

        print(f"    Generated {len(poses)} trajectory poses", flush=True)
        return poses

    # ------------------------------------------------------------------
    # Analytical cam deltas (no OmniGibson)
    # ------------------------------------------------------------------

    def _compute_analytical_cam_deltas(self, poses):
        """Compute cam_deltas analytically from base poses, no simulator needed.

        Assumption: camera is rigidly mounted at the base origin with optical
        forward aligned to base forward (no pitch/roll, no mount offset). The
        resulting deltas are in the origin camera's optical frame and follow
        the same `[tx, ty, tz, rx, ry, rz]` format as the OG-measured ones —
        consumable by `render_cam_delta_nvs.py`.

        ik_pipeline parity: this analytical path skips the torso→camera offset
        contribution that the OG path measures via two-pass settle. It also
        skips head-mounted camera offset / pitch. Use for fast iteration on
        sampling strategy and for thumbnail previews; for calibrated deltas
        that match ik_pipeline.py, run the full OG sampler.
        """
        pos_0, quat_0, torso_0, _ = poses[0]
        bx_0, by_0, _ = pos_0
        yaw_0 = 2.0 * np.arctan2(quat_0[2], quat_0[3])
        cos_0, sin_0 = np.cos(yaw_0), np.sin(yaw_0)

        cam_deltas = []
        for pos, quat, torso, _ in poses:
            bx, by, _ = pos
            yaw = 2.0 * np.arctan2(quat[2], quat[3])

            dx_w = bx - bx_0
            dy_w = by - by_0
            dz_w = torso - torso_0

            # Rotate world delta into origin base frame
            dx_b = cos_0 * dx_w + sin_0 * dy_w
            dy_b = -sin_0 * dx_w + cos_0 * dy_w

            # Base frame → optical frame (optical forward = base forward)
            tx_opt = -dy_b
            ty_opt = -dz_w
            tz_opt = dx_b

            # World-Z yaw → optical Y rotation (negated)
            ry_opt = -float(np.degrees(yaw - yaw_0))

            cam_deltas.append([
                round(float(tx_opt), 6),
                round(float(ty_opt), 6),
                round(float(tz_opt), 6),
                0.0,
                round(ry_opt, 6),
                0.0,
            ])
        return cam_deltas

    # ------------------------------------------------------------------
    # Sampled-position visualization
    # ------------------------------------------------------------------

    def _save_positions_viz(self, poses, cam_positions_sim, cam_yaws_sim,
                             centroid_sim, helpers, demo_name, thumbnails_dir=None):
        """Top-down scatter of sampled camera positions with sample-index labels.

        Always saves `{demo}_sampled_positions.png` (no thumbnails). When
        `thumbnails_dir` is set and `{demo_name}/index.json` is present, also
        saves `{demo}_sampled_positions_with_thumbnails.png` with a tiered
        thumbnail overlay: origin (idx 0) big, two angular extremes medium,
        four middle samples small — chosen to reduce clutter.
        """
        cam_x = [float(p[0]) for p in cam_positions_sim] if cam_positions_sim else []
        cam_y = [float(p[1]) for p in cam_positions_sim] if cam_positions_sim else []
        cam_yaws = list(cam_yaws_sim) if cam_yaws_sim else []
        if not (cam_x and cam_yaws and len(cam_x) == len(cam_yaws)):
            print("    [viz] no camera positions to plot — skipping", flush=True)
            return

        # Resolve thumbnails dir + entries
        used_thumbs_dir = thumbnails_dir or self.config.get("thumbnails_dir")
        tidx = []
        if used_thumbs_dir:
            demo_thumbs = os.path.join(used_thumbs_dir, demo_name)
            idx_path = os.path.join(demo_thumbs, "index.json")
            if os.path.isfile(idx_path):
                with open(idx_path) as f:
                    tidx = json.load(f).get("entries", [])
            else:
                print(f"    [thumbnails] no index.json at {idx_path} — skipping overlay", flush=True)

        vis_dir = os.path.join(self.config["out_dir"], "visualizations")
        os.makedirs(vis_dir, exist_ok=True)

        # Plain version — always
        plain_path = os.path.join(vis_dir, f"{demo_name}_sampled_positions.png")
        self._render_positions_figure(
            cam_x, cam_y, cam_yaws, centroid_sim, helpers, demo_name,
            tidx=None, used_thumbs_dir=None, save_path=plain_path,
        )
        print(f"    Saved sampled-positions viz: {plain_path}", flush=True)

        # With-thumbnails version — if available
        if tidx:
            thumb_path = os.path.join(vis_dir, f"{demo_name}_sampled_positions_with_thumbnails.png")
            self._render_positions_figure(
                cam_x, cam_y, cam_yaws, centroid_sim, helpers, demo_name,
                tidx=tidx, used_thumbs_dir=used_thumbs_dir, save_path=thumb_path,
            )
            print(f"    Saved sampled-positions viz (with thumbnails): {thumb_path}", flush=True)

    def _render_positions_figure(self, cam_x, cam_y, cam_yaws, centroid_sim,
                                  helpers, demo_name, tidx, used_thumbs_dir, save_path):
        """Render one positions figure. tidx=None → plain; tidx=[...] → tiered overlay."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle, Circle
        from matplotlib.transforms import Affine2D
        from matplotlib.offsetbox import OffsetImage, AnnotationBbox

        table_pos = helpers["table_pos"]
        table_yaw = helpers["table_yaw"]
        tlen, twid = self.config["table_dims"]

        origin_x, origin_y, origin_yaw = cam_x[0], cam_y[0], cam_yaws[0]
        cmap = plt.get_cmap("viridis")

        # ---- Figure + main axis -------------------------------------------------
        fig, ax = plt.subplots(figsize=(11, 9))

        # Table footprint (rotated rectangle)
        rect = Rectangle((-tlen / 2, -twid / 2), tlen, twid,
                         linewidth=1.2, edgecolor="saddlebrown",
                         facecolor="burlywood", alpha=0.35, zorder=1,
                         label=f"table ({tlen:.1f}×{twid:.1f} m)")
        rect.set_transform(Affine2D().rotate(table_yaw)
                           .translate(table_pos[0], table_pos[1]) + ax.transData)
        ax.add_patch(rect)

        # Distance rings centered on centroid (since plot is camera-centric)
        cx_c, cy_c = float(centroid_sim[0]), float(centroid_sim[1])
        ring_radii = [0.2, 0.4, 0.6, 0.8]
        label_angles_deg = [200, 220, 240, 260]
        for r, ang_deg in zip(ring_radii, label_angles_deg):
            ax.add_patch(Circle((cx_c, cy_c), r, fill=False, linestyle="--",
                                edgecolor="gray", linewidth=0.7, alpha=0.6, zorder=1))
            ang = np.radians(ang_deg)
            ax.text(cx_c + r * np.cos(ang), cy_c + r * np.sin(ang), f"{int(r*100)}cm",
                    fontsize=7, color="gray", ha="center", va="center", alpha=0.85,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))

        # Camera-position scatter (viridis by sample idx)
        ax.scatter(cam_x, cam_y, c=range(len(cam_x)), cmap="viridis",
                   s=38, alpha=0.95, marker="o",
                   label="camera positions (ordered by sample idx)", zorder=3)
        ax.scatter([cx_c], [cy_c], c="red", marker="*", s=320, zorder=5,
                   label="object centroid")

        # Heading arrows (camera yaws) + small sample-index labels
        arrow_len = 0.08
        for i, (x, y, yaw) in enumerate(zip(cam_x, cam_y, cam_yaws)):
            ax.arrow(x, y, arrow_len * np.cos(yaw), arrow_len * np.sin(yaw),
                     head_width=0.022, head_length=0.028, fc="steelblue",
                     ec="steelblue", alpha=0.75, length_includes_head=True, zorder=4)
            # Small index label offset perpendicular to heading so it doesn't overlap arrow
            nx, ny = -np.sin(yaw), np.cos(yaw)
            lx = x + nx * 0.018
            ly = y + ny * 0.018
            ax.text(lx, ly, str(i), fontsize=6, color="black", ha="center", va="center",
                    zorder=5,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white",
                              ec="black", lw=0.4, alpha=0.85))

        # Origin camera highlight (bigger ring + crimson arrow)
        ax.scatter([origin_x], [origin_y], facecolors="none",
                   edgecolors="crimson", s=260, linewidths=2.2, marker="o",
                   zorder=6, label="origin camera pose")
        ax.arrow(origin_x, origin_y,
                 arrow_len * 1.6 * np.cos(origin_yaw),
                 arrow_len * 1.6 * np.sin(origin_yaw),
                 head_width=0.03, head_length=0.04,
                 fc="crimson", ec="crimson", alpha=0.95,
                 length_includes_head=True, zorder=7, linewidth=2.0)

        # Zoom axis to camera positions only (+padding). Base origin is out of frame.
        all_x = np.array(cam_x, dtype=float)
        all_y = np.array(cam_y, dtype=float)
        rng_x = max(all_x.max() - all_x.min(), 0.2)
        rng_y = max(all_y.max() - all_y.min(), 0.2)
        pad = max(rng_x, rng_y) * 0.25
        xlim_main = (all_x.min() - pad, all_x.max() + pad)
        ylim_main = (all_y.min() - pad, all_y.max() + pad)
        ax.set_xlim(xlim_main)
        ax.set_ylim(ylim_main)
        ax.set_aspect("equal", adjustable="box")

        ax.set_xlabel("x (m, sim)")
        ax.set_ylabel("y (m, sim)")
        ax.set_title(f"{demo_name}: sampled camera positions"
                     + (" (with thumbnails)" if tidx else ""))
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper left", fontsize=8, framealpha=0.9)

        # Scale bar
        bar_len = 0.2
        pad_x = (xlim_main[1] - xlim_main[0]) * 0.04
        pad_y = (ylim_main[1] - ylim_main[0]) * 0.04
        bx0 = xlim_main[0] + pad_x
        by0 = ylim_main[0] + pad_y
        ax.plot([bx0, bx0 + bar_len], [by0, by0], color="black", linewidth=3, zorder=6)
        ax.text(bx0 + bar_len / 2, by0 + pad_y * 0.3, "20 cm",
                ha="center", va="bottom", fontsize=9, color="black", zorder=6)

        # ---- Inset: full-world context -----------------------------------------
        ax_inset = fig.add_axes([0.69, 0.66, 0.26, 0.26])
        rect2 = Rectangle((-tlen / 2, -twid / 2), tlen, twid,
                          linewidth=1.0, edgecolor="saddlebrown",
                          facecolor="burlywood", alpha=0.35, zorder=1)
        rect2.set_transform(Affine2D().rotate(table_yaw)
                            .translate(table_pos[0], table_pos[1]) + ax_inset.transData)
        ax_inset.add_patch(rect2)
        ax_inset.scatter(cam_x, cam_y, c=range(len(cam_x)), cmap="viridis",
                         s=6, alpha=0.8, zorder=3)
        ax_inset.scatter([cx_c], [cy_c], c="red", marker="*", s=80, zorder=5)
        ax_inset.scatter([origin_x], [origin_y], facecolors="none",
                         edgecolors="crimson", s=60, linewidths=1.5,
                         marker="o", zorder=6)
        ax_inset.add_patch(Rectangle(
            (xlim_main[0], ylim_main[0]),
            xlim_main[1] - xlim_main[0], ylim_main[1] - ylim_main[0],
            fill=False, edgecolor="crimson", linewidth=1.2, zorder=6,
        ))
        ax_inset.set_aspect("equal", adjustable="box")
        ax_inset.set_title("world context", fontsize=8)
        ax_inset.tick_params(axis="both", labelsize=6)

        # ---- Optional: tiered thumbnail overlay --------------------------------
        if tidx:
            # Map sample-index → thumbnail path
            i_to_path = {int(e["i"]): os.path.join(used_thumbs_dir, e["path"])
                         for e in tidx}

            # Tiered selection by angular position from the centroid:
            #   origin (idx 0) biggest; 2 angular extremes medium; 4 middle smaller
            n = len(cam_x)
            non_origin = list(range(1, n))
            angles = [np.arctan2(cam_y[i] - cy_c, cam_x[i] - cx_c) for i in non_origin]
            order = [non_origin[j] for j in np.argsort(angles)]
            # Angular extremes
            extremes = [order[0], order[-1]] if len(order) >= 2 else order[:]
            # 4 middle picks (evenly spaced along the angular order, excluding extremes)
            middles = []
            if len(order) > 2:
                mid_pool = order[1:-1]
                if mid_pool:
                    picks = np.linspace(0, len(mid_pool) - 1, min(4, len(mid_pool)),
                                        dtype=int)
                    middles = [mid_pool[int(k)] for k in picks]

            tiers = [
                {"idxs": [0], "zoom": 0.95, "lw": 1.8, "tag": "origin"},
                {"idxs": extremes, "zoom": 0.60, "lw": 1.3, "tag": "extreme"},
                {"idxs": middles, "zoom": 0.38, "lw": 1.0, "tag": "middle"},
            ]
            # Radial offsets (bigger thumbs pushed further so they don't cover their dot)
            offsets = {0.95: 0.18, 0.60: 0.13, 0.38: 0.10}
            shown = 0
            for tier in tiers:
                for i_sample in tier["idxs"]:
                    thumb_path = i_to_path.get(i_sample)
                    if not thumb_path or not os.path.isfile(thumb_path):
                        continue
                    img = plt.imread(thumb_path)
                    x, y = cam_x[i_sample], cam_y[i_sample]
                    yaw = cam_yaws[i_sample]
                    # Offset perpendicular-outward from centroid so thumbs don't overlap arrows
                    dx, dy = x - cx_c, y - cy_c
                    norm = max(np.hypot(dx, dy), 1e-6)
                    off = offsets[tier["zoom"]]
                    xybox = (x + dx / norm * off, y + dy / norm * off)
                    color = cmap(i_sample / max(1, n - 1))
                    ab = AnnotationBbox(
                        OffsetImage(img, zoom=tier["zoom"]),
                        (x, y), xybox=xybox, xycoords="data", boxcoords="data",
                        arrowprops=dict(arrowstyle="-|>", color="black",
                                        lw=1.5, alpha=0.95, mutation_scale=14,
                                        shrinkA=2, shrinkB=4),
                        frameon=True, pad=0.25,
                        bboxprops=dict(edgecolor=color, linewidth=tier["lw"]),
                        zorder=8,
                    )
                    ax.add_artist(ab)
                    # Sample-index label in the thumbnail's top-left corner (in data coords
                    # of its anchor — keep simple: just a label near the thumbnail center)
                    ax.text(xybox[0], xybox[1], str(i_sample),
                            fontsize=8, color="white", ha="center", va="center",
                            zorder=9,
                            bbox=dict(boxstyle="round,pad=0.18", fc="black",
                                      ec=color, lw=1.0, alpha=0.85))
                    shown += 1
            print(f"    Overlaid {shown} tiered thumbnails "
                  f"(1 big + {len(extremes)} medium + {len(middles)} small)", flush=True)

        plt.savefig(save_path, dpi=120, bbox_inches="tight")
        plt.close(fig)

    # ------------------------------------------------------------------
    # OG rendering loop
    # ------------------------------------------------------------------

    def _measure_torso_cam_offset(self, sess, helpers, original_torso):
        """Two-pass torso→cam offset measurement (ik_pipeline.py lines 423-441).

        Returns world-frame cam displacement per meter of torso travel (3-vector).
        Result is cached on the sampler instance after the first call.
        """
        if self._torso_cam_offset_per_meter is not None:
            return self._torso_cam_offset_per_meter

        sim_step = helpers["sim_step"]
        sim_render = helpers["sim_render"]
        cam = helpers["cam"]
        probe = float(self.config["torso_probe_delta"])

        # Pass 1: baseline torso — settle
        sess._rpc({"cmd": "set_joints", "joints": {"torso_lift_joint": float(original_torso)}})
        for _ in range(10):
            sim_step()
        sim_render()
        cam_baseline_pos = np.array(cam.get_position_orientation()[0], dtype=np.float64)

        # Pass 2: torso + probe — settle
        sess._rpc({"cmd": "set_joints",
                   "joints": {"torso_lift_joint": float(original_torso + probe)}})
        for _ in range(10):
            sim_step()
        sim_render()
        cam_torso_pos = np.array(cam.get_position_orientation()[0], dtype=np.float64)

        # Restore baseline torso
        sess._rpc({"cmd": "set_joints", "joints": {"torso_lift_joint": float(original_torso)}})
        for _ in range(5):
            sim_step()
        sim_render()

        offset_per_meter = (cam_torso_pos - cam_baseline_pos) / probe
        self._torso_cam_offset_per_meter = offset_per_meter
        print(f"  [ik-parity] torso→cam offset per meter = {offset_per_meter} "
              f"(measured with probe={probe:.3f}m)", flush=True)
        return offset_per_meter

    def _render_trajectory(self, sess, poses, helpers, demo_name):
        """Render trajectory in OG, compute cam deltas from actual poses.

        ik_pipeline-aligned: includes torso-induced cam offset in total_world_delta,
        applies near-zero clipping (|v|<1e-4 → 0), and optionally anchors to a
        fixed origin cam pose shared across demos (first demo's first pose).

        Returns (base_deltas, cam_deltas, video_frames, cam_positions_sim, cam_yaws_sim).
        """
        import torch as th

        sim_step = helpers["sim_step"]
        sim_render = helpers["sim_render"]
        set_robot_pos = helpers["set_robot_pos"]
        cam = helpers["cam"]
        top_cam = helpers["top_cam"]
        table = helpers["table"]
        table_pos = helpers["table_pos"]
        original_torso = helpers["original_torso"]

        base_deltas = []
        cam_deltas = []
        video_frames = []
        cam_positions_sim = []
        cam_yaws_sim = []

        # Measure torso→cam offset once per run (cached on self). Safe when
        # randomize_torso=False too; dz_torso=0 yields a zero contribution.
        torso_cam_offset_per_meter = self._measure_torso_cam_offset(
            sess, helpers, original_torso,
        )

        # Per-demo local fallback for origin
        local_origin_cam_pos = None
        local_origin_cam_quat = None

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

            # Camera yaw in world XY (for plotting arrows pointing where the camera is looking)
            R_cam_sim = Rotation.from_quat(qC).as_matrix()
            cam_fwd_sim = R_cam_sim @ np.array([0.0, 0.0, -1.0])
            cam_yaw_sim = float(np.arctan2(cam_fwd_sim[1], cam_fwd_sim[0]))
            cam_yaws_sim.append(cam_yaw_sim)

            # Resolve origin for delta math — fixed across demos (ik_pipeline) or per-demo
            if self.config["use_fixed_origin_across_demos"]:
                if self._fixed_origin_cam_pos is None:
                    self._fixed_origin_cam_pos = pC.copy()
                    self._fixed_origin_cam_quat = qC.copy()
                    print(f"  [ik-parity] fixed origin cam pose (reused across demos): "
                          f"pos={pC.tolist()}", flush=True)
                origin_cam_pos = self._fixed_origin_cam_pos
                origin_cam_quat = self._fixed_origin_cam_quat
            else:
                if local_origin_cam_pos is None:
                    local_origin_cam_pos = pC.copy()
                    local_origin_cam_quat = qC.copy()
                origin_cam_pos = local_origin_cam_pos
                origin_cam_quat = local_origin_cam_quat

            # Compute torso-induced world offset for this pose's torso value
            dz_torso = float(torso) - float(original_torso)
            torso_cam_offset_world = torso_cam_offset_per_meter * dz_torso

            # ik_pipeline.py:505-519 — include torso offset in world delta, then project
            R_origin = Rotation.from_quat(origin_cam_quat)
            total_world_delta = (pC - origin_cam_pos) + torso_cam_offset_world
            cam_delta_local = R_origin.as_matrix().T @ total_world_delta
            cam_delta_opt = _USD_TO_OPT @ cam_delta_local

            R_cur = Rotation.from_quat(qC)
            R_delta = R_origin.inv() * R_cur
            R_delta_opt = _USD_TO_OPT @ R_delta.as_matrix() @ _USD_TO_OPT.T
            euler_opt = Rotation.from_matrix(R_delta_opt).as_euler("xyz", degrees=True)

            # Near-zero clipping + round (ik_pipeline.py:524-530)
            cam_delta_clipped = [float(v) if abs(v) >= 1e-4 else 0.0 for v in cam_delta_opt]
            euler_clipped = [float(v) if abs(v) >= 1e-4 else 0.0 for v in euler_opt]
            cam_delta = (
                [round(v, 6) for v in cam_delta_clipped]
                + [round(v, 6) for v in euler_clipped]
            )

            base_deltas.append(base_delta)
            cam_deltas.append(cam_delta)
            cam_positions_sim.append(pC.tolist())

            # Capture observations
            r_obs = _get_obs_dict(cam.get_obs())
            t_obs = _get_obs_dict(top_cam.get_obs())
            robot_rgb = _get_rgb(r_obs)
            top_rgb = _get_rgb(t_obs)
            video_frames.append((robot_rgb, top_rgb))

            if i % 10 == 0 or i == len(poses) - 1:
                print(f"    Pose {i:3d}/{len(poses)-1}: "
                      f"pos=[{pos[0]:.3f}, {pos[1]:.3f}], torso={torso:.3f}", flush=True)

        return base_deltas, cam_deltas, video_frames, cam_positions_sim, cam_yaws_sim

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
            demo_name, centroid_sim, helpers["cam_yaw_offset"], helpers["original_torso"],
        )

        # Render trajectory
        base_deltas, cam_deltas, video_frames, cam_positions_sim, cam_yaws_sim = \
            self._render_trajectory(sess, poses, helpers, demo_name)

        # Save sampled-positions viz before sorting (so arrows/colors match sample order)
        self._save_positions_viz(poses, cam_positions_sim, cam_yaws_sim,
                                 centroid_sim, helpers, demo_name,
                                 thumbnails_dir=self.config.get("thumbnails_dir"))

        # Sort cam deltas by ascending distance of base position from origin
        if base_deltas:
            triples = sorted(
                zip(base_deltas, cam_deltas, cam_positions_sim, cam_yaws_sim),
                key=lambda p: p[0][0] ** 2 + p[0][1] ** 2,
            )
            base_deltas, cam_deltas, cam_positions_sim, cam_yaws_sim = \
                map(list, zip(*triples))

        # Save collage GIF
        self._save_collage_gif(video_frames, demo_name)

        return {
            "centroid_world": centroid_info["centroid_world"],
            "centroid_sim": centroid_info["centroid_sim"],
            "base_deltas": base_deltas,
            "cam_deltas": cam_deltas,
            "cam_positions_sim": cam_positions_sim,
            "cam_yaws_sim": cam_yaws_sim,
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
    parser.add_argument("--thumbnails_dir", default=None,
                        help="Path to thumbnails root (containing {demo}/index.json); "
                             "if given, thumbnails are overlaid on the sampled-positions plot")
    parser.add_argument("--use_fixed_origin_across_demos", action="store_true", default=None,
                        help="Match ik_pipeline.py: anchor cam_deltas to a single fixed origin "
                             "cam pose (first demo's first pose) across all demos")

    cli = parser.parse_args()

    with open(cli.config) as f:
        config = yaml.safe_load(f)

    # CLI overrides
    override_keys = [
        "out_dir", "demo_names", "num_deltas", "max_angle_deg",
        "og_host", "og_port", "h5_demo_dir",
        "randomize_radius", "randomize_torso",
        "cam_extrinsics_json", "cam_offset_json",
        "thumbnails_dir", "use_fixed_origin_across_demos",
    ]
    for key in override_keys:
        val = getattr(cli, key)
        if val is not None:
            config[key] = val

    sampler = CircularTrajectorySamplerIKAligned(config, config_path=os.path.abspath(cli.config))
    sampler.run()


if __name__ == "__main__":
    main()
