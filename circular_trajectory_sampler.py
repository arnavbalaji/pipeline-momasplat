"""
Circular trajectory sampler: compute base deltas offline (no OmniGibson).

For each demo, uses the first frame to:
  1. Render object depth via the object gsplat model
  2. Load the segmentation mask from il_frames_padded
  3. Back-project masked pixels to 3D to find the object centroid
  4. Generate a CW+ACW circular sweep trajectory around the centroid
  5. Save base deltas [dx, dy, dtorso, dyaw] and a centroid visualization

Output:
  {out_dir}/circular_traj_deltas.json   — per-demo centroid + base_deltas
  {out_dir}/visualizations/{demo}_centroid_vis.png — centroid overlaid on mask

Usage:
    CUDA_HOME=/lusr/cuda-12.1.1 PATH=/lusr/cuda-12.1.1/bin:$PATH \\
      /data/sateesh/miniconda3/bin/conda run -n gsplat3 \\
      python circular_trajectory_sampler.py --config configs/circular_traj_config.yaml
"""

import sys
sys.path.insert(0, "/data/sateesh/3D-moma/gsplat/examples")

import argparse
import json
import os

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from processing_utils.object_render_utils import (
    load_runner,
    get_intrinsics,
    render_single_pose_raw,
)
from processing_utils.compose_utils import (
    compute_T_WO,
    derive_object_pose,
    build_pose_dict,
)

# Torso → camera delta in camera optical frame, per unit torso delta.
# Measured from OmniGibson torso_test logs (torso_delta=±0.1 → cam_t_opt).
# These values are in sim-world scale; delta_scale cancels when converting
# COLMAP→sim→COLMAP so they can be used directly as cam_delta entries.
TORSO_CAM_T_OPT_PER_UNIT = np.array([-0.0213, -1.5406, -1.2751])


class CircularTrajectorySampler:
    """Offline circular trajectory sampler using object gsplat depth + segmentation masks."""

    def __init__(self, config):
        if isinstance(config, str):
            with open(config) as f:
                config = yaml.safe_load(f)
        self.config = config

        # Defaults
        config.setdefault("num_deltas", 100)
        config.setdefault("max_angle_deg", 45)
        config.setdefault("torso_offsets", [0.0, 0.1, -0.1])
        config.setdefault("demo_names", [])

        # Load object gsplat model
        print("[INFO] Loading object gsplat model...", flush=True)
        self.runner, self.cfg_gsplat = load_runner(
            config["object_ckpt"], config["object_data_dir"], config["out_dir"]
        )
        self.K, self.obj_h, self.obj_w = get_intrinsics(self.runner)
        print(f"[INFO] Object render size: {self.obj_w}x{self.obj_h}", flush=True)

        # Extract intrinsics as numpy
        K_np = self.K.squeeze(0).cpu().numpy()
        self.fx = float(K_np[0, 0])
        self.fy = float(K_np[1, 1])
        self.cx = float(K_np[0, 2])
        self.cy = float(K_np[1, 2])

        # Load poses
        print("[INFO] Loading scene poses...", flush=True)
        self.scene_pose_dict = build_pose_dict(config["scene_poses"])
        print(f"[INFO] Scene poses: {len(self.scene_pose_dict)} frames", flush=True)

        print("[INFO] Loading object poses...", flush=True)
        self.obj_pose_dict = build_pose_dict(config["object_poses"])
        print(f"[INFO] Object poses: {len(self.obj_pose_dict)} frames", flush=True)

        # Load start/stop
        with open(config["start_stop_json"]) as f:
            self.start_stop = json.load(f)

    # ------------------------------------------------------------------
    # Object depth rendering
    # ------------------------------------------------------------------

    def _render_object_depth(self, scene_c2w_44, obj_c2w_44):
        """Render object depth and alpha at the scene camera pose.

        Returns:
            obj_depth: [H, W] float32
            obj_alpha: [H, W, 1] float32
        """
        T_WO = compute_T_WO(scene_c2w_44, obj_c2w_44)
        T_OC = derive_object_pose(T_WO, scene_c2w_44)
        _, obj_alpha, obj_depth = render_single_pose_raw(
            self.runner, self.cfg_gsplat, self.K,
            self.obj_h, self.obj_w, T_OC,
        )
        return obj_depth, obj_alpha

    # ------------------------------------------------------------------
    # Mask loading
    # ------------------------------------------------------------------

    def _load_mask(self, demo_name):
        """Load first-frame segmentation mask from il_frames_padded/{demo}/masks_0/000000.png."""
        mask_path = os.path.join(
            self.config["il_frames_dir"], demo_name, "masks_0", "000000.png"
        )
        mask_img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask_img is None:
            raise FileNotFoundError(f"Mask not found: {mask_path}")
        return mask_img > 127

    # ------------------------------------------------------------------
    # Back-projection (OpenCV convention, matching gsplat/COLMAP)
    # ------------------------------------------------------------------

    def _backproject_centroid(self, mask, depth, alpha, c2w_44):
        """Back-project masked object pixels to 3D and return the mean world point.

        Uses OpenCV camera convention (X-right, Y-down, Z-forward) which matches
        gsplat and COLMAP.

        Args:
            mask:  (H_mask, W_mask) bool — segmentation mask (original image res)
            depth: (obj_h, obj_w) float32 — gsplat expected depth
            alpha: (obj_h, obj_w, 1) float32 — gsplat alpha
            c2w_44: (4, 4) scene camera-to-world

        Returns:
            centroid_world: (3,) float64 — centroid in scene world coordinates
        """
        # Resize mask to gsplat resolution if needed
        if mask.shape[:2] != (self.obj_h, self.obj_w):
            mask_resized = cv2.resize(
                mask.astype(np.uint8), (self.obj_w, self.obj_h),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
        else:
            mask_resized = mask

        # Valid pixels: mask AND alpha AND positive depth
        alpha_2d = alpha[:, :, 0]
        valid = mask_resized & (alpha_2d > 0.5) & (depth > 0)

        ys, xs = np.where(valid)
        if len(xs) == 0:
            raise ValueError("No valid pixels — mask and gsplat alpha have no overlap")

        z = depth[ys, xs].astype(np.float64)

        # Back-project to camera frame (OpenCV: X-right, Y-down, Z-forward)
        x_cam = (xs.astype(np.float64) - self.cx) / self.fx * z
        y_cam = (ys.astype(np.float64) - self.cy) / self.fy * z
        z_cam = z

        p_cam_mean = np.array([x_cam.mean(), y_cam.mean(), z_cam.mean()])

        # Transform to world frame
        R_wc = c2w_44[:3, :3].astype(np.float64)
        t_wc = c2w_44[:3, 3].astype(np.float64)
        centroid_world = t_wc + R_wc @ p_cam_mean

        print(f"    Centroid: {centroid_world.tolist()}, "
              f"valid pixels: {len(xs)}, mean depth: {z.mean():.3f}", flush=True)

        return centroid_world

    # ------------------------------------------------------------------
    # Circular trajectory generation
    # ------------------------------------------------------------------

    def _circular_trajectory_deltas(self, obj_centroid, cam_pos, c2w_44,
                                     num_deltas=100, max_angle_deg=45,
                                     torso_offsets=None):
        """Generate base + cam deltas for a circular trajectory.

        Adapted from circular_base_trajectory() in tiago_topdown_rpc_client.py.
        Runs multiple torso rounds, each with a CW+ACW sweep around the centroid.

        Args:
            obj_centroid: (3,) world position of the object centroid (COLMAP)
            cam_pos: (3,) world position of the initial camera (COLMAP)
            c2w_44: (4, 4) initial camera-to-world (COLMAP, OpenCV convention)
            num_deltas: target total number of deltas across all rounds
            max_angle_deg: max angular sweep per direction (degrees)
            torso_offsets: list of torso offsets per round (default [0, +0.1, -0.1])

        Returns:
            (base_deltas, cam_deltas) where:
              base_deltas: list of [dx, dy, dtorso, dyaw]
              cam_deltas:  list of [tx, ty, tz, rx, ry, rz] in camera optical frame
        """
        if torso_offsets is None:
            torso_offsets = [0.0, 0.1, -0.1]

        scale = float(self.config.get("delta_scale", 1.0))

        cx, cy = float(obj_centroid[0]), float(obj_centroid[1])
        cam_x, cam_y = float(cam_pos[0]), float(cam_pos[1])

        # Radius = XY distance from camera to centroid (COLMAP units)
        radius = np.sqrt((cam_x - cx) ** 2 + (cam_y - cy) ** 2)

        # Starting angle: direction from centroid to camera
        start_angle = np.arctan2(cam_y - cy, cam_x - cx)

        # Origin yaw: direction from camera to centroid (facing the object)
        origin_yaw = np.arctan2(cy - cam_y, cx - cam_x)

        max_angle = np.radians(max_angle_deg)

        # Compute num_steps per round to hit ~num_deltas total
        n_rounds = len(torso_offsets)
        deltas_per_round = num_deltas // n_rounds
        # CW+ACW pattern produces 4*num_steps - 3 poses per round
        num_steps = (deltas_per_round + 3) // 4

        # Build angular sweep (same pattern as tiago client)
        cw_angles = np.linspace(0, -max_angle, num_steps)
        cw_angles = np.concatenate([cw_angles, cw_angles[-2::-1]])
        acw_angles = np.linspace(0, max_angle, num_steps)
        acw_angles = np.concatenate([acw_angles, acw_angles[-2::-1]])
        all_angles = np.concatenate([cw_angles, acw_angles[1:]])

        # Camera rotation matrix (COLMAP OpenCV c2w)
        R_wc = c2w_44[:3, :3].astype(np.float64)

        base_deltas = []
        cam_deltas = []
        for torso_offset in torso_offsets:
            for delta_angle in all_angles:
                angle = start_angle + delta_angle
                bx = cx + radius * np.cos(angle)
                by = cy + radius * np.sin(angle)
                yaw = np.arctan2(cy - by, cx - bx)

                # Base delta (COLMAP world, scaled to sim units)
                dx = (bx - cam_x) / scale
                dy = (by - cam_y) / scale
                dyaw = yaw - origin_yaw

                base_deltas.append([
                    round(float(dx), 6),
                    round(float(dy), 6),
                    round(float(torso_offset), 4),
                    round(float(dyaw), 6),
                ])

                # --- Camera delta in optical frame ---
                # 1. Orbit translation: COLMAP world displacement → optical frame
                #    render_cam_delta_nvs does: t_new = t + R_wc @ (delta_t * scale)
                #    so delta_t = R_wc.T @ displacement_colmap / scale
                disp_world = np.array([bx - cam_x, by - cam_y, 0.0])
                cam_t = R_wc.T @ disp_world / scale

                # 2. Torso translation in optical frame (from OmniGibson logs)
                cam_t += TORSO_CAM_T_OPT_PER_UNIT * torso_offset

                # 3. Rotation: yaw change around COLMAP world vertical
                #    Compute R_delta_local = R_wc.T @ R_yaw_world @ R_wc
                #    where R_yaw_world rotates around the COLMAP Z axis by dyaw
                #    (COLMAP Z is approximately world vertical for this dataset)
                c_y, s_y = np.cos(dyaw), np.sin(dyaw)
                R_yaw_world = np.array([
                    [c_y, -s_y, 0],
                    [s_y,  c_y, 0],
                    [0,    0,   1],
                ], dtype=np.float64)
                R_delta_local = R_wc.T @ R_yaw_world @ R_wc
                euler_deg = Rotation.from_matrix(R_delta_local).as_euler(
                    'xyz', degrees=True
                )

                cam_deltas.append([
                    round(float(cam_t[0]), 6),
                    round(float(cam_t[1]), 6),
                    round(float(cam_t[2]), 6),
                    round(float(euler_deg[0]), 6),
                    round(float(euler_deg[1]), 6),
                    round(float(euler_deg[2]), 6),
                ])

        print(f"    Generated {len(base_deltas)} base + cam deltas "
              f"({n_rounds} rounds x {len(all_angles)} angles, "
              f"radius={radius/scale:.3f})", flush=True)

        return base_deltas, cam_deltas

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------

    def _project_centroid_to_2d(self, centroid_world, c2w_44):
        """Project 3D centroid to 2D pixel coords (gsplat render resolution)."""
        w2c = np.linalg.inv(c2w_44.astype(np.float64))
        p_cam = w2c[:3, :3] @ centroid_world + w2c[:3, 3]
        u = self.fx * p_cam[0] / p_cam[2] + self.cx
        v = self.fy * p_cam[1] / p_cam[2] + self.cy
        return float(u), float(v)

    def _save_visualization(self, mask, centroid_world, c2w_44, demo_name):
        """Save mask image with centroid projected as a red circle."""
        u_obj, v_obj = self._project_centroid_to_2d(centroid_world, c2w_44)

        # Scale from gsplat resolution to mask resolution
        scale_x = mask.shape[1] / self.obj_w
        scale_y = mask.shape[0] / self.obj_h
        u_mask = u_obj * scale_x
        v_mask = v_obj * scale_y

        # Create visualization image
        vis = (mask.astype(np.uint8) * 255)
        vis_bgr = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)

        # Red circle with yellow outline
        center = (int(round(u_mask)), int(round(v_mask)))
        cv2.circle(vis_bgr, center, 10, (0, 0, 255), -1)
        cv2.circle(vis_bgr, center, 12, (0, 255, 255), 2)

        vis_dir = os.path.join(self.config["out_dir"], "visualizations")
        os.makedirs(vis_dir, exist_ok=True)
        vis_path = os.path.join(vis_dir, f"{demo_name}_centroid_vis.png")
        cv2.imwrite(vis_path, vis_bgr)
        print(f"    Saved visualization: {vis_path}", flush=True)
        return vis_path

    # ------------------------------------------------------------------
    # Per-demo processing
    # ------------------------------------------------------------------

    def process_demo(self, demo_name):
        """Process one demo: render depth, backproject centroid, generate deltas.

        Returns:
            dict with 'centroid_world', 'base_deltas', 'cam_deltas', or None on failure.
        """
        first_frame = int(self.start_stop[demo_name][0])

        if first_frame not in self.scene_pose_dict:
            print(f"  [SKIP] {demo_name}: frame {first_frame} not in scene poses", flush=True)
            return None
        if first_frame not in self.obj_pose_dict:
            print(f"  [SKIP] {demo_name}: frame {first_frame} not in object poses", flush=True)
            return None

        scene_c2w = self.scene_pose_dict[first_frame]  # (4, 4)
        obj_c2w = self.obj_pose_dict[first_frame]      # (4, 4)

        # 1. Render object depth
        obj_depth, obj_alpha = self._render_object_depth(scene_c2w, obj_c2w)

        # 2. Load segmentation mask
        try:
            mask = self._load_mask(demo_name)
        except FileNotFoundError as e:
            print(f"  [SKIP] {demo_name}: {e}", flush=True)
            return None

        # 3. Back-project centroid
        try:
            centroid = self._backproject_centroid(mask, obj_depth, obj_alpha, scene_c2w)
        except ValueError as e:
            print(f"  [SKIP] {demo_name}: {e}", flush=True)
            return None

        # 4. Generate circular trajectory deltas (base + cam)
        cam_pos = scene_c2w[:3, 3].astype(np.float64)
        base_deltas, cam_deltas = self._circular_trajectory_deltas(
            centroid, cam_pos, scene_c2w,
            num_deltas=self.config["num_deltas"],
            max_angle_deg=self.config["max_angle_deg"],
            torso_offsets=self.config["torso_offsets"],
        )

        # 5. Save visualization
        self._save_visualization(mask, centroid, scene_c2w, demo_name)

        return {
            "centroid_world": centroid.tolist(),
            "base_deltas": base_deltas,
            "cam_deltas": cam_deltas,
        }

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run(self):
        """Run the sampler for all demos. Returns and saves results."""
        demo_names = self.config["demo_names"]
        if not demo_names:
            demo_names = sorted(self.start_stop.keys(),
                                key=lambda k: self.start_stop[k][0])

        results = {}
        for demo_name in demo_names:
            if demo_name not in self.start_stop:
                print(f"[WARN] {demo_name} not in start_stop_json, skipping", flush=True)
                continue

            print(f"[INFO] Processing {demo_name}...", flush=True)
            result = self.process_demo(demo_name)
            if result is not None:
                results[demo_name] = result

        # Save combined results
        os.makedirs(self.config["out_dir"], exist_ok=True)
        out_path = os.path.join(self.config["out_dir"], "circular_traj_deltas.json")
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"[DONE] Saved results for {len(results)} demos to {out_path}", flush=True)

        return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Circular trajectory sampler (offline, no OmniGibson)"
    )
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--demo_names", nargs="+", default=None)
    parser.add_argument("--num_deltas", type=int, default=None)
    parser.add_argument("--max_angle_deg", type=float, default=None)

    cli = parser.parse_args()

    with open(cli.config) as f:
        config = yaml.safe_load(f)

    for key in ["out_dir", "demo_names", "num_deltas", "max_angle_deg"]:
        val = getattr(cli, key)
        if val is not None:
            config[key] = val

    sampler = CircularTrajectorySampler(config)
    sampler.run()


if __name__ == "__main__":
    main()
