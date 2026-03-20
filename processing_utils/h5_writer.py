"""
HDF5Writer — manages creation, writing, skip-checking, and cleanup of
output HDF5 files for render_cam_delta_nvs.py.

Produces per-(demo, delta) HDF5 files matching the format of
ik_pipeline_with_rotation.py, so gsplat-rendered data can directly
replace OmniGibson-rendered data for downstream training.

Output h5 structure:
    attrs:
        offset        — gen_start_idx (int)
        pose          — base_delta as float32 array
    obs/
        left_original — (N, 8) original EE pose from source h5
        left          — (N, 8) rebased EE pose after base movement
        right         — (N, 8) original right EE pose from source h5
        tiago_head_image — (N, H, W, 3) uint8 composed RGB images
        robot_depth   — (N, H, W) float32 composed depth maps
        robot_mask    — (N, H, W) uint8 robot masks
    actions           — (N, D) rebased actions
    actions_original  — (N, D) original actions (only if yaw != 0)
"""

import os

import h5py
import numpy as np

from processing_utils.rebase_utils import (
    ee_pose_after_base_move_keep_world_fixed,
    rebase_actions,
)


def _format_pose_label(base_delta):
    """Format base_delta as the filename component: dx_dy_dz_yaw."""
    parts = []
    for v in base_delta:
        v = round(float(v), 4)
        if v == 0:
            v = 0.0
        parts.append(str(int(v)) if v == int(v) else str(v))
    return "_".join(parts)


class HDF5Writer:
    """Manages HDF5 output files for render_cam_delta_nvs.py."""

    def __init__(self, h5_dir, demo_name, base_delta, overwrite=False):
        """
        Args:
            h5_dir: output directory for h5 files
            demo_name: e.g. "demo_21"
            base_delta: [dx, dy, dz, yaw] array
            overwrite: if True, always rewrite existing files
        """
        self.h5_dir = h5_dir
        self.demo_name = demo_name
        self.base_delta = np.asarray(base_delta, dtype=np.float32)
        self.overwrite = overwrite

        pose_label = _format_pose_label(base_delta)
        self.filename = f"demo_{demo_name}_pose_{pose_label}.h5"
        self.h5_path = os.path.join(h5_dir, self.filename)
        self.file = None

    def should_skip(self):
        """Check if file already exists and is complete.

        Returns True if file is valid and has complete obs group.
        Deletes corrupt/incomplete files and returns False.
        Always returns False if overwrite=True.
        """
        if self.overwrite:
            if os.path.exists(self.h5_path):
                os.remove(self.h5_path)
            return False

        if not os.path.exists(self.h5_path):
            return False

        try:
            with h5py.File(self.h5_path, "r") as f:
                if "obs" in f and "tiago_head_image" in f["obs"]:
                    return True
            # File exists but incomplete
            os.remove(self.h5_path)
            return False
        except Exception:
            # Corrupt file
            if os.path.exists(self.h5_path):
                os.remove(self.h5_path)
            return False

    def open(self, source_dsets, gen_start_idx, gen_end_idx,
             image_height, image_width):
        """Create the h5 file and initialize all datasets.

        Args:
            source_dsets: dict with keys 'left', 'right', 'actions' —
                          numpy arrays loaded from the source demo h5
            gen_start_idx: start index into source arrays (demo-local)
            gen_end_idx: end index (exclusive) into source arrays
            image_height: rendered image height
            image_width: rendered image width
        """
        os.makedirs(self.h5_dir, exist_ok=True)
        N = gen_end_idx - gen_start_idx

        self.file = h5py.File(self.h5_path, "w")
        self.file.attrs["offset"] = gen_start_idx
        self.file.attrs["pose"] = self.base_delta

        obs = self.file.create_group("obs")
        obs.create_dataset(
            "left_original",
            data=source_dsets["left"][gen_start_idx:gen_end_idx],
        )
        obs.create_dataset("left", shape=(N, 8), dtype=np.float64)
        obs.create_dataset(
            "right",
            data=source_dsets["right"][gen_start_idx:gen_end_idx],
        )
        obs.create_dataset(
            "tiago_head_image",
            dtype=np.uint8,
            shape=(N, image_height, image_width, 3),
        )
        obs.create_dataset(
            "robot_depth",
            dtype=np.float32,
            shape=(N, image_height, image_width),
        )
        obs.create_dataset(
            "robot_mask",
            dtype=np.uint8,
            shape=(N, image_height, image_width),
        )

        # Rebase actions
        yaw = float(self.base_delta[3])
        actions_slice = source_dsets["actions"][gen_start_idx:gen_end_idx]

        if yaw != 0:
            qb_wb_old = np.array([0.0, 0.0, 0.0, 1.0], np.float32)
            qb_wb_new = np.array(
                [0.0, 0.0, np.sin(yaw / 2), np.cos(yaw / 2)], np.float32
            )
            actions_rebased = rebase_actions(actions_slice, qb_wb_old, qb_wb_new)
            self.file.create_dataset("actions", data=actions_rebased)
            self.file.create_dataset("actions_original", data=actions_slice)
        else:
            self.file.create_dataset("actions", data=actions_slice)

    def write_frame(self, local_idx, rgb_uint8, composed_depth, robot_mask):
        """Write one frame's image, depth, and mask to the h5 file.

        Args:
            local_idx: 0-based index within the h5 datasets
            rgb_uint8: (H, W, 3) uint8 RGB image
            composed_depth: (H, W) float32 composed depth map
            robot_mask: (H, W) uint8 robot mask (0 if no robot)
        """
        self.file["obs"]["tiago_head_image"][local_idx] = rgb_uint8
        self.file["obs"]["robot_depth"][local_idx] = composed_depth
        self.file["obs"]["robot_mask"][local_idx] = robot_mask

    def write_ee_pose(self, local_idx, source_left_row, base_delta):
        """Rebase and write one frame's EE pose.

        Args:
            local_idx: 0-based index within the h5 datasets
            source_left_row: (8,) array [pos(3), quat_xyzw(4), gripper(1)]
                             from source h5
            base_delta: [dx, dy, dz, yaw] base delta
        """
        ee_pos = source_left_row[:3]
        ee_quat = source_left_row[3:7]
        gripper = source_left_row[7]

        dpos = [base_delta[0], base_delta[1], base_delta[2]]
        yaw = float(base_delta[3])

        new_pos, new_quat = ee_pose_after_base_move_keep_world_fixed(
            ee_pos, ee_quat, dpos, yaw
        )

        self.file["obs"]["left"][local_idx, :3] = np.array(new_pos, np.float64)
        self.file["obs"]["left"][local_idx, 3:7] = np.array(new_quat, np.float64)
        self.file["obs"]["left"][local_idx, 7] = gripper

    def close(self):
        """Close the h5 file handle."""
        if self.file is not None:
            self.file.close()
            self.file = None
