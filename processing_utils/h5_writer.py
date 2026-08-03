"""
HDF5Writer — manages creation, writing, skip-checking, and cleanup of
output HDF5 files for render_cam_delta_nvs.py.

Produces per-(demo, delta) HDF5 files matching the format of
ik_pipeline_with_rotation.py, so gsplat-rendered data can directly
replace OmniGibson-rendered data for downstream training.

Output h5 structure:
    attrs:
        offset           — gen_start_idx (int)
        pose             — base_delta as float32 array
        h5_head_joints   — [head_1_joint, head_2_joint] as float32 array (optional)
    obs/
        left_original — (N, 8) original EE pose from source h5
        left          — (N, 8) rebased EE pose after base movement
        right         — (N, 8) original right EE pose from source h5
        tiago_head_image — (N, H, W, 3) uint8 composed RGB images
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

    def __init__(self, h5_dir, demo_name, base_delta, overwrite=False,
                 head_joints=None, anchor_yaw=0.0):
        """
        Args:
            h5_dir: output directory for h5 files
            demo_name: e.g. "demo_21"
            base_delta: [dx, dy, dz, yaw] (dx, dy, dz are WORLD-frame additions
                to the anchor — matching ik_pipeline_rpc.py:365's
                set_robot_pos([ax+dx, ay+dy, 0], ...)).
            overwrite: if True, always rewrite existing files
            head_joints: optional [head_1_joint, head_2_joint] used at IK time
            anchor_yaw: anchor's world yaw (rad). Used to rotate the world-frame
                (dx, dy, dz) into the OLD-BASE frame before calling
                ee_pose_after_base_move_keep_world_fixed (which expects
                dpos_b0). Required for correct obs/left rebase when the anchor
                yaw is non-zero — without it the rebased pose is off by
                ‖R_yaw(anchor_yaw)·(dx,dy,0) − (dx,dy,0)‖ in world.
        """
        self.h5_dir = h5_dir
        self.demo_name = demo_name
        self.base_delta = np.asarray(base_delta, dtype=np.float32)
        self.overwrite = overwrite
        self.head_joints = (
            np.asarray(head_joints, dtype=np.float32)
            if head_joints is not None else None
        )
        self.anchor_yaw = float(anchor_yaw)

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
        if self.head_joints is not None:
            self.file.attrs["h5_head_joints"] = self.head_joints

        obs = self.file.create_group("obs")
        obs.create_dataset(
            "left_original",
            data=source_dsets["left"][gen_start_idx:gen_end_idx],
            compression="gzip", compression_opts=4,
        )
        obs.create_dataset("left", shape=(N, 8), dtype=np.float64,
                           compression="gzip", compression_opts=4)
        obs.create_dataset(
            "right",
            data=source_dsets["right"][gen_start_idx:gen_end_idx],
            compression="gzip", compression_opts=4,
        )
        obs.create_dataset(
            "tiago_head_image",
            dtype=np.uint8,
            shape=(N, image_height, image_width, 3),
            chunks=(1, image_height, image_width, 3),
            compression="gzip",
            compression_opts=4,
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
            self.file.create_dataset("actions", data=actions_rebased,
                                     compression="gzip", compression_opts=4)
            self.file.create_dataset("actions_original", data=actions_slice,
                                     compression="gzip", compression_opts=4)
        else:
            self.file.create_dataset("actions", data=actions_slice,
                                     compression="gzip", compression_opts=4)

    def write_frame(self, local_idx, rgb_uint8):
        """Write one frame's image to the h5 file.

        Args:
            local_idx: 0-based index within the h5 datasets
            rgb_uint8: (H, W, 3) uint8 RGB image
        """
        # Collected data (OmniGibson/cv2) stores tiago_head_image as BGR, but the
        # gsplat renderer produces RGB. Swap R<->B so generated demos match the
        # source convention (else policies see swapped colors vs. original data).
        self.file["obs"]["tiago_head_image"][local_idx] = rgb_uint8[:, :, ::-1]

    def write_ee_pose(self, local_idx, source_left_row, base_delta):
        """Rebase and write one frame's EE pose.

        Args:
            local_idx: 0-based index within the h5 datasets
            source_left_row: (8,) array [pos(3), quat_xyzw(4), gripper(1)]
                             from source h5
            base_delta: [dx, dy, dz, yaw] base delta — (dx, dy, dz) in WORLD,
                yaw is the dyaw step.
        """
        ee_pos = source_left_row[:3]
        ee_quat = source_left_row[3:7]
        gripper = source_left_row[7]

        # ee_pose_after_base_move_keep_world_fixed expects dpos_b0 in the OLD
        # BASE frame, but the IK pipeline places the base at world position
        # (anchor + (dx, dy, 0)) — so (dx, dy, dz) is in WORLD frame. Rotate
        # by R_yaw(-anchor_yaw) to convert world -> old base before calling the
        # rebase. When anchor_yaw == 0 this is a no-op.
        from scipy.spatial.transform import Rotation
        R_world_oldbase = Rotation.from_euler("z", self.anchor_yaw).as_matrix()
        dpos_world = np.array(
            [base_delta[0], base_delta[1], base_delta[2]], dtype=np.float64,
        )
        dpos_b0 = R_world_oldbase.T @ dpos_world
        yaw = float(base_delta[3])

        new_pos, new_quat = ee_pose_after_base_move_keep_world_fixed(
            ee_pos, ee_quat, dpos_b0, yaw
        )

        self.file["obs"]["left"][local_idx, :3] = np.array(new_pos, np.float64)
        self.file["obs"]["left"][local_idx, 3:7] = np.array(new_quat, np.float64)
        self.file["obs"]["left"][local_idx, 7] = gripper

    def close(self):
        """Close the h5 file handle."""
        if self.file is not None:
            self.file.close()
            self.file = None
