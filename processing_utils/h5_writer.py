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
                if "obs" not in f or "tiago_head_image" not in f["obs"]:
                    raise ValueError("no image dataset")
                d = f["obs"]["tiago_head_image"]
                # ★ THE DATASET EXISTING IS NOT THE SAME AS THE EPISODE BEING WRITTEN.
                # tiago_head_image is allocated full-size and ZERO-FILLED in open(); frames are
                # filled in afterwards. A lane killed partway therefore leaves a correctly-SHAPED,
                # all-BLACK file -- and the old test ("does the dataset exist?") called that
                # complete, so no later pass ever redid it. Measured 2026-09-11: episodes with the
                # right row count, the right joint trajectory and healthy robot frames whose PIXELS
                # were 100% black from row 10 onward. Nothing in the pipeline looked at a pixel.
                if "complete" in f.attrs:
                    return bool(int(f.attrs["complete"]))
                # Legacy file with no stamp: judge it by content, conservatively. Only a file whose
                # sampled rows are almost entirely black is treated as unwritten.
                n = int(d.shape[0])
                if n <= 0:
                    raise ValueError("zero rows")
                idx = sorted(set(int(x) for x in np.linspace(0, n - 1, 5)))
                dark = 0
                for i in idx:
                    if float((np.asarray(d[i]).max(axis=2) < 8).mean()) > 0.8:
                        dark += 1
                if dark >= len(idx) - 1:      # all but at most one sampled row is blank
                    print(f"  [H5-BLANK] {os.path.basename(self.h5_path)}: "
                          f"{dark}/{len(idx)} sampled rows are blank; regenerating", flush=True)
                    raise ValueError("blank frames")
                return True
        except Exception:
            # Corrupt, blank, or incomplete -- redo it.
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
        self._rows_written = set()
        self._n_rows = int(N)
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

        # Rebase actions.
        # RESTORED 2026-08-17 from git HEAD -- this block had been deleted as an uncommitted
        # working-tree edit, so every rollout generated in the meantime contained observations but NO
        # action labels and was therefore untrainable. Nothing errored; create_dataset only failed
        # much later, when it tried to read f['actions'].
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
        # Store RGB, matching the collected demos.
        #
        # This used to swap R<->B on the premise that the collected data is BGR. That is FALSE for
        # this OmniGibson dataset: measured 2026-08-16 on manip_frosting_h5/demo_0.h5 frame 120,
        # obs/tiago_head_image is RGB (wooden table + red bottle render correctly as-is).
        # The caller already converts its BGR composite to RGB, so swapping here produced BGR
        # generated demos while the originals were RGB -- a policy trained on the mix would have
        # seen the same scene in two colour conventions.
        # Set MOMASPLAT_H5_BGR=1 to restore the old behaviour for a genuinely BGR source dataset.
        if os.environ.get("MOMASPLAT_H5_BGR", "0") in ("1", "true", "True"):
            self.file["obs"]["tiago_head_image"][local_idx] = rgb_uint8[:, :, ::-1]
        else:
            self.file["obs"]["tiago_head_image"][local_idx] = rgb_uint8
        # ★ Count rows actually written. tiago_head_image is allocated full-size and ZERO-FILLED at
        # create time, so a lane killed midway leaves a correctly-shaped BLACK file. close() stamps
        # `complete` only when every row was written, and should_skip() requires that stamp.
        self._rows_written.add(int(local_idx))

    def write_rendered_joints(self, local_idx, joint_vector, joint_names=None):
        """Write the joint vector the robot renderer used for this frame (user 09-16).

        Created lazily on the first call, because its width is the robot's joint count and is only
        known once ik_pipeline has written rendered_joints.npz. Absent when the renderer ran without
        SAVE_RENDERED_JOINTS=1, so old episodes are unaffected.
        """
        if self.file is None:
            return
        obs = self.file["obs"]
        q = np.asarray(joint_vector, dtype=np.float64).ravel()
        if "rendered_joint_positions" not in obs:
            n = self.file["obs"]["tiago_head_image"].shape[0]
            obs.create_dataset("rendered_joint_positions", shape=(n, q.shape[0]), dtype=np.float64,
                               fillvalue=np.nan, compression="gzip", compression_opts=4)
            if joint_names is not None:
                self.file.attrs["rendered_joint_names"] = [str(x) for x in joint_names]
        if 0 <= int(local_idx) < obs["rendered_joint_positions"].shape[0]:
            obs["rendered_joint_positions"][int(local_idx)] = q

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

        # ---------------------------------------------------------------------------------
        # obs/left is WORLD frame, and MoMaSplat re-solves IK so the end-effector holds the
        # SAME WORLD POSE when the base moves. So the correct generated value is the source
        # value, UNCHANGED.
        #
        # The rebase below is a base-frame transform (see the helper's docstring: it takes the
        # EE "in old base frame"). Feeding a world-frame vector through it rotated obs/left by
        # the base yaw -- 0 cm at yaw 0, but up to 46.6 cm at yaw 0.45, on exactly the
        # novel-viewpoint rollouts that are supposed to teach generalisation.
        #
        # Verified obs/left is world frame: the bottle sits in one spot, so the EE position at
        # the grasp must agree across base poses -- P1/P2/P3 give (129.6,49.6,83.8),
        # (128.0,48.6,84.3), (126.8,53.0,82.9) cm across base yaws spanning ~1 rad. Base frame
        # would put those 50-90 cm apart.
        #
        # MOMASPLAT_LEFT_REBASE=1 restores the old behaviour.
        if os.environ.get("MOMASPLAT_LEFT_REBASE", "0") not in ("1", "true", "True"):
            self.file["obs"]["left"][local_idx, :3] = np.asarray(ee_pos, np.float64)
            self.file["obs"]["left"][local_idx, 3:7] = np.asarray(ee_quat, np.float64)
            self.file["obs"]["left"][local_idx, 7] = gripper
            return
        # ---------------------------------------------------------------------------------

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
        """Close the h5 file handle, stamping whether every image row was written.

        ★ close() is called from a `finally:` in render_cam_delta_nvs.py, so it runs on the failure
        path too. It therefore cannot assume success -- it checks the row count it tracked.
        Files without attrs['complete'] == 1 are incomplete and should_skip() will redo them.
        """
        if self.file is not None:
            try:
                n_written = len(getattr(self, "_rows_written", ()) or ())
                n_rows = int(getattr(self, "_n_rows", 0) or 0)
                self.file.attrs["rows_written"] = n_written
                self.file.attrs["complete"] = int(n_rows > 0 and n_written >= n_rows)
                if n_rows and n_written < n_rows:
                    print(f"  [H5-INCOMPLETE] {os.path.basename(self.h5_path)}: "
                          f"{n_written}/{n_rows} image rows written; marked incomplete", flush=True)
            except Exception:
                pass
            self.file.close()
            self.file = None
