"""
Pure numpy/scipy rebasing utilities for EE poses and actions.

Reimplements the OmniGibson-dependent functions from
3dmoma-action-generation/local_transform_utils.py using only numpy and
scipy.spatial.transform.Rotation, so they can run in the gsplat_wg env.

All quaternions are in (x, y, z, w) order unless noted otherwise.
"""

import numpy as np
from scipy.spatial.transform import Rotation


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _canon_quat_xyzw(q, ref=None):
    """Canonicalize quaternion sign (xyzw).

    If ref is provided, flip to make dot(q, ref) >= 0.
    Else, flip to make w >= 0.
    """
    q = np.asarray(q, dtype=np.float32).copy()
    if ref is not None:
        ref = np.asarray(ref, dtype=np.float32)
        if float(np.dot(q, ref)) < 0.0:
            q *= -1.0
    else:
        if q[3] < 0.0:
            q *= -1.0
    return q


def _pose2mat(pos, quat_xyzw):
    """Build a 4x4 homogeneous transform from position + quaternion (xyzw)."""
    pos = np.asarray(pos, dtype=np.float64)
    quat_xyzw = np.asarray(quat_xyzw, dtype=np.float64)
    R_mat = Rotation.from_quat(quat_xyzw).as_matrix()  # scipy uses xyzw
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_mat
    T[:3, 3] = pos
    return T


def _mat2pose(mat):
    """Extract (position, quaternion_xyzw) from a 4x4 homogeneous transform."""
    pos = mat[:3, 3].astype(np.float32)
    quat_xyzw = Rotation.from_matrix(mat[:3, :3]).as_quat().astype(np.float32)
    return pos, quat_xyzw


# ---------------------------------------------------------------------------
# Rebasing functions
# ---------------------------------------------------------------------------

def rebase_delta_6d(v_old, w_old, q_w_b_old, q_w_b_new):
    """Rotate 6D action deltas from old base frame to new base frame.

    Args:
        v_old: (3,) delta translation in OLD base frame
        w_old: (3,) delta rotation (small-angle) in OLD base frame
        q_w_b_old: (4,) base orientation in world (xyzw) at old step
        q_w_b_new: (4,) base orientation in world (xyzw) at new step

    Returns:
        v_new, w_new: (3,) each, in NEW base frame producing same world motion
    """
    R_old = Rotation.from_quat(np.asarray(q_w_b_old, dtype=np.float64))
    R_new = Rotation.from_quat(np.asarray(q_w_b_new, dtype=np.float64))
    R_rel = R_new.inv() * R_old  # maps old-base vectors → new-base vectors

    v_new = R_rel.apply(np.asarray(v_old, dtype=np.float64))
    w_new = R_rel.apply(np.asarray(w_old, dtype=np.float64))
    return v_new.astype(np.float32), w_new.astype(np.float32)


def rebase_actions(actions_old, qb_wb_old, qb_wb_new):
    """Rebase 6D actions from OLD base frame to NEW base frame.

    Args:
        actions_old: (N, 6+) array of (dx,dy,dz, dax,day,daz, ...) in OLD frame
        qb_wb_old: (4,) base orientation in world (xyzw) at old step
        qb_wb_new: (4,) base orientation in world (xyzw) at new step

    Returns:
        actions_new: (N, 6+) array of rebased actions in NEW base frame
    """
    N = actions_old.shape[0]
    actions_new = np.zeros_like(actions_old, dtype=np.float32)
    for i in range(N):
        v_new, w_new = rebase_delta_6d(
            actions_old[i, :3], actions_old[i, 3:6],
            qb_wb_old, qb_wb_new,
        )
        actions_new[i, :3] = v_new
        actions_new[i, 3:6] = w_new
        actions_new[i, 6:] = actions_old[i, 6:]  # copy extra dims unchanged
    return actions_new


def ee_pose_after_base_move_keep_world_fixed(
    ee_pos_b0, ee_quat_b0, dpos_b0, yaw, canonicalize=True
):
    """Compute new EE pose in new base frame after base movement.

    Given EE pose in old base frame and base motion (translation + yaw),
    returns the EE pose in the new base frame such that the EE stays fixed
    in world coordinates.

    Args:
        ee_pos_b0: (3,) EE position in old base frame
        ee_quat_b0: (4,) EE orientation in old base frame (xyzw)
        dpos_b0: (3,) base translation delta in old base frame
        yaw: float, base yaw rotation in radians
        canonicalize: bool, canonicalize output quaternion sign

    Returns:
        ee_pos_b1: (3,) EE position in new base frame
        ee_quat_b1: (4,) EE orientation in new base frame (xyzw)
    """
    # Quaternion for yaw rotation about Z axis (xyzw)
    dq = np.array([0.0, 0.0, np.sin(yaw / 2.0), np.cos(yaw / 2.0)],
                  dtype=np.float64)

    # Build transform from old base to new base: translate then rotate
    T_b0_b1 = _pose2mat(np.asarray(dpos_b0, dtype=np.float64), dq)
    T_b1_b0 = np.linalg.inv(T_b0_b1)

    # EE pose in old base frame
    T_b0_ee = _pose2mat(
        np.asarray(ee_pos_b0, dtype=np.float64),
        np.asarray(ee_quat_b0, dtype=np.float64),
    )

    # Convert to new base frame
    T_b1_ee = T_b1_b0 @ T_b0_ee

    ee_pos_b1, ee_quat_b1 = _mat2pose(T_b1_ee)
    if canonicalize:
        ee_quat_b1 = _canon_quat_xyzw(
            ee_quat_b1,
            ref=np.asarray(ee_quat_b0, dtype=np.float32),
        )
    return ee_pos_b1, ee_quat_b1
