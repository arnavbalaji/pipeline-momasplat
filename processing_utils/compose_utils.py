"""
Shared utilities for compositing scene + object + robot layers.

Provides:
  - Object pose derivation (T_WO, derive_object_pose)
  - Composed frame rendering (scene + object)
  - Pose dict building from NPZ
  - Robot frame discovery and compositing (naive + depth-aware)

Used by: test_composed_novel_view_synthesis.py, reconstruct_scene_object_robot.py,
         render_cam_delta_nvs.py
"""

import os

import cv2
import numpy as np

from processing_utils.object_render_utils import (
    render_single_pose_raw,
    composite_frame,
)
from processing_utils.scene_render_utils import make_camera, render_frame


# ---------------------------------------------------------------------------
# Object pose derivation
# ---------------------------------------------------------------------------

def compute_T_WO(T_WC, T_OC):
    """Compute object-to-scene-world transform.

    T_WC: (4,4) scene cam-to-world
    T_OC: (4,4) object cam-to-world (in object's coordinate frame)
    Returns T_WO (4,4): maps object-world points to scene-world points.
    """
    return T_WC @ np.linalg.inv(T_OC)


def derive_object_pose(T_WO, T_WC_new):
    """Compute new object cam-to-world given a perturbed scene camera.

    T_WO:    (4,4) object-to-scene-world transform (fixed, scene-invariant)
    T_WC_new: (4,4) new scene cam-to-world
    Returns T_OC_new (4,4): object cam-to-world for the new camera.
    """
    return np.linalg.inv(T_WO) @ T_WC_new


# ---------------------------------------------------------------------------
# Composed frame rendering (scene + object)
# ---------------------------------------------------------------------------

def render_composed_frame(scene_method, scene_cam, nvs_pose34,
                          runner, cfg, K, obj_h, obj_w, T_WO,
                          return_intermediates=False, obj_alpha_scale=1.0):
    """Render scene + object at a novel camera pose and composite.

    scene_cam: a camera object from load_colmap_cameras (provides intrinsics/image_size/model).
    If return_intermediates is True, returns (merged_bgr, scene_bgr, obj_rgb, alpha).
    Otherwise returns merged BGR uint8 [H, W, 3].
    """
    # --- Scene ---
    camera = make_camera(nvs_pose34, scene_cam.intrinsics, scene_cam.image_sizes, scene_cam.camera_models)
    scene_rgb = render_frame(scene_method, camera)["color"]  # uint8 RGB [H, W, 3]
    scene_bgr = scene_rgb[:, :, ::-1].copy()

    # --- Object ---
    T_WC_new = np.eye(4)
    T_WC_new[:3, :] = nvs_pose34
    T_OC_new = derive_object_pose(T_WO, T_WC_new)
    print(f"Transformed world pose: {T_OC_new}")
    obj_rgb, alpha, _ = render_single_pose_raw(runner, cfg, K, obj_h, obj_w, T_OC_new)

    # --- Composite ---
    merged_bgr = composite_frame(obj_rgb, alpha, scene_bgr, blend_alpha=obj_alpha_scale)
    if return_intermediates:
        return merged_bgr, scene_bgr, obj_rgb, alpha
    return merged_bgr


def render_composed_frame_with_depth(scene_method, scene_cam, nvs_pose34,
                                     runner, cfg, K, obj_h, obj_w, T_WO,
                                     obj_scale_k=1.0, obj_cam_ref=None):
    """Like render_composed_frame but also returns depth and raw components.

    obj_scale_k / obj_cam_ref: drift fix. Scaling the object about its reference camera by k (same
    head-on size, k x less parallax) is equivalent to shrinking the object-camera's displacement from
    the reference (obj_cam_ref = object cam position at the UNPERTURBED view) by 1/k. Applied per frame.

    Returns:
        scene_bgr:  [H, W, 3] uint8
        scene_depth: [H, W] float32
        obj_rgb:    [H, W, 3] uint8
        obj_alpha:  [H, W, 1] float32
        obj_depth:  [H, W] float32
    """
    # --- Scene ---
    camera = make_camera(nvs_pose34, scene_cam.intrinsics, scene_cam.image_sizes, scene_cam.camera_models)
    scene_outputs = render_frame(scene_method, camera, outputs=("color", "depth"))
    scene_bgr = scene_outputs["color"][:, :, ::-1].copy()
    scene_depth = scene_outputs["depth"]

    # --- Object ---
    obj_rgb, obj_alpha, obj_depth = render_object_layer(
        runner, cfg, K, obj_h, obj_w, nvs_pose34, T_WO,
        obj_scale_k=obj_scale_k, obj_cam_ref=obj_cam_ref)

    return scene_bgr, scene_depth, obj_rgb, obj_alpha, obj_depth


def render_object_layer(runner, cfg, K, obj_h, obj_w, nvs_pose34, T_WO,
                        obj_scale_k=1.0, obj_cam_ref=None):
    """Rasterize ONE object gsplat at this camera. Returns (rgb uint8, alpha [H,W,1], depth [H,W]).

    Factored out of render_composed_frame_with_depth so distractor objects can be rendered the same
    way the target is -- same pose maths, same drift fix -- just called once per object.
    """
    T_WC_new = np.eye(4)
    T_WC_new[:3, :] = nvs_pose34
    T_OC_new = derive_object_pose(T_WO, T_WC_new)
    if obj_scale_k != 1.0 and obj_cam_ref is not None:
        T_OC_new = T_OC_new.copy()
        T_OC_new[:3, 3] = np.asarray(obj_cam_ref) + (T_OC_new[:3, 3] - np.asarray(obj_cam_ref)) / obj_scale_k
    return render_single_pose_raw(runner, cfg, K, obj_h, obj_w, T_OC_new)


# ---------------------------------------------------------------------------
# Pose dict from NPZ
# ---------------------------------------------------------------------------

def build_pose_dict(npz_path):
    """Load an interpolated poses NPZ and return {frame_idx(int): c2w(4,4)}."""
    data = np.load(npz_path, allow_pickle=True)
    frame_indices = data["frame_indices"]   # (N,) int32
    camtoworlds   = data["camtoworld"]      # (N, 4, 4)
    return {int(fi): c2w for fi, c2w in zip(frame_indices, camtoworlds)}


# ---------------------------------------------------------------------------
# Robot frame discovery
# ---------------------------------------------------------------------------

def get_robot_frames(robot_demo_dir):
    """Return set of integer frame indices available as PNGs in robot_demo_dir."""
    frames = set()
    for fname in os.listdir(robot_demo_dir):
        if fname.endswith(".png"):
            try:
                frames.add(int(os.path.splitext(fname)[0]))
            except ValueError:
                pass
    return frames


# ---------------------------------------------------------------------------
# Robot compositing
# ---------------------------------------------------------------------------

def composite_robot(scene_obj_bgr, robot_bgr, robot_alpha, robot_mask):
    """Alpha-blend robot onto scene+object only where robot_mask == 1.

    robot_mask: (H, W) binary array; pixels where mask=0 are taken from scene_obj_bgr unchanged.
    """
    blended = (robot_alpha * robot_bgr.astype(np.float32) +
               (1.0 - robot_alpha) * scene_obj_bgr.astype(np.float32)).astype(np.uint8)
    mask3 = (robot_mask[..., None] > 0)  # (H, W, 1) bool
    return np.where(mask3, blended, scene_obj_bgr)


def composite_with_depth(scene_bgr, scene_depth, obj_rgb, obj_alpha, obj_depth,
                          robot_bgr, robot_mask, robot_depth,
                          obj_alpha_blend, robot_alpha_blend,
                          extra_objects=None, return_masks=False):
    """Depth-aware compositing: object and robot always on top of scene.

    Object pixels (alpha > 0) are always overlaid on scene (no depth test vs scene).
    Robot pixels (mask > 0) are depth-tested only against the object: robot is shown
    where robot_depth < obj_depth, and always shown over bare scene pixels.
    Scene depth is used only for the saved composed depth map, not for visibility gating.

    Returns:
        result_bgr: [H, W, 3] uint8 BGR
        composed_depth: [H, W] float32 merged depth (scene + object + robot)
    """
    result = scene_bgr.astype(np.float32)
    # Composed depth starts from scene; overwritten by object/robot for the saved map
    composed_depth = scene_depth.copy()

    # --- Objects: target first, then any distractors -------------------------------------------
    # With ONE object you can paint it straight onto the scene, which is what this used to do.
    # With N you cannot: a distractor standing BEHIND the target would paint over it. So the layers
    # are blended back-to-front in per-pixel depth order. With a single layer this reduces exactly
    # to the old behaviour (a pixel with alpha 0 blends as a no-op).
    layers = [(obj_rgb, obj_alpha, obj_depth)]
    if extra_objects:
        layers += list(extra_objects)
    L = len(layers)
    H, W = scene_depth.shape

    A = np.empty((L, H, W), np.float32)          # effective per-pixel opacity
    C = np.empty((L, H, W, 3), np.float32)       # BGR colour
    D = np.empty((L, H, W), np.float32)          # depth, +inf where the layer is transparent
    for i, (rgb_i, alpha_i, depth_i) in enumerate(layers):
        a2d = alpha_i[..., 0] if alpha_i.ndim == 3 else alpha_i
        A[i] = a2d * obj_alpha_blend
        C[i] = rgb_i[:, :, ::-1].astype(np.float32)
        D[i] = np.where(a2d > 0, depth_i, np.inf)

    # far -> near. Transparent pixels are +inf so they sort first and blend as no-ops.
    order = np.argsort(-D, axis=0)
    As = np.take_along_axis(A, order, axis=0)
    Cs = np.take_along_axis(C, order[..., None], axis=0)
    for k in range(L):
        a = As[k][..., None]
        result = a * Cs[k] + (1.0 - a) * result

    nearest = D.min(axis=0)
    any_obj = np.isfinite(nearest)
    composed_depth = np.where(any_obj, nearest, composed_depth)

    # Robot occlusion: only sufficiently opaque object pixels occlude (eff_alpha >= 0.5); the splat
    # fringe must not. Across N objects this is the NEAREST solid object depth, not the target's.
    visibility_depth = np.where(A >= 0.5, D, np.inf).min(axis=0).astype(np.float32)

    # Robot: depth test vs object only — always shown over bare scene pixels
    robot_visible = (robot_mask > 0) & (robot_depth < visibility_depth)
    if robot_visible.any():
        robot_f = robot_bgr.astype(np.float32)
        blended = robot_alpha_blend * robot_f + (1.0 - robot_alpha_blend) * result
        result = np.where(robot_visible[..., None], blended, result)
        composed_depth = np.where(robot_visible, robot_depth, composed_depth)

    if return_masks:
        # EXACT layer masks, taken from the compositor's OWN decisions -- not reconstructed.
        #   robot   : the renderer's visibility test, verbatim
        #   object  : effective object opacity, minus wherever the robot won
        #   scene   : whatever neither claimed
        # obj_alpha_soft keeps the splat's anti-aliased fringe; seg is the hard 3-way label.
        obj_eff = A.max(axis=0).astype(np.float32)
        # ★ THRESHOLD AT 0.5, NOT >0. A 3DGS silhouette has an anti-aliased fringe of
        # near-transparent pixels; labelling every one of them "object" gives a mask with a
        # visible halo that is wrong on inspection. 0.5 is not an arbitrary pick -- it is the
        # SAME solidity threshold the compositor already uses for its own occlusion test
        # (visibility_depth above), so seg and the robot depth test agree by construction.
        # The exact soft coverage is not lost: obj_alpha_soft below keeps it per pixel.
        obj_vis = (obj_eff >= 0.5) & (~robot_visible)
        seg = np.zeros(robot_visible.shape, np.uint8)
        seg[obj_vis] = 1
        seg[robot_visible] = 2
        masks = dict(seg=seg,
                     obj_alpha_soft=np.clip(obj_eff * 255.0, 0, 255).astype(np.uint8),
                     robot=robot_visible.astype(np.uint8),
                     object=obj_vis.astype(np.uint8))
        return result.astype(np.uint8), composed_depth, masks

    return result.astype(np.uint8), composed_depth
