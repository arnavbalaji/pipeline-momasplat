#!/usr/bin/env python3
"""
Plot COLMAP sparse model (points and camera poses) to an interactive HTML file.

Features:
  - Sparse COLMAP point cloud (colored)
  - Scene camera centers colored by index (trajectory order)
  - Optional extra point cloud overlaid (e.g., aligned object PCD)
    - Optional extra camera centers (e.g., transformed object camera poses)

Usage:
    python plot_sparse_model.py \
        --model_path /path/to/scene/sparse/0 \
        --output scene_with_object.html \
        [--extra_pcd /path/to/object_aligned.ply] \
                [--extra_cam_centers /path/to/object_cameras_in_scene.npz]

Dependencies:
    pip install pycolmap plotly trimesh
"""

import argparse
import os

import numpy as np
import pycolmap
import plotly.graph_objects as go
import trimesh


# ---------------------- COLMAP LOADING ---------------------- #

def load_reconstruction(model_path: str):
    """
    Load a COLMAP reconstruction from a directory containing
    cameras.{bin,txt}, images.{bin,txt}, points3D.{bin,txt}.
    """
    if not os.path.isdir(model_path):
        raise FileNotFoundError(f"Model path does not exist or is not a directory: {model_path}")

    if hasattr(pycolmap, "Reconstruction"):
        # Modern pycolmap auto-detects binary vs text.
        rec = pycolmap.Reconstruction(model_path)
    else:
        # gsplat_pt23cu121 uses the legacy pycolmap SceneManager API.
        rec = pycolmap.SceneManager(model_path)
        rec.load()

    image_count = len(rec.images)
    point_count = len(rec.points3D)
    if image_count == 0 or point_count == 0:
        print(
            f"Warning: reconstruction at {model_path} has "
            f"{image_count} images and {point_count} points."
        )
    return rec


def get_points_array(reconstruction):
    """Return N×3 positions and N×3 uint8 colors for points3D."""
    if hasattr(reconstruction, "point3D_colors"):
        return (
            np.asarray(reconstruction.points3D, dtype=float),
            np.asarray(reconstruction.point3D_colors, dtype=np.uint8),
        )

    if len(reconstruction.points3D) == 0:
        return np.zeros((0, 3), dtype=float), np.zeros((0, 3), dtype=np.uint8)

    pts = []
    cols = []
    for p in reconstruction.points3D.values():
        pts.append(p.xyz)
        cols.append(p.color)  # RGB uint8
    pts = np.asarray(pts, dtype=float)
    cols = np.asarray(cols, dtype=np.uint8)
    return pts, cols


def camera_center_from_image(image) -> np.ndarray:
    """
    Compute camera center in world coordinates from a pycolmap Image.

    image.cam_from_world is T_cw (camera-from-world):
        x_c = R_cw x_w + t_cw 

    Camera center in world frame:
        C_w = -R_cw^T * t_cw
    """
    if hasattr(image, "C"):
        return np.asarray(image.C(), dtype=float)

    T_cw = image.cam_from_world.matrix()  # 4x4
    R_cw = T_cw[:3, :3]
    t_cw = T_cw[:3, 3]
    C_w = -R_cw.T @ t_cw
    return C_w


def get_camera_centers(reconstruction):
    """
    Return M×3 array of camera centers and a list of corresponding image names.

    All images in reconstruction.images are registered.
    """
    centers = []
    names = []

    # Sort by image_id so index roughly matches trajectory order
    for image_id in sorted(reconstruction.images.keys()):
        image = reconstruction.images[image_id]
        C_w = camera_center_from_image(image)
        centers.append(C_w)
        names.append(image.name)

    if not centers:
        return np.zeros((0, 3), dtype=float), []

    centers = np.stack(centers, axis=0)
    return centers, names

def get_camera_centers_and_rotations(reconstruction):
    """
    Return:
      - centers: (M, 3) camera centers in world frame
      - rots_cw: (M, 3, 3) rotation matrices R_cw (world -> camera)
      - names:   list of image names

    Cameras are returned for every image in the COLMAP reconstruction, sorted
    by COLMAP image_id. This is the exact camera set and order stored in the
    model outputs.
    """
    centers = []
    rots_cw = []
    names = []

    for image_id in sorted(reconstruction.images.keys()):
        image = reconstruction.images[image_id]
        print("Including image:", image.name)

        if hasattr(image, "R"):
            R_cw = np.asarray(image.R(), dtype=float)
            C_w = np.asarray(image.C(), dtype=float)
        else:
            T_cw = image.cam_from_world.matrix()  # 4x4
            R_cw = T_cw[:3, :3]
            t_cw = T_cw[:3, 3]
            C_w = -R_cw.T @ t_cw  # same as camera_center_from_image
        centers.append(C_w)
        rots_cw.append(R_cw)
        names.append(image.name)

    if not centers:
        return np.zeros((0, 3), dtype=float), np.zeros((0, 3, 3), dtype=float), []

    centers = np.stack(centers, axis=0)
    rots_cw = np.stack(rots_cw, axis=0)
    return centers, rots_cw, names


# ---------------------- EXTRA POINT / POSE LOADING ---------------------- #

def load_extra_pcd(extra_path: str):
    """
    Load an extra point cloud or set of points from:
      - .ply  (via trimesh)
      - .npy  (N×3 or N×6)
      - .npz  (expects 'points' or 'xyz', and optional 'rgb')

    Returns:
      xyz: (M, 3) float32
      rgb: (M, 3) uint8 or None
    """
    if extra_path is None:
        return None, None

    if not os.path.isfile(extra_path):
        raise FileNotFoundError(f"File does not exist: {extra_path}")

    ext = os.path.splitext(extra_path)[1].lower()

    if ext == ".ply":
        # Use trimesh instead of open3d to avoid segfaults
        mesh_or_cloud = trimesh.load(extra_path, process=False)
        # Handles both Trimesh and PointCloud-like objects
        if isinstance(mesh_or_cloud, trimesh.Trimesh):
            xyz = np.asarray(mesh_or_cloud.vertices, dtype=np.float32)
            vc = mesh_or_cloud.visual.vertex_colors
        else:
            xyz = np.asarray(mesh_or_cloud.vertices, dtype=np.float32)
            vc = mesh_or_cloud.colors if hasattr(mesh_or_cloud, "colors") else None

        rgb = None
        if vc is not None and vc.shape[0] == xyz.shape[0]:
            col = np.asarray(vc[:, :3], dtype=np.float32)  # drop alpha if present
            if col.max() <= 1.0:
                col = col * 255.0
            rgb = col.clip(0, 255).astype(np.uint8)

        return xyz, rgb

    elif ext == ".npy":
        arr = np.load(extra_path)
        if arr.ndim != 2 or arr.shape[1] < 3:
            raise ValueError(f".npy array must be (N, 3) or (N, >=6), got shape {arr.shape}")
        xyz = arr[:, :3].astype(np.float32)
        rgb = None
        if arr.shape[1] >= 6:
            col = arr[:, 3:6]
            if col.max() <= 1.0:
                col = col * 255.0
            rgb = col.clip(0, 255).astype(np.uint8)
        return xyz, rgb

    elif ext == ".npz":
        data = np.load(extra_path)
        # heuristic: try common keys
        if "points" in data:
            xyz = data["points"]
        elif "xyz" in data:
            xyz = data["xyz"]
        else:
            key = list(data.keys())[0]
            xyz = data[key]
        if xyz.ndim != 2 or xyz.shape[1] < 3:
            raise ValueError(f".npz 'points' must be (N, 3) or (N, >=6), got shape {xyz.shape}")
        xyz = xyz[:, :3].astype(np.float32)

        rgb = None
        if "rgb" in data:
            rgb = data["rgb"]
        elif xyz.shape[1] >= 6:
            col = xyz[:, 3:6]
            if col.max() <= 1.0:
                col = col * 255.0
            rgb = col.clip(0, 255).astype(np.uint8)

        return xyz, rgb

    else:
        raise ValueError(f"Unsupported extension: {ext}. Use .ply, .npy, or .npz.")


def load_extra_cameras(extra_path: str):
    """
    Load extra cameras (centers + orientations) from an .npz file.

    Expects:
      centers: (N, 3) float
      rots_cw: (N, 3, 3) float  (R_cw: world -> camera)
      names:   (N,) optional
    """
    if extra_path is None:
        return None, None, []

    if not os.path.isfile(extra_path):
        raise FileNotFoundError(f"File does not exist: {extra_path}")

    ext = os.path.splitext(extra_path)[1].lower()
    if ext != ".npz":
        raise ValueError(f"Extra cameras must be provided as .npz (got {ext}).")

    data = np.load(extra_path, allow_pickle=False)

    if "centers" not in data or "rots_cw" not in data:
        raise KeyError("Expected 'centers' and 'rots_cw' arrays in extra cameras npz.")

    centers = data["centers"].astype(np.float32)
    rots_cw = data["rots_cw"].astype(np.float32)

    names_array = data.get("names")
    if names_array is None:
        names = ["" for _ in range(centers.shape[0])]
    else:
        names = [str(n) for n in np.atleast_1d(names_array).tolist()]

    return centers, rots_cw, names


# ---------------------- PLOTTING ---------------------- #

def make_figure(
    points_xyz,
    points_rgb,
    cam_centers_scene,
    cam_names_scene,
    cam_rots_scene_cw=None,
    extra_xyz=None,
    extra_rgb=None,
    extra_cam_centers=None,
    extra_cam_rots_cw=None,
    extra_cam_names=None,
    n_poses=None,
    scene_label="Scene",
    cone_color="rgba(255, 200, 50, 0.95)",
):
    """
    Build a Plotly figure with:
      - COLMAP points as a 3D scatter of small markers
      - optional extra point cloud as another scatter (e.g., aligned object PCD)
      - scene cameras visualized as centers + frustums
      - optional extra cameras visualized as centers + frustums
    """
    data = []

    # Track index of the extra PCD trace (if added)
    extra_pcd_trace_index = None

    # Ensure arrays are numpy
    if cam_centers_scene is not None:
        cam_centers_scene = np.asarray(cam_centers_scene, dtype=float)
    if cam_rots_scene_cw is not None:
        cam_rots_scene_cw = np.asarray(cam_rots_scene_cw, dtype=float)

    if extra_cam_centers is not None:
        extra_cam_centers = np.asarray(extra_cam_centers, dtype=float)
    if extra_cam_rots_cw is not None:
        extra_cam_rots_cw = np.asarray(extra_cam_rots_cw, dtype=float)

    # --- COLMAP Point cloud (scene) ---
    if points_xyz is not None and points_xyz.shape[0] > 0:
        colors = points_rgb.astype(float) / 255.0
        pc_trace = go.Scatter3d(
            x=points_xyz[:, 0],
            y=points_xyz[:, 1],
            z=points_xyz[:, 2],
            mode="markers",
            name=f"{scene_label} Points (COLMAP)",
            marker=dict(
                size=1.5,
                opacity=0.8,
                color=[
                    f"rgb({int(r*255)}, {int(g*255)}, {int(b*255)})"
                    for r, g, b in colors
                ],
            ),
        )
        data.append(pc_trace)

    # --- Extra point cloud (e.g. aligned object) ---
    if extra_xyz is not None and extra_xyz.size > 0:
        if extra_rgb is not None:
            extra_colors = extra_rgb.astype(float) / 255.0
            extra_color_list = [
                f"rgb({int(r*255)}, {int(g*255)}, {int(b*255)})"
                for r, g, b in extra_colors
            ]
            color_arg = extra_color_list
        else:
            color_arg = "blue"

        extra_trace = go.Scatter3d(
            x=extra_xyz[:, 0],
            y=extra_xyz[:, 1],
            z=extra_xyz[:, 2],
            mode="markers",
            name="Extra PCD (e.g., Object)",
            marker=dict(
                size=2.5,
                opacity=0.8,
                color=color_arg,
                symbol="circle",
            ),
        )
        extra_pcd_trace_index = len(data)  # index where this will be appended
        data.append(extra_trace)

    # ----------------- Frustum scale (shared) ----------------- #
    frustum_len = None
    base_half = None

    have_scene_cams = cam_centers_scene is not None and cam_centers_scene.shape[0] > 0
    have_extra_cams = extra_cam_centers is not None and extra_cam_centers.shape[0] > 0

    if have_scene_cams or have_extra_cams:
        if points_xyz is not None and points_xyz.shape[0] > 0:
            center = points_xyz.mean(axis=0)
            radius = np.mean(np.linalg.norm(points_xyz - center, axis=1))
        else:
            centers_list = []
            if have_scene_cams:
                centers_list.append(cam_centers_scene)
            if have_extra_cams:
                centers_list.append(extra_cam_centers)
            all_centers = np.concatenate(centers_list, axis=0)
            center = all_centers.mean(axis=0)
            radius = np.mean(np.linalg.norm(all_centers - center, axis=1))

        if radius <= 0:
            radius = 1.0

        frustum_len = 0.3 * radius
        base_half = 0.17 * frustum_len

    # Helper to add frustum lines
    def add_frustums(centers, rots_cw, line_color, name):
        x_f, y_f, z_f = [], [], []
        for C_w, R_cw in zip(centers, rots_cw):
            R_wc = R_cw.T  # world-from-camera

            # 5 points in camera frame: center + 4 base corners
            p_cam = np.array(
                [
                    [0.0,         0.0,          0.0],        # center
                    [-base_half, -base_half, frustum_len],  # bottom-left
                    [ base_half, -base_half, frustum_len],  # bottom-right
                    [ base_half,  base_half, frustum_len],  # top-right
                    [-base_half,  base_half, frustum_len],  # top-left
                ],
                dtype=float,
            )

            p_world = (R_wc @ p_cam.T).T + C_w[None, :]

            edges = [
                (0, 1), (0, 2), (0, 3), (0, 4),  # center to base corners
                (1, 2), (2, 3), (3, 4), (4, 1),  # base rectangle
            ]

            for i, j in edges:
                x_f.extend([p_world[i, 0], p_world[j, 0], None])
                y_f.extend([p_world[i, 1], p_world[j, 1], None])
                z_f.extend([p_world[i, 2], p_world[j, 2], None])

        frustum_trace = go.Scatter3d(
            x=x_f,
            y=y_f,
            z=z_f,
            mode="lines",
            name=name,
            line=dict(width=2, color=line_color),
            hoverinfo="skip",
        )
        data.append(frustum_trace)

    # --- Scene cameras: frustums + centers ---
    if have_scene_cams:
        if frustum_len is not None and cam_rots_scene_cw is not None:
            cam_centers_scene = np.array(cam_centers_scene)
            cam_rots_scene_cw = np.array(cam_rots_scene_cw)
            add_frustums(
                cam_centers_scene,
                cam_rots_scene_cw,
                cone_color,
                f"{scene_label} Camera Frustums",
            )

        cam_values = np.arange(cam_centers_scene.shape[0])
        cam_trace = go.Scatter3d(
            x=cam_centers_scene[:, 0],
            y=cam_centers_scene[:, 1],
            z=cam_centers_scene[:, 2],
            mode="markers+text",
            name=f"{scene_label} Cameras",
            marker=dict(
                size=6,
                opacity=1.0,
                color=cam_values,
                colorscale="Viridis",
                colorbar=dict(title="Camera order"),
                symbol="diamond",
            ),
            text=cam_names_scene,
            textposition="top center",
            textfont=dict(size=8),
        )
        data.append(cam_trace)

    # --- Extra cameras: frustums + centers ---
    if have_extra_cams:
        if frustum_len is not None and extra_cam_rots_cw is not None:
            add_frustums(
                extra_cam_centers,
                extra_cam_rots_cw,
                "red",
                "Extra Camera Frustums",
            )

        if extra_cam_names is None:
            extra_cam_names = [""] * extra_cam_centers.shape[0]

        extra_cam_trace = go.Scatter3d(
            x=extra_cam_centers[:, 0],
            y=extra_cam_centers[:, 1],
            z=extra_cam_centers[:, 2],
            mode="markers+text",
            name="Extra Cameras",
            marker=dict(
                size=5,
                opacity=1.0,
                color="red",
                symbol="x",
            ),
            text=extra_cam_names,
            textposition="top center",
            textfont=dict(size=8),
        )
        data.append(extra_cam_trace)

    # Base layout
    layout = go.Layout(
        title="Scene COLMAP + Extra Point Cloud + Cameras (Frustums)",
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z",
            aspectmode="data",  # roughly equal aspect ratio
        ),
        showlegend=True,
        margin=dict(l=0, r=0, b=0, t=30),
    )

    # ---- Add toggle buttons for Extra PCD ----
    if extra_pcd_trace_index is not None:
        n_traces = len(data)
        visible_all = [True] * n_traces
        visible_no_extra = visible_all.copy()
        visible_no_extra[extra_pcd_trace_index] = False

        layout.updatemenus = [
            dict(
                type="buttons",
                direction="left",
                x=0.0,
                y=1.1,
                showactive=True,
                buttons=[
                    dict(
                        label="Show Extra PCD",
                        method="update",
                        args=[{"visible": visible_all}],
                    ),
                    dict(
                        label="Hide Extra PCD",
                        method="update",
                        args=[{"visible": visible_no_extra}],
                    ),
                ],
            )
        ]

    fig = go.Figure(data=data, layout=layout)
    return fig


# ---------------------- MAIN ---------------------- #

def main():
    parser = argparse.ArgumentParser(
        description="Plot COLMAP sparse model (points + cameras) and optional extra PCD + extra poses to HTML."
    )
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to SCENE COLMAP sparse model directory (contains cameras, images, points3D).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="colmap_model.html", 
        help="Output HTML file path.",
    )
    parser.add_argument(
        "--extra_pcd",
        type=str,
        default=None,
        help="Optional extra point cloud (.ply, .npy, .npz) to overlay (e.g., aligned object PCD).",
    )
    parser.add_argument(
        "--extra_cameras",
        type=str,
        default=None,
        help="Optional extra cameras .npz (expects 'centers', 'rots_cw', optional 'names').",
    )
    # ★ THESE FIVE WERE USED BY THE BODY AND DECLARED NOWHERE, so `args.pre_align` raised
    #   AttributeError on every run and the two the object stage passes
    #   (--outlier_percentile, --scene_label) were rejected as "unrecognized arguments".
    #   The result: the 6.3 alignment visualisation -- the ONLY artefact that lets a human see
    #   whether the object->scene Sim(3) is right -- has never been produced by the pipeline.
    #   Same class as run_segmentation_parallel.py's three undefined helpers: referenced, never
    #   defined, so the code path could not have worked on anyone's data.
    #   Defaults chosen to reproduce what the body assumed.
    parser.add_argument(
        "--outlier_percentile",
        type=float,
        default=None,
        help="Trim the extra point cloud to this percentile of distance from its own median "
             "before plotting. The raw VGGT cloud's extent is dominated by outliers (measured: "
             "8417 x 17179 x 49113 units), so an untrimmed plot shows one dot and some noise. 99 "
             "is what the object stage passes.",
    )
    parser.add_argument(
        "--scene_label",
        type=str,
        default="Scene",
        help="Legend label for the model given by --model_path.",
    )
    parser.add_argument(
        # ★ BOTH SPELLINGS. run_object_gsplat.py's step 06c passes `--pre-align` with a HYPHEN
        #   while the body reads `args.pre_align`; argparse does not translate between the two,
        #   so declaring only one of them keeps the step broken in a different way.
        "--pre_align", "--pre-align",
        dest="pre_align",
        action="store_true",
        help="The extra cameras are NOT yet aligned to the scene: plot them in their own frame "
             "and skip the shared-camera comparison.",
    )
    parser.add_argument(
        "--n_poses",
        type=int,
        default=None,
        help="Plot at most this many camera frustums (they dominate the figure otherwise).",
    )
    parser.add_argument(
        "--cone_color",
        type=str,
        default="crimson",
        help="Colour of the extra cameras' frustums.",
    )
    args = parser.parse_args()

    rec = load_reconstruction(args.model_path)

    points_xyz, points_rgb = get_points_array(rec)
    cam_centers_scene, cam_rots_scene_cw, cam_names_scene = get_camera_centers_and_rotations(rec)


    extra_xyz, extra_rgb = load_extra_pcd(args.extra_pcd) if args.extra_pcd else (None, None)
    extra_cam_centers, extra_cam_rots_cw, extra_cam_names = load_extra_cameras(args.extra_cameras) if args.extra_cameras else (None, None, [])

    # In --pre-align mode the user passes --extra_cameras as a *names filter*
    # only — the position data would just duplicate the (already-filtered)
    # model_path cameras one-for-one. Drop the centers/rots so make_figure
    # treats this as "filter cam_centers_scene by extra_cam_names" without
    # drawing the extras as a separate red-X trace.
    if args.pre_align and args.extra_cameras:
        extra_cam_centers = None
        extra_cam_rots_cw = None

    # Apply the same outlier filter to the extra PCD so the wandb Object3D upload
    # doesn't carry VGGT 'at infinity' clusters even when the user only set
    # --outlier_percentile (which historically only filtered points_xyz).
    if extra_xyz is not None and extra_xyz.shape[0] > 10 and args.outlier_percentile is not None:
        centroid = extra_xyz.mean(axis=0)
        d = np.linalg.norm(extra_xyz - centroid, axis=1)
        thresh = np.percentile(d, args.outlier_percentile)
        keep = d <= thresh
        n_in, n_out = int(keep.sum()), int((~keep).sum())
        print(f"[outlier_percentile/extra] dropped {n_out}/{n_in + n_out} extra-pcd points "
              f"(p={args.outlier_percentile}, thresh_dist={thresh:.4f})")
        extra_xyz = extra_xyz[keep]
        if extra_rgb is not None and extra_rgb.shape[0] == n_in + n_out:
            extra_rgb = extra_rgb[keep]

    print(
        f"Loaded scene reconstruction with {points_xyz.shape[0]} points and "
        f"{cam_centers_scene.shape[0]} registered images."
    )
    if extra_xyz is not None:
        print(f"Loaded extra point cloud with {extra_xyz.shape[0]} points from {args.extra_pcd}")
    if extra_cam_centers is not None:
        print(
            f"Loaded extra camera centers: {extra_cam_centers.shape[0]} with labels from {args.extra_cameras}"
        )

    fig = make_figure(
        points_xyz,
        points_rgb,
        cam_centers_scene,
        cam_names_scene,
        cam_rots_scene_cw=cam_rots_scene_cw,
        extra_xyz=extra_xyz,
        extra_rgb=extra_rgb,
        extra_cam_centers=extra_cam_centers,
        extra_cam_rots_cw=extra_cam_rots_cw,
        extra_cam_names=extra_cam_names,
        n_poses=args.n_poses,
        scene_label=args.scene_label,
        cone_color=args.cone_color,
    )

    # Write interactive HTML (standalone). Inline plotly.js so wandb's iframe
    # sandbox can render the embedded view (CDN script tags are typically
    # blocked by wandb's CSP).
    fig.write_html(args.output, include_plotlyjs="inline", full_html=True)
    print(f"Wrote visualization to: {args.output}")

    # If invoked from run_object_gsplat (or any other resumed wandb session),
    # log the HTML + the aligned object PLY into the parent wandb run.
    if os.environ.get("WANDB_RUN_ID"):
        try:
            import wandb
            if wandb.run is None:
                wandb.init(
                    project=os.environ.get("WANDB_PROJECT", "3dmoma_pipeline"),
                    id=os.environ["WANDB_RUN_ID"],
                    resume="allow",
                )
            payload = {}
            # Choose wandb keys + which PCD to log depending on alignment mode.
            #  - default (post-align): log extra_xyz (the aligned object PLY)
            #    under sim3/object_pcd_aligned + sim3/alignment_viz.
            #  - --pre-align: log points_xyz (object's own VGGT sparse_ba points)
            #    under sim3/object_pcd_pre_align + sim3/object_pre_align_viz.
            if args.pre_align:
                pcd_key = "sim3/object_pcd_pre_align"
                viz_key = "sim3/object_pre_align_viz"
                artifact_prefix = "object_pre_align_viz"
                pcd_xyz, pcd_rgb = points_xyz, points_rgb
            else:
                pcd_key = "sim3/object_pcd_aligned"
                viz_key = "sim3/alignment_viz"
                artifact_prefix = "alignment_viz"
                pcd_xyz, pcd_rgb = extra_xyz, extra_rgb

            if pcd_xyz is not None and pcd_xyz.size > 0:
                try:
                    if pcd_rgb is not None and pcd_rgb.size > 0 and pcd_rgb.shape[0] == pcd_xyz.shape[0]:
                        arr = np.concatenate([pcd_xyz, pcd_rgb.astype(np.float32)], axis=1).astype(np.float32)
                    else:
                        arr = pcd_xyz.astype(np.float32)
                    payload[pcd_key] = wandb.Object3D(arr)
                except Exception as e:
                    print(f"[plot_sparse_model] wandb.Object3D failed: {e}")
            try:
                with open(args.output) as f:
                    payload[viz_key] = wandb.Html(f.read())
            except Exception as e:
                print(f"[plot_sparse_model] wandb.Html failed for {args.output}: {e}")
            if payload:
                wandb.log(payload)
                print(f"[plot_sparse_model] Logged {list(payload)} to wandb run {os.environ['WANDB_RUN_ID']}.")
            # Also persist the HTML as a versioned wandb Artifact so it can be
            # downloaded/linked to other runs, separate from the inline media.
            try:
                if os.path.isfile(args.output):
                    art_name = f"{artifact_prefix}_{(wandb.run.name or wandb.run.id).replace('/', '_')}"
                    art = wandb.Artifact(name=art_name, type="visualization")
                    art.add_file(args.output, name=os.path.basename(args.output))
                    wandb.log_artifact(art)
                    print(f"[plot_sparse_model] Logged artifact {art_name} ({os.path.basename(args.output)}).")
            except Exception as e:
                print(f"[plot_sparse_model] wandb.log_artifact failed: {e}")
        except Exception as e:
            print(f"[plot_sparse_model] wandb logging skipped ({e}).")


if __name__ == "__main__":
    main()
