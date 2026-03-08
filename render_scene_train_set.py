import os
import argparse
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm
from nerfbaselines import load_checkpoint
from processing_utils.scene_render_utils import load_colmap_cameras, make_camera, render_frame


def _make_collage_frame(left_rgb, right_rgb, border=50, border_color=(200, 200, 200)):
    """Place two RGB frames side-by-side with a vertical border strip, returns PIL Image."""
    left  = np.array(left_rgb)
    right = np.array(right_rgb)
    h = max(left.shape[0], right.shape[0])
    def _pad_h(img, target_h):
        if img.shape[0] == target_h:
            return img
        pad = np.full((target_h - img.shape[0], img.shape[1], 3), border_color, dtype=np.uint8)
        return np.vstack([img, pad])
    left  = _pad_h(left,  h)
    right = _pad_h(right, h)
    sep = np.full((h, border, 3), border_color, dtype=np.uint8)
    return Image.fromarray(np.hstack([left, sep, right]))


def render_train_set(dataset, method, out_dir, sampling_rate=1):
    """Render each training camera as a PNG."""
    image_paths = dataset['image_paths'][::sampling_rate]
    cameras     = dataset['cameras'][::sampling_rate]
    for i, image_path in enumerate(tqdm(image_paths, desc="Train set")):
        cam = cameras[i]
        camera = make_camera(cam.poses, cam.intrinsics, cam.image_sizes, cam.camera_models)
        outputs = render_frame(method, camera)
        name = os.path.basename(image_path)
        cv2.imwrite(os.path.join(out_dir, name), outputs['color'][:, :, ::-1])


_ORBIT_AXES = {
    # Per-camera axes (derived from pose)
    "camera_up":    lambda R: -R[:, 1],   # image-up: -Y_cam (good when camera looks horizontally in Y-up world)
    "camera_right": lambda R:  R[:, 0],   # image-right: +X_cam (good when camera looks down and image-right = world-vertical)
    "camera_fwd":   lambda R:  R[:, 2],   # camera forward: +Z_cam (produces a roll/spin, usually not useful)
    # Fixed world axes (independent of camera pose)
    "world_x": lambda R: np.array([1., 0., 0.]),
    "world_y": lambda R: np.array([0., 1., 0.]),
    "world_z": lambda R: np.array([0., 0., 1.]),
}


def _orbit_poses(pose, n_frames, radius, half_angle_deg, orbit_axis="camera_up"):
    """Generate orbit cam-to-world poses sweeping ±half_angle_deg around a configurable axis.

    The camera pivots about a focal point `radius` units along its forward axis,
    always looking back at the focal point (look-at orbit → visible parallax).

    Args:
        pose: [3, 4] cam-to-world matrix
        n_frames: number of poses to generate
        radius: distance from camera to focal point (half the orbit diameter)
        half_angle_deg: sweep extent in degrees on each side
        orbit_axis: one of camera_up / camera_right / camera_fwd / world_x / world_y / world_z

    Returns:
        List of [3, 4] cam-to-world arrays
    """
    pose44 = np.eye(4)
    pose44[:3, :] = pose

    R_orig = pose44[:3, :3]
    t_orig = pose44[:3, 3]

    forward = R_orig[:, 2]          # camera +Z points into scene (OpenCV convention)
    cam_up  = -R_orig[:, 1]         # image-up direction in world space

    axis_fn = _ORBIT_AXES.get(orbit_axis)
    if axis_fn is None:
        raise ValueError(f"Unknown orbit_axis '{orbit_axis}'. Choose from: {list(_ORBIT_AXES)}")
    rot_axis = axis_fn(R_orig)
    rot_axis = rot_axis / np.linalg.norm(rot_axis)

    # Place focal point at the same height as the camera (project forward onto the
    # plane perpendicular to rot_axis so the orbit stays at constant height).
    fwd_horiz = forward - np.dot(forward, rot_axis) * rot_axis
    norm = np.linalg.norm(fwd_horiz)
    if norm > 1e-6:
        fwd_horiz /= norm
    else:
        fwd_horiz = R_orig[:, 0]  # forward is parallel to orbit axis; fall back to right
    focal = t_orig + radius * forward

    def _rodrigues(axis, angle_rad):
        c, s = np.cos(angle_rad), np.sin(angle_rad)
        K = np.array([[       0, -axis[2],  axis[1]],
                      [ axis[2],        0, -axis[0]],
                      [-axis[1],  axis[0],        0]])
        return np.eye(3) + s * K + (1 - c) * (K @ K)

    def _look_at_c2w(eye, at, up):
        """C2W rotation for camera at `eye` looking at `at` (OpenCV: X-right, Y-down, Z-forward)."""
        fwd = at - eye
        fwd = fwd / np.linalg.norm(fwd)

        up = up / np.linalg.norm(up)

        # world up -> camera right
        right = np.cross(up, fwd)
        right = right / np.linalg.norm(right)

        # complete OpenCV basis: X=right, Y=down, Z=forward
        down = np.cross(fwd, right)
        down = down / np.linalg.norm(down)

        return np.stack([right, down, fwd], axis=1)

    # Sine sweep: 0 → +half → 0 → -half → 0 (one full cycle, loops cleanly as GIF)
    angles = half_angle_deg * np.sin(np.linspace(0, 2 * np.pi, n_frames, endpoint=False))
    poses = []
    for angle in angles:
        R_rot  = _rodrigues(rot_axis, np.deg2rad(angle))
        new_t  = focal + R_rot @ (t_orig - focal)  # translate along orbital arc
        if orbit_axis.startswith("world_"):
            new_up = rot_axis
        else:
            new_up = R_rot @ cam_up
        #new_up = R_rot @ cam_up                     # rotate up reference with camera → always ⊥ fwd, never degenerate
        new_R  = _look_at_c2w(new_t, focal, new_up)
        p = np.zeros((3, 4))
        p[:, :3] = new_R
        p[:,  3] = new_t
        poses.append(p)
    return poses


def _save_mp4_and_frames(frames_pil, out_dir, stem, suffix, save_frames, fps=5):
    mp4_path = os.path.join(out_dir, f"{stem}_{suffix}.mp4")
    w, h = frames_pil[0].size
    writer = cv2.VideoWriter(mp4_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for frame in frames_pil:
        writer.write(np.array(frame)[:, :, ::-1])  # RGB -> BGR
    writer.release()
    if save_frames:
        frames_dir = os.path.join(out_dir, f"{stem}_{suffix}_frames")
        os.makedirs(frames_dir, exist_ok=True)
        for j, frame in enumerate(frames_pil):
            frame.save(os.path.join(frames_dir, f"{j:04d}.png"))


def render_orbit_views(dataset, method, out_dir, n_frames=30, radius=3.0,
                       half_angle_deg=30.0, n_cameras=100, orbit_axis="camera_up",
                       sampling_rate=1, save_frames=False):
    """For each selected training camera, render an orbit sweep and save as an animated GIF.

    Operates on the last `n_cameras` cameras in the dataset (-1 = all), then samples
    every `sampling_rate`-th camera.
    Output: out_dir/{stem}_orbit.mp4  (and optionally {stem}_orbit_frames/)
    """
    image_paths = dataset['image_paths']
    cameras     = dataset['cameras']
    if n_cameras > 0:
        image_paths = image_paths[-n_cameras:]
        cameras     = cameras[-n_cameras:]
    image_paths = image_paths[::sampling_rate]
    cameras     = cameras[::sampling_rate]

    for i, image_path in enumerate(tqdm(image_paths, desc="Orbit")):
        cam  = cameras[i]
        stem = os.path.splitext(os.path.basename(image_path))[0]
        frames_pil = []

        for orbit_pose in _orbit_poses(cam.poses, n_frames, radius, half_angle_deg, orbit_axis):
            camera  = make_camera(orbit_pose, cam.intrinsics, cam.image_sizes, cam.camera_models)
            outputs = render_frame(method, camera)
            frames_pil.append(Image.fromarray(outputs['color']))

        _save_mp4_and_frames(frames_pil, out_dir, stem, "orbit", save_frames)


def _offset_poses(pose, n_frames, horiz_diameter, vert_diameter):
    """Generate poses that translate the camera left/right and up/down in a loop.

    The camera orientation stays fixed; only the position is offset along the image
    right ( +X_cam ) and image up ( -Y_cam ) directions. Offsets follow a smooth
    sinusoid so the resulting GIF loops cleanly.
    """
    pose44 = np.eye(4)
    pose44[:3, :] = pose

    R_orig = pose44[:3, :3]
    t_orig = pose44[:3, 3]

    right = R_orig[:, 0]
    up    = -R_orig[:, 1]

    # Smooth closed path covering ±offsets along both axes.
    xs = 0.5 * horiz_diameter * np.sin(np.linspace(0, 2 * np.pi, n_frames, endpoint=False))
    ys = 0.5 * vert_diameter  * np.cos(np.linspace(0, 2 * np.pi, n_frames, endpoint=False))

    poses = []
    for dx, dy in zip(xs, ys):
        p = np.zeros((3, 4))
        p[:, :3] = R_orig
        p[:,  3] = t_orig + dx * right + dy * up
        poses.append(p)
    return poses


def render_offset_views(dataset, method, out_dir, n_frames=30,
                        horiz_diameter=2.0, vert_diameter=2.0, n_cameras=100,
                        sampling_rate=1, save_frames=False):
    """Render GIFs by laterally offsetting the camera along image up/right axes.

    Movement spans ±horiz_diameter/2 horizontally and ±vert_diameter/2 vertically,
    producing parallax while keeping the original orientation.
    Output: out_dir/{stem}_offset.mp4  (and optionally {stem}_offset_frames/)
    """
    image_paths = dataset['image_paths']
    cameras     = dataset['cameras']
    if n_cameras > 0:
        image_paths = image_paths[-n_cameras:]
        cameras     = cameras[-n_cameras:]
    image_paths = image_paths[::sampling_rate]
    cameras     = cameras[::sampling_rate]

    for i, image_path in enumerate(tqdm(image_paths, desc="Offset")):
        cam  = cameras[i]
        stem = os.path.splitext(os.path.basename(image_path))[0]
        frames_pil = []

        for offset_pose in _offset_poses(cam.poses, n_frames, horiz_diameter, vert_diameter):
            camera  = make_camera(offset_pose, cam.intrinsics, cam.image_sizes, cam.camera_models)
            outputs = render_frame(method, camera)
            frames_pil.append(Image.fromarray(outputs['color']))

        _save_mp4_and_frames(frames_pil, out_dir, stem, "offset", save_frames)


def render_collage_views(dataset, method, out_dir, n_frames=30, radius=3.0,
                         half_angle_deg=30.0, orbit_axis="camera_up",
                         horiz_diameter=2.0, vert_diameter=2.0,
                         n_cameras=100, sampling_rate=1, save_frames=False):
    """Render orbit and offset side-by-side collage GIFs for each selected camera.

    Each frame is: orbit_render | border | offset_render.
    Output: out_dir/{stem}_collage.mp4  (and optionally {stem}_collage_frames/)
    """
    image_paths = dataset['image_paths']
    cameras     = dataset['cameras']
    if n_cameras > 0:
        image_paths = image_paths[-n_cameras:]
        cameras     = cameras[-n_cameras:]
    image_paths = image_paths[::sampling_rate]
    cameras     = cameras[::sampling_rate]

    for i, image_path in enumerate(tqdm(image_paths, desc="Collage")):
        cam  = cameras[i]
        stem = os.path.splitext(os.path.basename(image_path))[0]
        orbit_poses  = _orbit_poses(cam.poses, n_frames, radius, half_angle_deg, orbit_axis)
        offset_poses = _offset_poses(cam.poses, n_frames, horiz_diameter, vert_diameter)
        frames_pil = []
        for orbit_pose, offset_pose in zip(orbit_poses, offset_poses):
            orbit_rgb  = render_frame(method, make_camera(orbit_pose,  cam.intrinsics, cam.image_sizes, cam.camera_models))['color']
            offset_rgb = render_frame(method, make_camera(offset_pose, cam.intrinsics, cam.image_sizes, cam.camera_models))['color']
            frames_pil.append(_make_collage_frame(orbit_rgb, offset_rgb))

        _save_mp4_and_frames(frames_pil, out_dir, stem, "collage", save_frames)


def main(args):
    dataset   = load_colmap_cameras(args.colmap_dir, images_dir=args.images_dir)
    train_out  = os.path.join(args.out_dir, "train_renders")
    orbit_out  = os.path.join(args.out_dir, "orbit_gifs")
    offset_out = os.path.join(args.out_dir, "offset_gifs")
    collage_out = os.path.join(args.out_dir, "collages") if not args.no_collage else None

    if not args.skip_train:
        os.makedirs(train_out, exist_ok=True)
    if args.orbit_frames > 0:
        os.makedirs(orbit_out, exist_ok=True)
    if args.offset_frames > 0:
        os.makedirs(offset_out, exist_ok=True)
    if collage_out and args.orbit_frames > 0 and args.offset_frames > 0:
        os.makedirs(collage_out, exist_ok=True)

    with load_checkpoint(args.checkpoint, backend='python') as (method, _):
        if not args.skip_train:
            render_train_set(dataset, method, train_out, sampling_rate=args.sampling_rate)
        if args.orbit_frames > 0:
            render_orbit_views(
                dataset, method, orbit_out,
                n_frames=args.orbit_frames,
                radius=args.orbit_radius,
                half_angle_deg=args.orbit_angle,
                n_cameras=args.last_n,
                orbit_axis=args.orbit_axis,
                sampling_rate=args.sampling_rate,
                save_frames=args.save_frames,
            )
        if args.offset_frames > 0:
            render_offset_views(
                dataset, method, offset_out,
                n_frames=args.offset_frames,
                horiz_diameter=args.offset_horiz,
                vert_diameter=args.offset_vert,
                n_cameras=args.last_n,
                sampling_rate=args.sampling_rate,
                save_frames=args.save_frames,
            )
        if collage_out and args.orbit_frames > 0 and args.offset_frames > 0:
            render_collage_views(
                dataset, method, collage_out,
                n_frames=args.orbit_frames,
                radius=args.orbit_radius,
                half_angle_deg=args.orbit_angle,
                orbit_axis=args.orbit_axis,
                horiz_diameter=args.offset_horiz,
                vert_diameter=args.offset_vert,
                n_cameras=args.last_n,
                sampling_rate=args.sampling_rate,
                save_frames=args.save_frames,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render all training images from a nerfbaselines checkpoint.")
    parser.add_argument("--colmap_dir", required=True, help="Path to colmap model dir (containing sparse/)")
    parser.add_argument("--checkpoint", required=True, help="Path to nerfbaselines checkpoint")
    parser.add_argument("--out_dir", required=True, help="Base output directory; renders go to train_renders/ and orbit_gifs/ subdirs")
    parser.add_argument("--images_dir", default=None, help="Path to source images directory (needed by load_colmap_dataset)")
    parser.add_argument("--skip_train", action="store_true", help="Skip render_train_set; run orbit only")
    parser.add_argument("--orbit_frames", type=int, default=0, help="Number of frames per orbit GIF (0 = disabled)")
    parser.add_argument("--last_n", type=int, default=100, help="Use the last N cameras for orbit and offset GIFs (-1 = all)")
    parser.add_argument("--orbit_radius", type=float, default=3.0, help="Distance from camera to focal point (half the 6-unit diameter)")
    parser.add_argument("--orbit_angle", type=float, default=30.0, help="Half-sweep angle in degrees (orbit spans ±this value)")
    parser.add_argument("--orbit_axis", default="camera_up",
                        choices=list(_ORBIT_AXES),
                        help="Axis to orbit around. camera_up=-R[:,1] (default), camera_right=R[:,0], "
                             "world_y/world_z/world_x for fixed world axes. "
                             "If orbit sweeps vertically, try camera_right or world_y/world_z.")
    parser.add_argument("--offset_frames", type=int, default=0, help="Number of frames per offset GIF (0 = disabled)")
    parser.add_argument("--offset_horiz", type=float, default=2.0, help="Full horizontal diameter of the translation sweep")
    parser.add_argument("--offset_vert", type=float, default=2.0, help="Full vertical diameter of the translation sweep")
    parser.add_argument("--sampling_rate", type=int, default=1, help="Use every Nth camera (1 = all cameras, 2 = every other, etc.)")
    parser.add_argument("--no_collage", action="store_true", help="Disable orbit/offset side-by-side collage GIFs")
    parser.add_argument("--save_frames", action="store_true", help="Also save individual frames as PNGs alongside each GIF")
    main(parser.parse_args())
