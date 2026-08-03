"""
Camera-delta novel view synthesis: scene + object (+ optional robot) at perturbed camera poses.

Applies 6-element [tx, ty, tz, rx, ry, rz] camera deltas to scene poses, renders
composed scene + object (+ optional robot), outputs per-frame images and videos.

Usage:
    CUDA_HOME=/lusr/cuda-12.1.1 PATH=/lusr/cuda-12.1.1/bin:$PATH \\
      /data/sateesh/miniconda3/bin/conda run -n gsplat_wg \\
      python render_cam_delta_nvs.py --config config_cam_delta_nvs.yaml
"""

import json
import os
import shutil
import subprocess

import cv2
import h5py
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from tqdm import tqdm
from nerfbaselines import load_checkpoint

from processing_utils.gsplat_path_utils import configure_vendored_gsplat_paths

configure_vendored_gsplat_paths()

from processing_utils.scene_render_utils import load_colmap_cameras, make_camera, render_frame
from processing_utils.object_render_utils import (
    load_runner,
    get_intrinsics,
    render_single_pose_raw,
    composite_frame,
    save_mp4_and_frames,
    log_video_to_wandb,
)
from processing_utils.compose_utils import (
    compute_T_WO,
    derive_object_pose,
    render_composed_frame_with_depth,
    build_pose_dict,
    get_robot_frames,
    composite_robot,
    composite_with_depth,
)
from processing_utils.h5_writer import HDF5Writer
from processing_utils.ik_utils import call_ik_pipeline
from processing_utils.config_utils import load_config_and_args

def format_delta_label(delta):
    """Format a delta [dx, dy, dz, yaw] as a string label.

    Example: [0.1, 0.0, 0.0, 0.2] -> "0.1_0_0_0.2"
    """
    parts = []
    for v in delta:
        v = round(v, 4)
        if v == 0:
            v = 0.0          # canonicalize -0.0 -> 0.0
        parts.append(str(int(v)) if v == int(v) else str(v))
    return "_".join(parts)


def find_robot_delta_dir(robot_demo_dir, base_delta, tol=1e-3):
    """Find the matching robot subdir by exact name, then fuzzy numeric match."""
    if base_delta is None or robot_demo_dir is None:
        return None
    label = format_delta_label(base_delta)
    exact = os.path.join(robot_demo_dir, label)
    if os.path.isdir(exact):
        return exact
    # Fuzzy: parse existing dirs as float vectors and pick closest
    target = np.array(base_delta, dtype=float)
    best_dir, best_dist = None, float("inf")
    try:
        for entry in os.scandir(robot_demo_dir):
            if not entry.is_dir():
                continue
            parts = entry.name.split("_")
            if len(parts) != len(target):
                continue
            try:
                vec = np.array([float(p) for p in parts])
            except ValueError:
                continue
            dist = np.max(np.abs(vec - target))
            if dist < best_dist:
                best_dist, best_dir = dist, entry.path
    except OSError:
        pass
    if best_dir is not None and best_dist <= tol:
        return best_dir
    return None


def _rsync_demo_from_efs(cfg, demo):
    """Pull this demo's prior IK outputs from EFS to local before re-running IK.

    The orchestrator moves local `out_dir` to `efs_out_dir` at the end of each
    run and deletes local (see copytree/rmtree at end of main). On the next run,
    local is empty — so IK would redo everything and the downstream compositor
    would have no robot frames to read. Rsyncing the single demo we're about to
    process restores the prior state for that demo only (avoids pulling the
    full dataset for unrelated demos).

    No-op when `efs_out_dir` is unset/equal to `out_dir`, or when EFS has no
    prior output for this demo.
    """
    efs_out_dir = cfg.get("efs_out_dir")
    out_dir = cfg.get("out_dir")
    if not efs_out_dir or not out_dir or efs_out_dir == out_dir:
        return
    rel = os.path.relpath(cfg["ik_root_out_dir"], out_dir)
    efs_demo_dir = os.path.join(efs_out_dir, rel, "rendered_robot", demo)
    if not os.path.isdir(efs_demo_dir):
        return
    local_demo_dir = os.path.join(cfg["ik_root_out_dir"], "rendered_robot", demo)
    os.makedirs(local_demo_dir, exist_ok=True)
    print(f"[INFO] rsync EFS -> local for {demo}: {efs_demo_dir} -> {local_demo_dir}", flush=True)
    subprocess.run(
        ["rsync", "-a", "--info=stats1", efs_demo_dir + "/", local_demo_dir + "/"],
        check=True,
    )


def _check_ik_output(cam_deltas_path, rendered_robot_dir, demo_names):
    """Return True if cam_deltas.json and all per-demo/delta dirs exist."""
    if not os.path.isfile(cam_deltas_path):
        return False
    with open(cam_deltas_path) as f:
        data = json.load(f)
    for bd in data.get("base_deltas", []):
        label = format_delta_label(bd)
        for demo in demo_names:
            if not os.path.isdir(os.path.join(rendered_robot_dir, demo, label)):
                return False
    return True


def apply_cam_delta(pose34, delta, scale=1.0):
    """Apply [tx, ty, tz, rx, ry, rz] delta to a 3x4 c2w pose.

    Translation [tx,ty,tz]*scale in camera-local frame, rotation [rx,ry,rz]
    Euler xyz degrees post-multiplied in camera frame.
    """
    tx, ty, tz, rx, ry, rz = delta
    R_wc = pose34[:3, :3].astype(np.float32)
    t_wc = pose34[:3, 3].astype(np.float32)

    delta_cam = np.array([tx, ty, tz], dtype=np.float32) * scale
    t_new = t_wc + R_wc @ delta_cam

    R_delta = Rotation.from_euler('xyz', [rx, ry, rz], degrees=True).as_matrix().astype(np.float32)
    R_new = R_wc @ R_delta

    pose_new = np.zeros((3, 4), dtype=np.float32)
    pose_new[:3, :3] = R_new
    pose_new[:3, 3] = t_new
    return pose_new

def process_demo(demo_name, common_frames, scene_pose_dict, obj_pose_dict,
                 cam_deltas, base_deltas, method, ref_cam,
                 runner, cfg_gsplat, K, height, width,
                 robot_demo_dir, robot_offset, has_robot,
                 frames_dir, videos_dir,
                 delta_scale, obj_alpha, robot_alpha, depth_scale,
                 use_depth, save_frames, save_videos, fps,
                 save_h5=False, source_dsets=None, h5_out_dir=None,
                 overwrite_h5=False, all_common_frames=None,
                 wandb_run=None, save_depth_npy=False, depth_maps_dir=None,
                 head_joints=None, anchor_yaw=0.0):
    """Render composed frames at camera-delta perturbed poses for one demo."""
    demo_videos_dir = os.path.join(videos_dir, demo_name) if save_videos else None

    # Build set of sampled frames for PNG/video output
    sampled_set = set(common_frames)
    wandb_videos = {}  # collect {key: (mp4_path, fps)} for single batch log

    for delta_i, cam_delta in enumerate(cam_deltas):
        # Use base_delta values for labeling, camera delta for rendering
        base_delta = base_deltas[delta_i] if delta_i < len(base_deltas) else None
        delta_label = format_delta_label(base_delta) if base_delta is not None else f"delta_{delta_i}"
        frames_pil = []

        if save_frames:
            delta_frames_dir = os.path.join(frames_dir, demo_name, delta_label)
            os.makedirs(delta_frames_dir, exist_ok=True)

        # Locate per-delta robot subdir (e.g., rendered_robot/demo_X/<dx_dy_dz>/)
        robot_delta_dir = None
        robot_delta_frames = set()
        if has_robot and robot_demo_dir is not None:
            robot_delta_dir = find_robot_delta_dir(robot_demo_dir, base_delta)
            if robot_delta_dir is not None:
                robot_delta_frames = get_robot_frames(robot_delta_dir)

        if save_h5 and robot_delta_frames:
            sorted_frames = sorted(robot_delta_frames)
            expected = set(range(sorted_frames[0], sorted_frames[-1] + 1))
            if robot_delta_frames != expected:
                missing = sorted(expected - robot_delta_frames)
                print(f"  [SKIP] {demo_name} {delta_label}: robot_delta_frames not continuous, missing: {missing}", flush=True)
                continue

        # --- HDF5 writer setup ---
        h5_writer = None
        if save_h5 and base_delta is not None:
            hj = (head_joints[delta_i]
                  if head_joints is not None and delta_i < len(head_joints)
                  else None)
            h5_writer = HDF5Writer(h5_out_dir, demo_name, base_delta, overwrite_h5,
                                   head_joints=hj, anchor_yaw=anchor_yaw)
            if h5_writer.should_skip():
                print(f"  [SKIP-H5] {demo_name} {delta_label}: h5 already complete", flush=True)
                h5_writer = None  # still render for PNG/video if needed
                if not save_frames and not save_videos:
                    continue

        # --- Determine which frames to iterate ---
        if save_h5 and h5_writer is not None:
            # # h5 mode: iterate ALL frames (no sampling)
            # # Require robot frames for every frame -- skip delta if any are missing
            # required_local = {f - robot_offset for f in all_common_frames}
            # missing = required_local - robot_delta_frames
            # if missing:
            #     print(f"  [SKIP] {demo_name} {delta_label}: {len(missing)} robot frames missing for h5, skipping delta", flush=True)
            #     h5_writer = None
            #     continue
            delta_frames = sorted(
                robot_offset + i for i in robot_delta_frames
                if robot_offset + i in scene_pose_dict
                and robot_offset + i in obj_pose_dict
            )
            if not delta_frames:
                print(f"  [SKIP] {demo_name} {delta_label}: IK produced 0 robot frames, skipping delta", flush=True)
                h5_writer = None
                continue
        elif has_robot:
            # Non-h5 robot mode: only frames present in robot dir
            if not robot_delta_frames:
                print(f"  [SKIP] {demo_name} {delta_label}: no robot dir/frames, skipping delta", flush=True)
                continue
            delta_frames = sorted(
                robot_offset + i for i in robot_delta_frames
                if robot_offset + i in scene_pose_dict
                and robot_offset + i in obj_pose_dict
            )
            if not delta_frames:
                print(f"  [SKIP] {demo_name} {delta_label}: no frames with pose coverage", flush=True)
                continue
            # Robot frames have their own spacing; include all for PNG/video
            sampled_set = set(delta_frames)
        else:
            delta_frames = common_frames

        # --- Open h5 file ---
        if h5_writer is not None:
            gen_start = delta_frames[0] - robot_offset
            gen_end = delta_frames[-1] + 1 - robot_offset
            try:
                h5_writer.open(source_dsets, gen_start, gen_end, height, width)
            except Exception as e:
                print(f"  [ERROR] {demo_name} {delta_label}: failed to open h5: {e}", flush=True)
                h5_writer = None

        try:
            _pose_logged = False
            for frame_idx in tqdm(delta_frames, desc=f"  {demo_name} {delta_label}", leave=False):
                # Get original poses
                scene_c2w = scene_pose_dict[frame_idx]
                obj_c2w = obj_pose_dict[frame_idx]

                # Compute T_WO from original (unperturbed) poses
                T_WC = np.eye(4)
                T_WC[:3, :] = scene_c2w[:3, :]
                T_OC = obj_c2w.astype(np.float64)
                T_WO = compute_T_WO(T_WC, T_OC)

                # Apply camera delta to scene pose
                perturbed_pose34 = apply_cam_delta(scene_c2w[:3, :], cam_delta, delta_scale)

                # Log poses passed to scene gsplat (first frame per delta, plus every frame concise)
                np.set_printoptions(precision=4, suppress=True)
                if not _pose_logged:
                    print(f"\n[POSE-LOG] demo={demo_name} delta_label={delta_label} "
                          f"cam_delta={np.asarray(cam_delta)} delta_scale={delta_scale}", flush=True)
                    print(f"[POSE-LOG] frame={frame_idx} scene_c2w (original, 3x4):\n{scene_c2w[:3, :]}", flush=True)
                    print(f"[POSE-LOG] frame={frame_idx} perturbed_pose34 -> scene gsplat:\n{perturbed_pose34}", flush=True)
                    _pose_logged = True
                else:
                    t_orig = scene_c2w[:3, 3]
                    t_pert = perturbed_pose34[:3, 3]
                    print(f"[POSE-LOG] demo={demo_name} delta_label={delta_label} frame={frame_idx} "
                          f"t_orig={t_orig} t_pert={t_pert} dt={t_pert - t_orig}", flush=True)

                # Always render with depth for composed depth map
                scene_bgr, scene_depth, obj_rgb, obj_alpha_arr, obj_depth = \
                    render_composed_frame_with_depth(
                        method, ref_cam, perturbed_pose34,
                        runner, cfg_gsplat, K, height, width, T_WO)

                scene_depth_scaled = scene_depth / depth_scale
                obj_depth_scaled = obj_depth / depth_scale

                # Track robot mask for h5 output
                cur_robot_mask = np.zeros((height, width), dtype=np.uint8)

                # Render composed frame (with or without robot)
                if has_robot and robot_delta_dir is not None:
                    local_robot_idx = frame_idx - robot_offset
                    robot_bgr = None
                    if local_robot_idx in robot_delta_frames:
                        robot_path = os.path.join(robot_delta_dir, f"{local_robot_idx:06d}.png")
                        robot_bgr = cv2.imread(robot_path)

                    # Resize robot images to match scene resolution if needed
                    if robot_bgr is not None and (robot_bgr.shape[0] != height or robot_bgr.shape[1] != width):
                        robot_bgr = cv2.resize(robot_bgr, (width, height), interpolation=cv2.INTER_AREA)

                    if robot_bgr is not None and use_depth:
                        mask_path = os.path.join(robot_delta_dir, f"{local_robot_idx:06d}_robot_mask.npy")
                        cur_robot_mask = np.load(mask_path)
                        depth_path = os.path.join(robot_delta_dir, f"{local_robot_idx:06d}_depth.npy")
                        robot_depth = np.load(depth_path)
                        if cur_robot_mask.shape != (height, width):
                            cur_robot_mask = cv2.resize(cur_robot_mask, (width, height), interpolation=cv2.INTER_NEAREST)
                        if robot_depth.shape != (height, width):
                            robot_depth = cv2.resize(robot_depth, (width, height), interpolation=cv2.INTER_NEAREST)

                        result_bgr, composed_depth = composite_with_depth(
                            scene_bgr, scene_depth_scaled,
                            obj_rgb, obj_alpha_arr, obj_depth_scaled,
                            robot_bgr, cur_robot_mask, robot_depth,
                            obj_alpha, robot_alpha)

                    elif robot_bgr is not None:
                        merged_bgr = composite_frame(obj_rgb, obj_alpha_arr, scene_bgr)
                        mask_path = os.path.join(robot_delta_dir, f"{local_robot_idx:06d}_robot_mask.npy")
                        cur_robot_mask = np.load(mask_path)
                        if cur_robot_mask.shape != (height, width):
                            cur_robot_mask = cv2.resize(cur_robot_mask, (width, height), interpolation=cv2.INTER_NEAREST)
                        result_bgr = composite_robot(merged_bgr, robot_bgr, robot_alpha, cur_robot_mask)
                        alpha_2d = obj_alpha_arr[..., 0]
                        composed_depth = np.where(alpha_2d > 0, obj_depth_scaled, scene_depth_scaled)
                    else:
                        result_bgr = composite_frame(obj_rgb, obj_alpha_arr, scene_bgr)
                        alpha_2d = obj_alpha_arr[..., 0]
                        composed_depth = np.where(alpha_2d > 0, obj_depth_scaled, scene_depth_scaled)
                else:
                    result_bgr = composite_frame(obj_rgb, obj_alpha_arr, scene_bgr)
                    alpha_2d = obj_alpha_arr[..., 0]
                    composed_depth = np.where(alpha_2d > 0, obj_depth_scaled, scene_depth_scaled)

                # --- Write to h5 ---
                if h5_writer is not None:
                    local_idx = frame_idx - robot_offset - gen_start
                    rgb_uint8 = result_bgr[:, :, ::-1]  # BGR -> RGB
                    h5_writer.write_frame(local_idx, rgb_uint8)
                    source_idx = frame_idx - robot_offset
                    h5_writer.write_ee_pose(local_idx, source_dsets["left"][source_idx],
                                            base_delta)

                # --- Depth visualization ---
                depth_valid = composed_depth[composed_depth > 0]
                if len(depth_valid) > 0:
                    d_min, d_max = np.percentile(depth_valid, [2, 98])
                    depth_norm = np.clip((composed_depth - d_min) / (d_max - d_min + 1e-6), 0, 1)
                else:
                    depth_norm = np.zeros_like(composed_depth)
                depth_viz = cv2.applyColorMap((depth_norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
                depth_viz[composed_depth <= 0] = 0  # black for invalid

                # --- Save frames (only for sampled frames) ---
                if save_frames and frame_idx in sampled_set:
                    local_idx_png = frame_idx - robot_offset
                    cv2.imwrite(os.path.join(delta_frames_dir, f"{local_idx_png:06d}.jpg"), result_bgr,
                                [cv2.IMWRITE_JPEG_QUALITY, 90])
                    cv2.imwrite(os.path.join(delta_frames_dir, f"{local_idx_png:06d}_depth_viz.jpg"), depth_viz,
                                [cv2.IMWRITE_JPEG_QUALITY, 85])
                    # scene only (gsplat scene)
                    cv2.imwrite(os.path.join(delta_frames_dir, f"{local_idx_png:06d}_scene.jpg"), scene_bgr,
                                [cv2.IMWRITE_JPEG_QUALITY, 90])
                    # object only — RGBA: BGR + alpha as 4th channel (premultiplied by alpha)
                    obj_bgr = obj_rgb[:, :, ::-1] if obj_rgb.shape[-1] == 3 else obj_rgb[:, :, [2,1,0]]
                    obj_alpha_2d = (obj_alpha_arr[..., 0] * 255).astype(np.uint8) \
                        if obj_alpha_arr.ndim == 3 else (obj_alpha_arr * 255).astype(np.uint8)
                    obj_rgba = np.dstack([obj_bgr, obj_alpha_2d])
                    cv2.imwrite(os.path.join(delta_frames_dir, f"{local_idx_png:06d}_object.png"), obj_rgba)

                # --- Save raw composed depth as .npy ---
                if save_depth_npy and frame_idx in sampled_set and depth_maps_dir is not None:
                    local_idx_npy = frame_idx - robot_offset
                    demo_depth_dir = os.path.join(depth_maps_dir, demo_name, delta_label)
                    os.makedirs(demo_depth_dir, exist_ok=True)
                    np.save(os.path.join(demo_depth_dir, f"{local_idx_npy:06d}_depth.npy"),
                            composed_depth.astype(np.float32))

                # Collect for video (only for sampled frames)
                if frame_idx in sampled_set:
                    frames_pil.append(Image.fromarray(result_bgr[:, :, ::-1]))

            # Save per-delta video
            if save_videos and frames_pil:
                os.makedirs(demo_videos_dir, exist_ok=True)
                mp4_path = save_mp4_and_frames(
                    frames_pil, demo_videos_dir, demo_name, delta_label,
                    save_frames=False, fps=fps)
                print(f"  [INFO] Saved {mp4_path}", flush=True)
                if wandb_run is not None:
                    wandb_videos[f"{demo_name}/{delta_label}"] = (mp4_path, fps)

        finally:
            if h5_writer is not None:
                h5_writer.close()

    # Log all videos for this demo in one wandb step (no per-video step slider)
    if wandb_run is not None and wandb_videos:
        import wandb as _wandb
        import imageio
        log_dict = {}
        for key, (mp4_path, vid_fps) in wandb_videos.items():
            reader = imageio.get_reader(mp4_path)
            frames_rgb = []
            for frame in reader:
                h, w = frame.shape[:2]
                small = cv2.resize(frame, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
                frames_rgb.append(small)
            reader.close()
            arr = np.stack(frames_rgb).transpose(0, 3, 1, 2)
            log_dict[key] = _wandb.Video(arr, fps=vid_fps, format="mp4")
        wandb_run.log(log_dict)
        print(f"  [INFO] Logged {len(log_dict)} videos to wandb for {demo_name}", flush=True)

    # Save which deltas were used. If the file already exists (re-run for the
    # same demo folder), merge with the prior record and dedupe rows so meta
    # state accumulates instead of being clobbered.
    deltas_dir = os.path.join(os.path.dirname(frames_dir), "cam_deltas", demo_name)
    os.makedirs(deltas_dir, exist_ok=True)
    deltas_npy_path = os.path.join(deltas_dir, "cam_deltas.npy")
    new_arr = np.array(cam_deltas)
    if os.path.isfile(deltas_npy_path):
        try:
            prev_arr = np.load(deltas_npy_path)
            if prev_arr.ndim == new_arr.ndim and (
                    new_arr.size == 0 or prev_arr.shape[1:] == new_arr.shape[1:]):
                combined = np.concatenate(
                    [prev_arr, new_arr], axis=0
                ) if new_arr.size else prev_arr
                # Row-dedupe with rounding so float jitter doesn't defeat it.
                _, idx = np.unique(np.round(combined, 6), axis=0, return_index=True)
                new_arr = combined[np.sort(idx)]
                print(f"  [INFO] {demo_name}: merged {len(prev_arr)} prior + "
                      f"{len(cam_deltas)} new -> {len(new_arr)} cam_deltas",
                      flush=True)
            else:
                print(f"  [WARN] {deltas_npy_path}: shape mismatch with new deltas; "
                      f"overwriting", flush=True)
        except (OSError, ValueError) as e:
            print(f"  [WARN] {deltas_npy_path}: could not merge ({e}); overwriting",
                  flush=True)
    np.save(deltas_npy_path, new_arr)


def main():
    cfg = load_config_and_args()

    print("[INFO] Config:", flush=True)
    for k, v in cfg.items():
        print(f"  {k}: {v}", flush=True)

    if "sim3_json" not in cfg:
        raise SystemExit(
            "config is missing `sim3_json`. Add the path to the dataset's "
            "fitted Sim3 JSON (e.g. `sim3_json: <processed_root>/sim3.json`)."
        )
    import sim3_io
    sim3_io.set_active(cfg["sim3_json"])
    print(f"[INFO] Sim3 loaded from {cfg['sim3_json']}", flush=True)

    # Wandb init
    wandb_run = None
    if cfg.get("wandb_project"):
        import wandb
        if cfg.get("wandb_run_name"):
            run_name = cfg["wandb_run_name"]
        elif cfg.get("demo_names"):
            run_name = f"{os.path.basename(cfg['out_dir'])}_{cfg['demo_names'][0]}"
        else:
            run_name = os.path.basename(cfg["out_dir"])
        wandb_run = wandb.init(
            project=cfg["wandb_project"],
            name=run_name,
            id=cfg.get("wandb_run_id") or None,
            resume="allow",
            group=cfg.get("wandb_group") or None,
            job_type=cfg.get("wandb_job_type") or None,
            config=cfg,
        )
        print(f"[INFO] wandb run: {wandb_run.url}", flush=True)

    # Load demo frame boundaries first (needed for IK pipeline call)
    with open(cfg["start_stop_json"]) as f:
        start_stop = json.load(f)

    # Build parallel lists (ckpt / poses / data_dir) of the objects to composite.
    # Supports either:
    #   object_sources: [{object_ckpt, object_data_dir, object_poses}, ...]
    # or the flat scalar/list form:
    #   object_ckpt, object_data_dir, object_poses
    def _as_list(x):
        return list(x) if isinstance(x, (list, tuple)) else [x]

    if cfg.get("object_sources"):
        sources = cfg["object_sources"]
        object_ckpts     = [s["object_ckpt"]     for s in sources]
        object_poses_list = [s["object_poses"]    for s in sources]
        object_data_dirs = [s["object_data_dir"] for s in sources]
    else:
        object_ckpts = _as_list(cfg["object_ckpt"])
        object_poses_list = _as_list(cfg["object_poses"])
        object_data_dirs = _as_list(cfg["object_data_dir"])
    assert len(object_ckpts) == len(object_poses_list) == len(object_data_dirs), (
        f"object_ckpt ({len(object_ckpts)}), object_poses ({len(object_poses_list)}), "
        f"object_data_dir ({len(object_data_dirs)}) must have matching lengths")
    print(f"[INFO] {len(object_ckpts)} object(s) configured", flush=True)

    # Load all object pose dicts up front; used both for demo selection and rendering.
    print("[INFO] Loading object poses...", flush=True)
    obj_pose_dicts = [build_pose_dict(p) for p in object_poses_list]
    obj_pose_frame_sets = [set(pd.keys()) for pd in obj_pose_dicts]
    for i, (p, pd) in enumerate(zip(object_poses_list, obj_pose_dicts)):
        print(f"[INFO]   obj[{i}] {len(pd)} frames ({p})", flush=True)

    def _find_obj_idx_for_demo(demo):
        """Return the index of the first obj pose file with a frame in this demo's
        manipulation range [man_start, man_end), or None if none registered."""
        if demo not in start_stop:
            return None
        demo_range = range(int(start_stop[demo][0]), int(start_stop[demo][1]))
        demo_frames = set(demo_range)
        for i, fs in enumerate(obj_pose_frame_sets):
            if demo_frames & fs:
                return i
        return None

    if cfg["demo_names"]:
        demo_names = cfg["demo_names"]
    else:
        demo_names = [d for d in start_stop if _find_obj_idx_for_demo(d) is not None]
        print(f"[INFO] demo_names not provided; auto-selected {len(demo_names)} "
              f"demos registered in at least one object pose file", flush=True)

    # Drop any demos whose manipulation frame range doesn't intersect any
    # object pose npz: the sampler+IK would skip them silently and the
    # downstream save_h5 assertion ("robot_dir must exist") would then
    # crash the whole renderer. Filter up front so the run completes
    # cleanly with whatever subset has data.
    _orig_demos = list(demo_names)
    demo_names = [d for d in _orig_demos if _find_obj_idx_for_demo(d) is not None]
    _skipped = [d for d in _orig_demos if d not in demo_names]
    if _skipped:
        print(f"[INFO] Skipping {len(_skipped)} demo(s) with no object pose "
              f"registration: {_skipped}", flush=True)
    if not demo_names:
        print("[INFO] No demos remain after object-pose filtering; nothing "
              "to do.", flush=True)
        return

    # The unified IK variant does its own sampling (no upstream cam_deltas_json).
    # Seed empty per-demo deltas and let the post-IK loading step below
    # populate them from each rendered_robot/{demo}/cam_deltas.json.
    ik_variant = str(cfg.get("ik_variant", "rpc" if cfg.get("use_rpc", True) else "classic")).lower()
    if ik_variant == "unified":
        assert cfg.get("render_robot", False), \
            "ik_variant=unified requires render_robot=true"
        per_demo_deltas = {d: {"cam_deltas": [], "base_deltas": []} for d in demo_names}
        cam_deltas = None
        base_deltas = None
        print(f"[INFO] ik_variant=unified: skipping cam_deltas_json load "
              f"(unified pipeline generates samples for {len(per_demo_deltas)} demos)",
              flush=True)
        deltas_data = None
    else:
        # Load camera deltas and base deltas -- detect flat vs per-demo format
        with open(cfg["cam_deltas_json"]) as f:
            deltas_data = json.load(f)

    # Optional in-process sim-frame → COLMAP-frame conversion of sampler output.
    # Lets a single renderer invocation consume sampler_dir/perturbed_cam_deltas.json
    # directly; the post-processor's sibling base_delta_ik_perturbed.json provides
    # per-sample cam_pos_local/cam_quat_local.
    if ik_variant != "unified" and cfg.get("cam_deltas_post_process", False):
        from colmap_deltas_from_sampler import postprocess_cam_deltas_to_colmap
        if "cam_deltas" in deltas_data:
            raise SystemExit(
                "cam_deltas_post_process=true requires per-demo cam_deltas_json "
                "(sampler output); got flat-format JSON with no per-sample sim poses."
            )
        sampler_dir = os.path.dirname(os.path.abspath(cfg["cam_deltas_json"]))
        base_path = os.path.join(sampler_dir, "base_delta_ik_perturbed.json")
        if not os.path.isfile(base_path):
            raise SystemExit(
                f"cam_deltas_post_process=true but sibling base_delta_ik_perturbed.json "
                f"not found next to cam_deltas_json ({base_path}). Point cam_deltas_json "
                f"at the sampler output directory or disable the flag."
            )
        with open(base_path) as f:
            base_data = json.load(f)
        frame_to_c2w = build_pose_dict(cfg["scene_poses"])
        postprocess_cam_deltas_to_colmap(
            deltas_data, base_data, frame_to_c2w, start_stop,
            delta_scale=float(cfg["delta_scale"]),
            ref_frame_key=cfg.get("cam_deltas_ref_frame", "man_start"),
        )
        os.makedirs(cfg["out_dir"], exist_ok=True)
        audit_path = os.path.join(cfg["out_dir"], "perturbed_cam_deltas_colmap.json")
        with open(audit_path, "w") as f:
            json.dump(deltas_data, f, indent=2)
        print(f"[INFO] cam_deltas_post_process: wrote colmap-frame deltas -> {audit_path}",
              flush=True)
        cfg["cam_deltas_already_colmap"] = True

    if ik_variant == "unified":
        # per_demo_deltas already seeded empty; unified generates samples below.
        pass
    elif "cam_deltas" in deltas_data:
        # Flat format: same deltas for all demos
        per_demo_deltas = None
        cam_deltas = np.array(deltas_data["cam_deltas"])
        base_deltas = np.array(deltas_data.get("base_deltas", []))
        print(f"[INFO] Loaded {len(cam_deltas)} camera deltas (flat format)", flush=True)
    else:
        # Per-demo format: {demo_name: {cam_deltas, base_deltas, centroid_world, ...}}
        per_demo_deltas = deltas_data
        cam_deltas = None
        base_deltas = None
        demo_keys = list(per_demo_deltas.keys())
        n_deltas = len(per_demo_deltas[demo_keys[0]].get("cam_deltas", []))
        print(f"[INFO] Loaded per-demo deltas for {len(demo_keys)} demos "
              f"({n_deltas} deltas each, per-demo format)", flush=True)

    # Subsample deltas if max_deltas is set (skipped for unified — num_samples lives in unified config)
    max_deltas = cfg.get("max_deltas") if ik_variant != "unified" else None
    if max_deltas:
        if per_demo_deltas is not None:
            for demo_key in per_demo_deltas:
                cd = per_demo_deltas[demo_key].get("cam_deltas", [])
                bd = per_demo_deltas[demo_key].get("base_deltas", [])
                items = cd if cd else bd
                if len(items) > max_deltas:
                    n_orig = len(items)
                    indices = np.linspace(0, n_orig - 1, max_deltas, dtype=int).tolist()
                    # Subsample every per-sample list (head_joints etc.), not
                    # just cam/base — otherwise the IK pipeline pairs subsampled
                    # base_deltas with unsliced head_joints positionally.
                    for key, val in list(per_demo_deltas[demo_key].items()):
                        if isinstance(val, list) and len(val) == n_orig:
                            per_demo_deltas[demo_key][key] = [val[i] for i in indices]
            print(f"[INFO] Subsampled to {max_deltas} deltas per demo", flush=True)
        else:
            if len(cam_deltas) > max_deltas:
                indices = np.linspace(0, len(cam_deltas) - 1, max_deltas, dtype=int).tolist()
                cam_deltas = cam_deltas[indices]
                if len(base_deltas) > 0:
                    base_deltas = base_deltas[indices]
                print(f"[INFO] Subsampled to {max_deltas} deltas", flush=True)

    # IK pipeline: render robot images before synthesis
    cfg.setdefault("ik_root_out_dir", os.path.join(cfg["out_dir"], "robot_renderings"))
    if cfg.get("render_robot", False):
        if ik_variant != "unified":
            assert cfg.get("ik_data_dir"), "ik_data_dir is required when render_robot=True"
        assert cfg.get("ik_conda_env"), "ik_conda_env is required when render_robot=True"
        os.makedirs(cfg["ik_root_out_dir"], exist_ok=True)

        if ik_variant == "unified":
            # Unified sampler+IK: one subprocess for all demos; then load each
            # demo's rendered_robot/{demo}/cam_deltas.json (colmap-frame).
            rendered_robot_dir = os.path.join(cfg["ik_root_out_dir"], "rendered_robot")
            if not cfg.get("ik_overwrite", False):
                for demo in demo_names:
                    _rsync_demo_from_efs(cfg, demo)
            call_ik_pipeline(cfg, demo_names)
            print(f"[INFO] Unified IK pipeline completed for {len(demo_names)} demos", flush=True)

            for demo in demo_names:
                demo_cam_deltas_path = os.path.join(rendered_robot_dir, demo, "cam_deltas.json")
                if not os.path.isfile(demo_cam_deltas_path):
                    print(f"[WARN] {demo}: unified output missing {demo_cam_deltas_path}", flush=True)
                    continue
                with open(demo_cam_deltas_path) as f:
                    ik_data = json.load(f)
                per_demo_deltas[demo]["cam_deltas"]  = ik_data.get("cam_deltas", [])
                per_demo_deltas[demo]["base_deltas"] = ik_data.get("base_deltas", [])
                if "head_joints" in ik_data:
                    per_demo_deltas[demo]["head_joints"] = ik_data["head_joints"]
                # anchor_sim source order:
                #   1) per-demo cam_deltas.json — written by
                #      sample_and_ik_postprocess.write_per_demo_colmap_cam_deltas_json
                #      (newer runs, post fix)
                #   2) upstream perturbed_cam_deltas.json in out_dir / efs_out_dir
                #      (backward-compat for already-generated runs)
                # HDF5Writer needs this for the obs/left rebase fix
                # (R_yaw(-anchor_yaw) world->old-base rotation).
                if "anchor_sim" in ik_data:
                    per_demo_deltas[demo]["anchor_sim"] = ik_data["anchor_sim"]
                if "anchor_sim" not in per_demo_deltas[demo]:
                    for d in (cfg.get("out_dir"), cfg.get("efs_out_dir")):
                        if not d:
                            continue
                        pcd_path = os.path.join(d, "perturbed_cam_deltas.json")
                        if not os.path.isfile(pcd_path):
                            continue
                        try:
                            with open(pcd_path) as g:
                                upstream = json.load(g)
                            if demo in upstream and "anchor_sim" in upstream[demo]:
                                per_demo_deltas[demo]["anchor_sim"] = upstream[demo]["anchor_sim"]
                                break
                        except Exception as _e:
                            print(f"[WARN] {demo}: failed to read anchor_sim from {pcd_path}: {_e}", flush=True)
                src = "per-demo" if "anchor_sim" in ik_data else (
                    "upstream-pcd" if "anchor_sim" in per_demo_deltas[demo] else "MISSING"
                )
                print(f"[INFO] {demo}: loaded {len(per_demo_deltas[demo]['cam_deltas'])} "
                      f"cam_deltas from unified output  anchor_sim={src}", flush=True)
        elif per_demo_deltas is not None:
            # Per-demo format: call IK pipeline once per demo with demo-specific deltas
            rendered_robot_dir = os.path.join(cfg["ik_root_out_dir"], "rendered_robot")
            for demo in demo_names:
                if demo not in per_demo_deltas:
                    continue
                # Skip if output already exists and ik_overwrite is false
                # demo_robot_dir = os.path.join(rendered_robot_dir, demo)
                # if not cfg.get("ik_overwrite", False) and os.path.isdir(demo_robot_dir) and \
                #         len(os.listdir(demo_robot_dir)) > 0:
                #     print(f"[INFO] IK output for {demo} already exists, skipping", flush=True)
                #     continue
                if not cfg.get("ik_overwrite", False):
                    _rsync_demo_from_efs(cfg, demo)
                temp_json = os.path.join(cfg["ik_root_out_dir"], f"_temp_deltas_{demo}.json")
                with open(temp_json, "w") as f:
                    temp_data = {"base_deltas": per_demo_deltas[demo].get("base_deltas", [])}
                    if "cam_deltas" in per_demo_deltas[demo]:
                        temp_data["cam_deltas"] = per_demo_deltas[demo]["cam_deltas"]
                    if "head_joints" in per_demo_deltas[demo]:
                        temp_data["head_joints"] = per_demo_deltas[demo]["head_joints"]
                    if "centroid_sim" in per_demo_deltas[demo]:
                        temp_data["centroid_sim"] = per_demo_deltas[demo]["centroid_sim"]
                    if "anchor_sim" in per_demo_deltas[demo]:
                        temp_data["anchor_sim"] = per_demo_deltas[demo]["anchor_sim"]
                    json.dump(temp_data, f)
                cfg_copy = dict(cfg)
                cfg_copy["cam_deltas_json"] = temp_json
                call_ik_pipeline(cfg_copy, [demo])
                print(f"[INFO] IK pipeline completed for {demo}", flush=True)

                # Load per-demo cam_deltas.json saved by IK pipeline inside the demo dir
                demo_cam_deltas_path = os.path.join(rendered_robot_dir, demo, "cam_deltas.json")
                if os.path.isfile(demo_cam_deltas_path):
                    with open(demo_cam_deltas_path) as f:
                        ik_data = json.load(f)
                    if cfg.get("cam_deltas_already_colmap", False):
                        # Input JSON already has colmap-frame cam_deltas (e.g., from
                        # colmap_deltas_from_sampler.py). Filter to the subset of
                        # base_deltas that IK successfully processed, keep the
                        # input's cam_deltas unchanged, and then overwrite the
                        # IK-written cam_deltas.json so the on-disk state reflects
                        # what the renderer actually applied (instead of IK's
                        # sim-frame capture).
                        ik_keys = set(
                            tuple(round(float(v), 4) for v in bd)
                            for bd in ik_data.get("base_deltas", [])
                        )
                        in_bd = per_demo_deltas[demo]["base_deltas"]
                        in_cd = per_demo_deltas[demo]["cam_deltas"]
                        kept = [
                            (bd, cd) for bd, cd in zip(in_bd, in_cd)
                            if tuple(round(float(v), 4) for v in bd) in ik_keys
                        ]
                        per_demo_deltas[demo]["base_deltas"] = [bd for bd, _ in kept]
                        per_demo_deltas[demo]["cam_deltas"] = [cd for _, cd in kept]
                        print(f"[INFO] {demo}: kept {len(kept)} colmap-frame cam_deltas "
                              f"(filtered to IK-processed base_deltas)", flush=True)
                        # Persist what we actually applied. Back up IK's sim-frame
                        # JSON so the diagnostic record isn't lost.
                        try:
                            shutil.copy2(
                                demo_cam_deltas_path,
                                demo_cam_deltas_path + ".ik_sim_frame.json",
                            )
                            with open(demo_cam_deltas_path, "w") as _f:
                                json.dump({
                                    "frame": "colmap_opt_cam_local",
                                    "reference": f"scene_c2w[{int(start_stop[demo][0])}]",
                                    "base_deltas": [bd for bd, _ in kept],
                                    "cam_deltas":  [cd for _, cd in kept],
                                }, _f, indent=2)
                            print(f"[INFO] {demo}: wrote colmap-frame cam_deltas -> "
                                  f"{demo_cam_deltas_path} "
                                  f"(sim-frame kept as .ik_sim_frame.json)", flush=True)
                        except OSError as _e:
                            print(f"[WARN] {demo}: could not rewrite cam_deltas.json: {_e}",
                                  flush=True)
                    else:
                        per_demo_deltas[demo]["cam_deltas"] = ik_data.get("cam_deltas", [])
                        per_demo_deltas[demo]["base_deltas"] = ik_data.get("base_deltas", [])
                        print(f"[INFO] Loaded {len(per_demo_deltas[demo]['cam_deltas'])} cam_deltas "
                              f"from per-demo IK output for {demo}", flush=True)
                else:
                    # Fallback: global cam_deltas.json
                    ik_cam_deltas_out = cfg.get("ik_cam_deltas_out") or \
                        os.path.join(cfg["ik_root_out_dir"], "cam_deltas.json")
                    if os.path.isfile(ik_cam_deltas_out):
                        with open(ik_cam_deltas_out) as f:
                            ik_data = json.load(f)
                        per_demo_deltas[demo]["cam_deltas"] = ik_data.get("cam_deltas", [])
                        per_demo_deltas[demo]["base_deltas"] = ik_data.get("base_deltas", [])
                        print(f"[WARN] Per-demo cam_deltas.json not found for {demo}; "
                              f"fell back to global {ik_cam_deltas_out}", flush=True)
                    else:
                        print(f"[WARN] No cam_deltas.json found for {demo} "
                              f"(checked {demo_cam_deltas_path} and {ik_cam_deltas_out})", flush=True)
        else:
            # Flat format: call IK pipeline once for all demos
            ik_cam_deltas_path = cfg.get("ik_cam_deltas_out") or \
                os.path.join(cfg["ik_root_out_dir"], "cam_deltas.json")
            rendered_robot_dir = os.path.join(cfg["ik_root_out_dir"], "rendered_robot")
            if not cfg.get("ik_overwrite", False):
                for demo in demo_names:
                    _rsync_demo_from_efs(cfg, demo)
            ik_complete = _check_ik_output(ik_cam_deltas_path, rendered_robot_dir, demo_names)
            if not cfg.get("ik_overwrite", False) and ik_complete:
                print(f"[INFO] IK output already complete, skipping IK pipeline", flush=True)
            else:
                call_ik_pipeline(cfg, demo_names)

            # Update cam_deltas_json to the file written by IK pipeline
            ik_cam_deltas_out = cfg.get("ik_cam_deltas_out") or \
                os.path.join(cfg["ik_root_out_dir"], "cam_deltas.json")
            assert os.path.isfile(ik_cam_deltas_out), \
                f"IK pipeline did not produce expected cam_deltas file: {ik_cam_deltas_out}"
            cfg["cam_deltas_json"] = ik_cam_deltas_out
            print(f"[INFO] Updated cam_deltas_json -> {ik_cam_deltas_out}", flush=True)

        # Auto-enable robot compositing from IK output directory
        cfg["robot_dir"] = os.path.join(cfg["ik_root_out_dir"], "rendered_robot")

    # Build per-frame pose dicts
    print("[INFO] Loading scene poses...", flush=True)
    scene_pose_dict = build_pose_dict(cfg["scene_poses"])
    print(f"[INFO] Scene poses: {len(scene_pose_dict)} frames", flush=True)

    # Load COLMAP cameras (for intrinsics)
    print("[INFO] Loading COLMAP cameras...", flush=True)
    dataset = load_colmap_cameras(
        cfg["scene_colmap_dir"],
        images_dir=cfg["scene_images_dir"],
    )
    ref_cam = dataset["cameras"][0]

    # Output directories (created lazily — subdirs made in process_demo only when needed)
    out_dir = cfg["out_dir"]
    frames_dir = os.path.join(out_dir, "frames")
    videos_dir = os.path.join(out_dir, "videos")
    depth_maps_dir = os.path.join(out_dir, "depth_maps")
    os.makedirs(out_dir, exist_ok=True)

    # Check robot availability
    has_robot_global = cfg["robot_dir"] is not None and os.path.isdir(cfg.get("robot_dir", ""))

    # HDF5 mode validation
    save_h5 = cfg["save_h5"]
    h5_out_dir = cfg["h5_out_dir"] or os.path.join(out_dir, "h5_saved")
    if save_h5:
        assert cfg["source_h5_dir"] is not None, \
            "--source_h5_dir is required when --save_h5 is enabled"
        assert os.path.isdir(cfg["source_h5_dir"]), \
            f"source_h5_dir does not exist: {cfg['source_h5_dir']}"
        assert has_robot_global, \
            "robot_dir must exist when --save_h5 is enabled"
        os.makedirs(h5_out_dir, exist_ok=True)
        print(f"[INFO] HDF5 output enabled → {h5_out_dir}", flush=True)

    # Compute robot_offset per demo (same logic as reconstruct_scene_object_robot.py).
    # Always built so frame naming uses local (demo-relative) indices matching robot files.
    sorted_demos = sorted(start_stop.keys(), key=lambda k: start_stop[k][0])
    robot_offset = {}
    prev_end = 0
    for demo in sorted_demos:
        robot_offset[demo] = prev_end
        prev_end = int(start_stop[demo][3])

    # Load models
    print("[INFO] Loading scene checkpoint...", flush=True)
    runner_cache = {}

    def _get_runner(obj_idx):
        """Lazily load and cache the runner/intrinsics for an object index."""
        if obj_idx not in runner_cache:
            print(f"[INFO] Loading object runner [{obj_idx}] "
                  f"ckpt={object_ckpts[obj_idx]}", flush=True)
            r, cg = load_runner(object_ckpts[obj_idx], object_data_dirs[obj_idx], out_dir)
            K_, h_, w_ = get_intrinsics(r)
            print(f"[INFO] Object[{obj_idx}] render size: {w_}x{h_}", flush=True)
            runner_cache[obj_idx] = (r, cg, K_, h_, w_)
        return runner_cache[obj_idx]

    with load_checkpoint(cfg["scene_checkpoint"], backend="python") as (method, _):
        demos_processed = 0
        for demo_name in tqdm(demo_names, desc="Demos"):
            if demo_name not in start_stop:
                print(f"[WARN] {demo_name} not in start_stop_json, skipping.", flush=True)
                continue

            obj_idx = _find_obj_idx_for_demo(demo_name)
            if obj_idx is None:
                print(f"[WARN] {demo_name} not registered in any object pose file, skipping.", flush=True)
                continue
            obj_pose_dict = obj_pose_dicts[obj_idx]
            runner, cfg_gsplat, K, height, width = _get_runner(obj_idx)

            man_start     = int(start_stop[demo_name][0])
            man_end       = int(start_stop[demo_name][1])
            end_exclusive = int(start_stop[demo_name][3])

            # H5 mode: cap at man_end (IK only renders up to man_end)
            # non-H5 mode: use end_exclusive (includes nav frames for video)
            frame_upper = man_end if save_h5 else end_exclusive

            # Find common frames with both scene + object poses
            scene_frames = {f for f in scene_pose_dict if man_start <= f < frame_upper}
            obj_frames = {f for f in obj_pose_dict if man_start <= f < frame_upper}
            all_common_frames = sorted(scene_frames & obj_frames)

            # Check robot availability for this demo
            has_robot = False
            robot_demo_dir = None
            offset = robot_offset.get(demo_name, 0)
            if has_robot_global:
                candidate = os.path.join(cfg["robot_dir"], demo_name)
                if os.path.isdir(candidate):
                    robot_demo_dir = candidate
                    has_robot = True

            # Validate robot dir exists for this demo when save_h5
            if save_h5 and not has_robot:
                print(f"[ERROR] {demo_name}: robot_dir/{demo_name} missing but save_h5 requires it, skipping.", flush=True)
                continue

            if not all_common_frames:
                print(f"[SKIP] {demo_name}: no common frames in range "
                      f"[{man_start}, {frame_upper})", flush=True)
                continue

            # Sampled frames for PNG/video output
            sampled_frames = list(all_common_frames)
            skip_n = cfg["skip_initial_frames"]
            if skip_n > 0:
                sampled_frames = sampled_frames[skip_n:]
            sample_rate = cfg["sample_rate"]
            if sample_rate > 1:
                sampled_frames = sampled_frames[::sample_rate]

            if not sampled_frames and not save_h5:
                print(f"[SKIP] {demo_name}: no frames after sampling", flush=True)
                continue

            # Load source h5 datasets for this demo (once per demo)
            source_dsets = None
            if save_h5:
                h5_src_path = os.path.join(cfg["source_h5_dir"], f"{demo_name}.h5")
                if not os.path.isfile(h5_src_path):
                    print(f"[ERROR] {demo_name}: source h5 not found at {h5_src_path}, skipping.", flush=True)
                    continue
                with h5py.File(h5_src_path, "r") as hf:
                    source_dsets = {
                        "left": hf["obs"]["left"][...],
                        "right": hf["obs"]["right"][...],
                        "actions": hf["actions"][...],
                    }
                print(f"[INFO] Loaded source h5: {h5_src_path} "
                      f"(left={source_dsets['left'].shape}, actions={source_dsets['actions'].shape})", flush=True)

            # Extract per-demo deltas or use global
            if per_demo_deltas is not None:
                if demo_name not in per_demo_deltas:
                    print(f"[WARN] {demo_name} not in deltas JSON, skipping.", flush=True)
                    continue
                demo_cam_deltas = np.array(per_demo_deltas[demo_name]["cam_deltas"])
                demo_base_deltas = np.array(per_demo_deltas[demo_name].get("base_deltas", []))
                demo_head_joints = per_demo_deltas[demo_name].get("head_joints")
            else:
                demo_cam_deltas = cam_deltas
                demo_base_deltas = base_deltas
                demo_head_joints = None

            # Anchor world yaw — needed by HDF5Writer to convert (dx, dy, dz)
            # from world frame (IK base placement) to old-base frame (rebase).
            anchor_yaw = 0.0
            if per_demo_deltas is not None:
                demo_entry = per_demo_deltas.get(demo_name, {}) or {}
                anchor_sim = demo_entry.get("anchor_sim") or {}
                anchor_yaw = float(anchor_sim.get("yaw", 0.0))

            print(f"[INFO] {demo_name}: {len(all_common_frames)} total frames, "
                  f"{len(sampled_frames)} sampled, "
                  f"{len(demo_cam_deltas)} deltas, robot={'yes' if has_robot else 'no'}, "
                  f"anchor_yaw={np.degrees(anchor_yaw):+.2f}°", flush=True)

            process_demo(
                demo_name, sampled_frames, scene_pose_dict, obj_pose_dict,
                demo_cam_deltas, demo_base_deltas, method, ref_cam,
                runner, cfg_gsplat, K, height, width,
                robot_demo_dir, offset, has_robot,
                frames_dir, videos_dir,
                delta_scale=cfg["delta_scale"],
                obj_alpha=cfg["obj_alpha"],
                robot_alpha=cfg["robot_alpha"],
                depth_scale=cfg["depth_scale"],
                use_depth=cfg["use_depth"],
                save_frames=cfg["save_frames"],
                save_videos=cfg["save_videos"],
                fps=cfg["fps"],
                save_h5=save_h5,
                source_dsets=source_dsets,
                h5_out_dir=h5_out_dir,
                overwrite_h5=cfg["overwrite_h5"],
                all_common_frames=all_common_frames,
                wandb_run=wandb_run,
                save_depth_npy=cfg["save_depth_npy"],
                depth_maps_dir=depth_maps_dir,
                head_joints=demo_head_joints,
                anchor_yaw=anchor_yaw,
            )
            demos_processed += 1

    if wandb_run is not None:
        import wandb
        wandb.finish()

    # Merge results from local out_dir into efs_out_dir (safe for concurrent instances)
    efs_out_dir = cfg.get("efs_out_dir")
    if efs_out_dir and efs_out_dir != out_dir:
        print(f"[INFO] Copying results from {out_dir} -> {efs_out_dir}", flush=True)
        shutil.copytree(out_dir, efs_out_dir, dirs_exist_ok=True)
        shutil.rmtree(out_dir)
        print(f"[DONE] Processed {demos_processed} demos. Output: {efs_out_dir}", flush=True)
    else:
        print(f"[DONE] Processed {demos_processed} demos. Output: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
