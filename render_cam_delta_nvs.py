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
    render_object_layer,
    build_pose_dict,
    get_robot_frames,
    composite_robot,
    composite_with_depth,
)
from processing_utils.h5_writer import HDF5Writer
from processing_utils.ik_utils import call_ik_pipeline
from processing_utils.config_utils import load_config_and_args

# Z-buffer offset (metres) added to the robot layer's depth before the occlusion test.
# Module-level because process_demo() reads it and main() sets it. See main() for the rationale.
_robot_depth_offset = 0.0

# ★★★★★ THE TRIMMED-RANGE JSON, AS A MODULE GLOBAL -- AND WHY IT HAS TO BE.
#   The episode-QC block inside process_demo() read `cfg.get("ik_start_end_json")`, but `cfg` is a
#   LOCAL OF main() and is not a parameter of process_demo. So that line raised NameError on every
#   episode, the bare `except Exception` swallowed it, `_exp` fell back to len(all_common_frames)
#   -- the UNTRIMMED range, 623 for sim demo_8 -- and a CORRECT 454-row episode was deleted for
#   scoring 73%. The run then exits 0 with an empty h5_saved/.
#   This is the same shape the project has hit repeatedly: a name that was never bound, hidden by
#   a silent except. Same class as the 2026-09-12 bug the comment below describes, reintroduced by
#   moving the lookup into a function that cannot see `cfg`.
_ik_start_end_json = None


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


_ANALYTIC_CAM_ROT = os.environ.get("ANALYTIC_CAM_ROT", "1") not in ("0", "false", "False")

# ★ METRIC CAMERA (2026-09-22). The analytic block below adds the base delta, which is in METRES,
# straight onto a camera position expressed in COLMAP SCENE UNITS, and rotates about the scene's +Z.
# On the sim captures the splat is metric and gravity-aligned, so both are no-ops and nobody noticed.
# On this real capture 1 scene unit = 10.3 cm (MEASURED: camera-to-bottle 5.98 units = 61.6 cm) and
# the vertical is [-0.016, 0.977, 0.214], nearly +Y. Result: a 12 cm base move rendered as 1.2 cm and
# an 8 deg yaw rendered as a 3.2 deg tilt about a near-horizontal axis -- every "novel" viewpoint came
# out indistinguishable from the origin. REAL_METRIC_CAM=1 does the rigid motion in metres about the
# robot's actual base, then converts, which is what the robot layer already does.
_METRIC_CAM = os.environ.get("REAL_METRIC_CAM", "0") == "1"
_SU_PER_M   = float(os.environ.get("SCENE_UNITS_PER_METRE", "9.71"))
_SCENE_UP   = np.array([float(x) for x in
                        os.environ.get("SCENE_UP", "-0.0164,0.9768,0.2137").split(",")])
# ★ THESE THREE LOCATE THE BASE UNDER THE CAMERA, AND GUESSING THEM PUTS A LEVER ON EVERY YAW.
#   `_metric_novel_pose` rotates the camera ABOUT THE BASE, so an error here is EXACTLY ZERO at
#   dyaw=0 and grows with the rotation -- which is precisely the signature measured on real
#   novel poses (gripper-to-object gap 1-10 px at the origin, 120 px at +2 deg, 444 px at
#   -11.3 deg). CLAUDE.md's own rule: a defect that vanishes at the identity transform points at
#   an input only that transform reads.
#   head_fk.t_base_xtion_optical() gives all three EXACTLY from the recorded head joints and
#   torso, so none of them needs to be a guess; cli.py derives and exports them per demo.
#   MEASURED on real demo_59: forward 0.1915 (guessed 0.15), height 1.1812 (guessed 1.30),
#   lateral 0.1046 (there was NO lateral term at all -- the camera is 10.5 cm off the base's
#   centre line and the formula placed it on the centre line).
_CAM_H_M    = float(os.environ.get("CAM_HEIGHT_M", "1.30"))   # head cam above the base
_CAM_FWD_M  = float(os.environ.get("CAM_FWD_M", "0.15"))      # head cam ahead of the base centre
_CAM_LAT_M  = float(os.environ.get("CAM_LAT_M", "0.0"))       # head cam LEFT of the base centre


def _metric_novel_pose(scene_c2w, dx, dy, dyaw):
    """Camera pose after the base translates (dx, dy) metres and yaws dyaw about the scene vertical."""
    C = np.asarray(scene_c2w, dtype=np.float64)
    R0, t0 = C[:3, :3], C[:3, 3]
    up = _SCENE_UP / np.linalg.norm(_SCENE_UP)
    fwd = R0[:, 2]
    fwd_h = fwd - (fwd @ up) * up
    fwd_h /= np.linalg.norm(fwd_h)
    left = np.cross(up, fwd_h)
    base = t0 - _SU_PER_M * (_CAM_H_M * up + _CAM_FWD_M * fwd_h + _CAM_LAT_M * left)
    k = up
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    Rz = np.eye(3) + np.sin(dyaw) * K + (1 - np.cos(dyaw)) * (K @ K)
    t_new = base + _SU_PER_M * (dx * fwd_h + dy * left) + Rz @ (t0 - base)
    return Rz @ R0, t_new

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

def _slave_object_to_gripper(obj_pose_dict, demo_frames):
    """Object rigid-follows its observed carry motion; static (resting/release pose) outside the
    carry window. Carry window detected from per-frame object motion (SLAVE_MOTION_THRESH override,
    else 4x median). Returns a modified copy for this demo's frames."""
    frames = sorted(f for f in demo_frames if f in obj_pose_dict)
    if len(frames) < 3:
        return obj_pose_dict
    poses = [np.asarray(obj_pose_dict[f]) for f in frames]
    t = np.array([p[:3, 3] for p in poses])
    dmov = np.linalg.norm(np.diff(t, axis=0), axis=1)
    thr = os.environ.get("SLAVE_MOTION_THRESH")
    thr = float(thr) if thr else 4.0 * float(np.median(dmov))
    moving = np.where(dmov > thr)[0]
    out = dict(obj_pose_dict)
    if len(moving) == 0:
        for f in frames:
            out[f] = poses[0]
        return out
    cs, ce = int(moving[0]), int(moving[-1]) + 1
    for i, f in enumerate(frames):
        if i < cs:
            out[f] = poses[cs]
        elif i > ce:
            out[f] = poses[ce]
    return out


def _umeyama_sim3(src, dst):
    """Fit similarity  dst ~ s*R@src + t  (Umeyama, positions only)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    S, Dd = src - mu_s, dst - mu_d
    H = Dd.T @ S / len(src)
    U, sig, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1, 1, d]) @ Vt
    s = (sig * [1, 1, d]).sum() / (S ** 2).sum() * len(src)
    return s, R, mu_d - s * R @ mu_s


def build_gripper_anchor(demo_name, frames_wanted, scene_pose_dict, obj_pose_dict, cfg, start_stop):
    """Plan A (drift fix): anchor the object's WORLD position to the robot GRIPPER via forward
    kinematics, so its depth is metric-correct and it stops drifting under base-translation NVS.
    Keeps the recon orientation; replaces translation with gripper-FK mapped into the scene frame
    (head-cam FK -> scene Umeyama). Static (pinned) outside the detected carry window.
    Returns {frame: T_WO(4x4)} or None on any missing input."""
    import sys
    # Resolved from THIS file: in a momasplat-release checkout the repos are siblings under
    # third_party/. Hardcoded, the import failed on every machine but one and this function
    # then returned None, which reads as "missing input" rather than "wrong path".
    _p = os.path.dirname(os.path.abspath(__file__))
    fk_dir = os.path.join(os.path.dirname(_p), "3dmoma-action-generation")
    if not os.path.isdir(fk_dir):
        fk_dir = "/data-local/arnavb21/3dmoma-action-generation"
    if fk_dir not in sys.path:
        sys.path.insert(0, fk_dir)
    try:
        from head_fk import t_base_xtion_optical
        from arm_fk import t_base_left_eef
    except Exception as e:
        print(f"[GRIPPER_ANCHOR] FK import failed: {e}", flush=True); return None
    src_dir = cfg.get("source_h5_dir") or cfg.get("il_data_dir")
    h5p = os.path.join(src_dir, f"{demo_name}.h5") if src_dir else None
    if not (h5p and os.path.isfile(h5p)):
        print(f"[GRIPPER_ANCHOR] {demo_name}: source h5 not found ({h5p})", flush=True); return None
    with h5py.File(h5p, "r") as hf:
        obs = hf["obs"]
        need = ("base", "left_arm_joints", "torso", "head_joints")
        miss = [k for k in need if k not in obs]
        if miss:
            print(f"[GRIPPER_ANCHOR] {demo_name}: h5 missing {miss}", flush=True); return None
        base, arm = obs["base"][...], obs["left_arm_joints"][...]
        torso, head = obs["torso"][...], obs["head_joints"][...]
    start = int(start_stop[demo_name][0])
    def T_world_base(b):
        T = np.eye(4); c, s = np.cos(b[2]), np.sin(b[2])
        T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]; T[:3, 3] = [b[0], b[1], 0.0]; return T
    frames = sorted(f for f in frames_wanted
                    if 0 <= f - start < len(base) and f in scene_pose_dict and f in obj_pose_dict)
    if len(frames) < 10:
        print(f"[GRIPPER_ANCHOR] {demo_name}: too few usable frames ({len(frames)})", flush=True); return None
    hc, gr, sc = [], [], []
    for f in frames:
        L = f - start; wb = T_world_base(base[L])
        hc.append((wb @ t_base_xtion_optical(head[L, 0], head[L, 1], torso[L]))[:3, 3])
        gr.append((wb @ t_base_left_eef(arm[L], torso[L]))[:3, 3])
        sc.append(np.asarray(scene_pose_dict[f])[:3, 3])
    hc, gr, sc = np.array(hc), np.array(gr), np.array(sc)
    s, R, t = _umeyama_sim3(hc, sc)                          # head-cam FK -> scene (metric ruler)
    resid = float(np.linalg.norm((s * (R @ hc.T)).T + t - sc, axis=1).mean())
    gr_scene = (s * (R @ gr.T)).T + t                        # gripper in scene frame
    dmov = np.linalg.norm(np.diff(gr_scene, axis=0), axis=1)
    thr = 3.0 * float(np.median(dmov)) if len(dmov) else 0.0
    mv = np.where(dmov > thr)[0]
    cs, ce = (int(mv[0]), int(mv[-1]) + 1) if len(mv) else (0, len(frames) - 1)
    # ★ KEEP THE GRASP OFFSET (2026-08-31). The previous version set the object's centre to the
    # gripper FRAME ORIGIN, which is not where a held bottle sits -- the fingers extend forward of
    # it. That is why the two earlier attempts "moved the object away" (RECOVERY 150). Take the
    # offset the OBSERVED placement already has over the carry (where the source view is verified
    # correct) and preserve it, so only the object's MOTION is re-driven by the gripper.
    _obs = []
    for i, f in enumerate(frames):
        if not (cs <= i <= ce):
            continue
        Twc = np.eye(4); Twc[:3, :] = np.asarray(scene_pose_dict[f])[:3, :]
        _obs.append(compute_T_WO(Twc, np.asarray(obj_pose_dict[f]).astype(np.float64))[:3, 3]
                    - gr_scene[i])
    grip_off = np.median(np.asarray(_obs), axis=0) if _obs else np.zeros(3)
    print(f"[GRIPPER_ANCHOR] {demo_name}: grasp offset kept = {np.round(100*grip_off,2)} cm",
          flush=True)
    out = {}
    for i, f in enumerate(frames):
        Twc = np.eye(4); Twc[:3, :] = np.asarray(scene_pose_dict[f])[:3, :]
        T_WO = compute_T_WO(Twc, np.asarray(obj_pose_dict[f]).astype(np.float64))
        T_WO[:3, 3] = gr_scene[min(max(i, cs), ce)] + grip_off   # ride the gripper, keep the grasp
        out[f] = T_WO
    print(f"[GRIPPER_ANCHOR] {demo_name}: FK->scene resid={resid:.4f} scale={s:.3f} "
          f"carry=[{cs},{ce}]/{len(frames)} frames", flush=True)
    return out


def _resolve_depth_offset(demo_name):
    """Per-demo robot z-buffer offset.

    A SINGLE constant cannot work here. Swept by eye on three viewpoints (origin poses, where
    cam_delta is identity so the sweep cannot measure camera displacement instead of the gripper),
    extending PAST each endpoint until the near finger eroded:
        P1 demo_0  clean 0.02-0.05   P2 demo_32 clean 0.05-0.08   P3 demo_60 clean 0.08-0.11
    The windows barely overlap, so any constant is wrong for at least one viewpoint -- at 0.05 the
    P3 bottle bleeds through the near finger, which is what "holding air" looks like.

    Independently corroborated: median(object_depth over the object mask) minus
    median(robot_depth over robot pixels in the object bbox) reproduces all three hand-picked
    values to <=2 mm (0.0334 / 0.0657 / 0.0951) and is stable across frames within a demo
    (sd 3-14 mm vs a 6 cm spread BETWEEN viewpoints). See scratchpad/depth_gap_stability.py.

    ROOT CAUSE, not fixed here: this tracks the ~3.5 cm object-placement residual from the object
    recon / Sim(3) bridge (RECOVERY 174 item 1). When that is fixed, re-sweep -- the three windows
    should collapse onto one value and this map should go away.

    ROBOT_DEPTH_OFFSET_MAP="0-29:0.035,30-59:0.060,60-89:0.095"; unset -> the config constant.
    """
    spec = os.environ.get("ROBOT_DEPTH_OFFSET_MAP", "").strip()
    if not spec:
        return _robot_depth_offset
    try:
        idx = int(str(demo_name).rsplit("_", 1)[1])
    except (ValueError, IndexError):
        return _robot_depth_offset
    for part in spec.split(","):
        rng, _, val = part.partition(":")
        lo, _, hi = rng.partition("-")
        if int(lo) <= idx <= int(hi or lo):
            return float(val)
    return _robot_depth_offset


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
                 head_joints=None, anchor_yaw=0.0, obj_world_override=None,
                 distractors=None, anchor_xy=None):
    """Render composed frames at camera-delta perturbed poses for one demo."""
    _demo_depth_offset = _resolve_depth_offset(demo_name)
    if _demo_depth_offset != _robot_depth_offset:
        print(f"[DEPTH-OFF] {demo_name}: robot z-buffer offset "
              f"{_demo_depth_offset*100:.1f} cm (map)", flush=True)
    demo_videos_dir = os.path.join(videos_dir, demo_name) if save_videos else None

    # Build set of sampled frames for PNG/video output
    sampled_set = set(common_frames)
    wandb_videos = {}  # collect {key: (mp4_path, fps)} for single batch log

    if os.environ.get("SLAVE_OBJECT_TO_GRIPPER", "") not in ("", "0", "false", "False"):
        obj_pose_dict = _slave_object_to_gripper(obj_pose_dict, common_frames)
        if not getattr(process_demo, "_slave_logged", False):
            print("[SLAVE_OBJECT] object rigid-follows gripper; static outside carry window", flush=True)
            process_demo._slave_logged = True

    # Drift fix: scale the object about its reference camera by k (env OBJ_SCALE_K). Corrects the
    # "object reconstructed too shallow" parallax so it stays glued under base-translation novel views.
    obj_scale_k = float(os.environ.get("OBJ_SCALE_K", "1") or "1")
    if obj_scale_k != 1.0 and not getattr(process_demo, "_kscale_logged", False):
        print(f"[OBJ_SCALE_K] drift fix ON: object scaled about ref camera by k={obj_scale_k}", flush=True)
        process_demo._kscale_logged = True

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
                # A whole ~25-minute pose used to be discarded here over as few as TWO missing
                # frames (demo_21 lost its origin episode to a 2-frame gap in 485). Instead keep
                # the LONGEST CONTINUOUS RUN -- genuine rendered frames only, nothing
                # interpolated or held -- and accept the pose when that run still covers most of
                # the episode. MOMASPLAT_MIN_CONTIG_FRAC=1.0 restores the old all-or-nothing rule.
                # IK_SKIP_FRAMES=2 means an occasional failed frame punches a 2-frame hole.
                # Scattered holes are what actually happens: demo_11's origin lost 10 frames of
                # 485 (2.1%) in five pairs, and the old all-or-nothing rule threw away the whole
                # ~25-minute pose for it. Two tiers now:
                #   1. small scattered holes  -> keep every frame we have, drop the missing ones.
                #      The episode is a few rows shorter with sub-300 ms discontinuities.
                #   2. one big hole           -> fall back to the longest continuous run.
                # Anything worse is still rejected.
                _max_miss  = float(os.environ.get("MOMASPLAT_MAX_MISSING_FRAC", "0.05"))
                _max_gap   = int(os.environ.get("MOMASPLAT_MAX_GAP", "4"))
                _min_frac  = float(os.environ.get("MOMASPLAT_MIN_CONTIG_FRAC", "0.80"))
                full_len = sorted_frames[-1] - sorted_frames[0] + 1
                gaps, run_start, prev = [], sorted_frames[0], sorted_frames[0]
                best_s = best_e = cur_s = sorted_frames[0]
                for _f in sorted_frames[1:]:
                    if _f != prev + 1:
                        gaps.append(_f - prev - 1)
                        if prev - cur_s > best_e - best_s:
                            best_s, best_e = cur_s, prev
                        cur_s = _f
                    prev = _f
                if prev - cur_s > best_e - best_s:
                    best_s, best_e = cur_s, prev
                biggest_gap = max(gaps) if gaps else 0
                miss_frac = len(missing) / float(full_len)

                if miss_frac <= _max_miss and biggest_gap <= _max_gap:
                    print(f"  [GAP-OK] {demo_name} {delta_label}: {len(missing)} missing "
                          f"({miss_frac:.1%}), biggest gap {biggest_gap}; keeping the "
                          f"{len(robot_delta_frames)} frames we have", flush=True)
                else:
                    run_len = best_e - best_s + 1
                    if run_len >= _min_frac * full_len:
                        print(f"  [TRIM] {demo_name} {delta_label}: {len(missing)} missing, "
                              f"biggest gap {biggest_gap}; keeping longest continuous run "
                              f"{best_s}-{best_e} ({run_len}/{full_len} = {run_len/full_len:.0%})",
                              flush=True)
                        robot_delta_frames = set(range(best_s, best_e + 1))
                    else:
                        print(f"  [SKIP] {demo_name} {delta_label}: {len(missing)} missing "
                              f"({miss_frac:.1%}), biggest gap {biggest_gap}, longest run "
                              f"{run_len}/{full_len} = {run_len/full_len:.0%}", flush=True)
                        continue

        # --- rendered joint positions written by ik_pipeline (SAVE_RENDERED_JOINTS=1), keyed by frame ---
        _rendered_joints = None; _rj_names = None
        if robot_delta_dir is not None:
            _rj_path = os.path.join(robot_delta_dir, "rendered_joints.npz")
            if os.path.exists(_rj_path):
                try:
                    _z = np.load(_rj_path, allow_pickle=True)
                    _rendered_joints = {int(f): q for f, q in zip(_z["frame_index"], _z["joint_positions"])}
                    _rj_names = [str(x) for x in _z["joint_names"]] if "joint_names" in _z else None
                    print(f"  [JOINTS] {demo_name} {delta_label}: {len(_rendered_joints)} frames x "
                          f"{_z['joint_positions'].shape[1]} joints", flush=True)
                except Exception as _e:
                    print(f"  [JOINTS] {demo_name} {delta_label}: unreadable ({_e})", flush=True)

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
        _extend_tail = os.environ.get("EXTEND_OBJECT_TAIL", "1") not in ("0", "false", "False")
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
                and (_extend_tail or robot_offset + i in obj_pose_dict)
            )
            sampled_set = set(delta_frames)   # video/frames must follow the (possibly extended) delta_frames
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
                and (_extend_tail or robot_offset + i in obj_pose_dict)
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
            last_T_WO = None
            T_WO_rest = None      # object pose at the demo's FIRST frame; distractors are anchored
                                  # to it because a distractor is STATIC in the world -- offsetting
                                  # from the live T_WO made them slide along with the carried target.
            for frame_idx in tqdm(delta_frames, desc=f"  {demo_name} {delta_label}", leave=False):
                # Get original poses
                scene_c2w = scene_pose_dict[frame_idx]

                # Compute T_WO from original (unperturbed) poses
                T_WC = np.eye(4)
                T_WC[:3, :] = scene_c2w[:3, :]
                if obj_world_override is not None and frame_idx in obj_world_override:
                    T_WO = obj_world_override[frame_idx]      # Plan A: gripper-FK anchored placement
                elif frame_idx in obj_pose_dict:
                    T_WO = compute_T_WO(T_WC, obj_pose_dict[frame_idx].astype(np.float64))
                    last_T_WO = T_WO
                else:
                    if last_T_WO is None:
                        continue
                    T_WO = last_T_WO                          # EXTEND_OBJECT_TAIL: hold object at last tracked world pose
                if T_WO_rest is None and T_WO is not None:
                    T_WO_rest = T_WO.copy()

                # Apply camera delta to scene pose
                perturbed_pose34 = apply_cam_delta(scene_c2w[:3, :], cam_delta, delta_scale)

                # ★ ANALYTIC CAMERA ROTATION (2026-09-01). The base perturbation is a rigid motion
                # about the WORLD vertical, so the camera (rigidly mounted on the base) must satisfy
                #     R_novel = Rz(dyaw) . R_origin      exactly, on every frame.
                # The stored cam_delta rotation is measured in-sim by differencing two camera
                # readouts, and its reference readout (qC_A, taken in the pre-override reference
                # pass) is unreliable: MEASURED on demo_32 it encoded 11.01 deg for a 16.12 deg base
                # yaw and 2.73 deg for 4.41 deg, about the wrong axis -- 25.3 deg of camera error at
                # the larger yaw, which is ~600 px of scene/object vs robot layer separation and is
                # exactly zero at the origin. Isaac's OWN cameras obey Rz(dyaw) to 0.0000 deg, so the
                # robot layer is right and only this encoding was wrong.
                # Deriving the rotation from the sampled base pose instead removes the readback and
                # the USD->optical->euler round trip entirely. Verified offline against the
                # compositor's own logged perturbed_pose34: 0.000000 deg residual.
                # TRANSLATION IS ALSO ANALYTIC: the stored cam_delta is the SAMPLER's PREDICTED
                # camera, not the camera Isaac actually rendered the robot from. MEASURED on
                # demo_32's +16 deg pose: stored 8.34 cm vs Isaac's true 10.87 cm; on the other
                # pose the magnitude matches but the direction is 5.3 deg off. Isaac's own
                # pc_B matches T_W . pc_A to 4 micrometres, so T_W is the truth for BOTH parts.
                # ANALYTIC_CAM_ROT=0 restores the old behaviour.
                if _ANALYTIC_CAM_ROT and base_delta is not None and len(base_delta) > 3 \
                        and anchor_xy is not None \
                        and any(abs(float(v)) > 1e-9 for v in (base_delta[0], base_delta[1],
                                                              base_delta[3])):
                    _dx, _dy, _th = (float(base_delta[0]), float(base_delta[1]),
                                     float(base_delta[3]))
                    _ax, _ay = anchor_xy
                    _c, _s = np.cos(_th), np.sin(_th)
                    _Rz = np.array([[_c, -_s, 0.0], [_s, _c, 0.0], [0.0, 0.0, 1.0]])
                    _C = np.asarray(scene_c2w, dtype=np.float64)
                    _R0, _t0 = _C[:3, :3], _C[:3, 3]
                    _anch = np.array([_ax, _ay, 0.0])
                    _tnew = np.array([_ax + _dx, _ay + _dy, 0.0]) + _Rz @ (_t0 - _anch)
                    if _METRIC_CAM:
                        _Rn, _tnew = _metric_novel_pose(_C, _dx, _dy, _th)
                        perturbed_pose34 = np.array(perturbed_pose34, copy=True)
                        perturbed_pose34[:3, :3] = _Rn.astype(perturbed_pose34.dtype)
                        perturbed_pose34[:3, 3] = _tnew.astype(perturbed_pose34.dtype)
                    else:
                        perturbed_pose34 = np.array(perturbed_pose34, copy=True)
                        perturbed_pose34[:3, :3] = (_Rz @ _R0).astype(perturbed_pose34.dtype)
                        perturbed_pose34[:3, 3] = _tnew.astype(perturbed_pose34.dtype)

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
                obj_cam_ref = derive_object_pose(T_WO, T_WC)[:3, 3] if obj_scale_k != 1.0 else None
                scene_bgr, scene_depth, obj_rgb, obj_alpha_arr, obj_depth = \
                    render_composed_frame_with_depth(
                        method, ref_cam, perturbed_pose34,
                        runner, cfg_gsplat, K, height, width, T_WO,
                        obj_scale_k=obj_scale_k, obj_cam_ref=obj_cam_ref)

                # --- Distractor objects -------------------------------------------------------
                # Each entry is its own gsplat placed at the target's pose plus a fixed world
                # offset, rendered through the SAME path as the target (render_object_layer), then
                # handed to the compositor as an extra layer. The compositor depth-tests the layers
                # against each other, so a distractor behind the target is correctly hidden by it.
                extra_layers = []
                for _d in (distractors or []):
                    T_WO_d = (T_WO_rest if T_WO_rest is not None else T_WO).copy()
                    T_WO_d[:3, 3] = T_WO_d[:3, 3] + _d["offset"]
                    _rgb, _a, _dep = render_object_layer(
                        _d["runner"], _d["cfg"], K, height, width, perturbed_pose34, T_WO_d)
                    extra_layers.append((_rgb, _a, _dep / depth_scale))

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
                        # ROBOT_DEPTH_OFFSET (metres, added to the robot's depth before the occlusion
                        # test). The rendered TIAGo arm sits a constant ~4 cm too close to the camera
                        # (model/joint-convention gap, see NOTES). That is an ADDITIVE error, so it
                        # must be cancelled additively: inflating depth_scale instead only matches at
                        # one distance and hides the NEAR finger too, making the gripper look like it
                        # sits beside the object. 0 = off.
                        if _demo_depth_offset:
                            robot_depth = robot_depth + _demo_depth_offset
                        if cur_robot_mask.shape != (height, width):
                            cur_robot_mask = cv2.resize(cur_robot_mask, (width, height), interpolation=cv2.INTER_NEAREST)
                        if robot_depth.shape != (height, width):
                            robot_depth = cv2.resize(robot_depth, (width, height), interpolation=cv2.INTER_NEAREST)
                        _want_masks = os.environ.get("SAVE_LAYER_MASKS", "0") == "1"
                        _cwd = composite_with_depth(
                            scene_bgr, scene_depth_scaled,
                            obj_rgb, obj_alpha_arr, obj_depth_scaled,
                            robot_bgr, cur_robot_mask, robot_depth,
                            obj_alpha, robot_alpha,
                            extra_objects=extra_layers or None,
                            return_masks=_want_masks)
                        if _want_masks:
                            result_bgr, composed_depth, _masks = _cwd
                            # EXACT layer masks straight from the compositor's own decisions.
                            # seg: 0 = scene, 1 = object, 2 = robot -- a partition of the frame.
                            # obj_alpha_soft keeps the splat's anti-aliased edge.
                            # ★ index by H5 ROW so a mask lines up with obs/tiago_head_image[row].
                            # This MUST be the same expression the h5 writer uses below
                            # (local_idx = frame_idx - robot_offset - gen_start). Dropping the
                            # `- gen_start` names the files by LOCAL FRAME (170..428 on this
                            # capture) instead of by row (0..258), so every mask is offset by the
                            # manipulation start and lands on the wrong frame -- which looks like
                            # a broken segmenter, not an indexing slip.
                            _row = frame_idx - robot_offset - gen_start
                            _md = os.path.join(frames_dir, demo_name, delta_label, "masks")
                            os.makedirs(_md, exist_ok=True)
                            cv2.imwrite(os.path.join(_md, f"{_row:06d}_seg.png"), _masks["seg"])
                            cv2.imwrite(os.path.join(_md, f"{_row:06d}_obj_alpha.png"),
                                        _masks["obj_alpha_soft"])
                        else:
                            result_bgr, composed_depth = _cwd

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
                    # ★ obs/rendered_joint_positions (user 09-16): the joint vector the robot renderer
                    # actually used for THIS frame, written by ik_pipeline under SAVE_RENDERED_JOINTS=1.
                    if _rendered_joints is not None:
                        _rj = _rendered_joints.get(frame_idx - robot_offset)
                        if _rj is None:
                            _rj = _rendered_joints.get(frame_idx)
                        if _rj is not None:
                            h5_writer.write_rendered_joints(local_idx, _rj, _rj_names)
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
                    # SAVE_LAYER_DEPTHS=1 also dumps the SCENE and OBJECT depth the occlusion
                    # test actually compared, so ROBOT_DEPTH_OFFSET can be swept offline in
                    # numpy instead of re-rendering the splats once per candidate value.
                    # The robot's depth is already on disk under rendered_robot/.
                    # float16: depth is in metres and 16-bit spacing at 0.6 m is ~0.5 mm,
                    # well under the millimetre-scale error this is meant to measure.
                    if os.environ.get("SAVE_LAYER_DEPTHS", "0") == "1":
                        np.save(os.path.join(delta_frames_dir, f"{local_idx_png:06d}_scene_depth.npy"),
                                np.asarray(scene_depth_scaled, dtype=np.float16))
                        np.save(os.path.join(delta_frames_dir, f"{local_idx_png:06d}_object_depth.npy"),
                                np.asarray(obj_depth_scaled, dtype=np.float16))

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
                _h5_path = h5_writer.h5_path
                h5_writer.close()
                # ★ CHECK THE OUTPUT BEFORE KEEPING IT (added 2026-09-11).
                # 33% of generated episodes were unusable -- black frames, or the robot layer
                # missing so the bottle appeared to move by itself -- with a correct row count,
                # a correct joint trajectory and healthy robot frames on disk. Nothing looked at a
                # pixel, so they were counted as trainable and shipped. The trigger is intermittent
                # (the same demo+pose alternates OK / BLACK / ARM_MISSING across passes), so the
                # durable fix is to VALIDATE and let a bad episode be regenerated rather than kept.
                # Calibrated on the full 781-episode scan: 0 false positives on 523 good episodes,
                # 0 misses on 258 bad ones. Disable with MOMASPLAT_SKIP_EPISODE_QC=1.
                try:
                    from processing_utils.episode_qc import validate_episode
                    if os.path.exists(_h5_path):
                        # ★ EXPECT THE TRIMMED LENGTH, NOT THE WHOLE DEMO (fixed 2026-09-12).
                        # all_common_frames spans [demo_start, demo_end) from start_stop_json,
                        # which INCLUDES the ~170-frame approach prefix. The h5 is deliberately
                        # trimmed to the manipulation segment by ik_start_end_json, so a CORRECT
                        # episode has ~60-73% of that many rows. With min_frac=0.80 this deleted
                        # every good episode: 161 QC-REJECTs against 31 passes overnight, and the
                        # count sat at ~646 for eight hours while 12 lanes ran flat out.
                        # demo_24 wrote 454 rows -- exactly right -- and was deleted for not
                        # having 623. Take the expectation from the SAME json that drives the trim.
                        _exp = None
                        try:
                            _sej = _ik_start_end_json
                            if _sej and os.path.isfile(_sej):
                                with open(_sej) as _sf:
                                    _se = json.load(_sf)
                                if demo_name in _se:
                                    _exp = int(_se[demo_name][1]) - int(_se[demo_name][0])
                        except Exception as _e:
                            # ★ NEVER SWALLOW THIS. Falling back to the untrimmed length deletes
                            #   correct episodes, and the only symptom is an empty h5_saved/.
                            print(f"  [QC] could not read the trimmed range for {demo_name} "
                                  f"({_e!r}); falling back to the UNTRIMMED length, which will "
                                  f"reject correct episodes", flush=True)
                            _exp = None
                        if _exp is None:
                            print(f"  [QC] {demo_name}: no trimmed range from "
                                  f"{_ik_start_end_json!r} -- using the untrimmed frame count. "
                                  f"A correct episode may be deleted.", flush=True)
                            _exp = len(all_common_frames) if all_common_frames else None
                        _ok, _why = validate_episode(_h5_path, expect_rows=_exp, min_frac=0.80)
                        if not _ok:
                            os.remove(_h5_path)
                            print(f"  [QC-REJECT] {demo_name} {delta_label}: {_why}; "
                                  f"episode deleted so it will be regenerated", flush=True)
                        else:
                            print(f"  [QC-PASS] {demo_name} {delta_label}", flush=True)
                except Exception as _exc:
                    print(f"  [QC-ERROR] {demo_name} {delta_label}: {_exc}", flush=True)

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

    # --- depth_scale: DERIVE, don't configure ------------------------------------------------
    # depth_scale converts the splat's COLMAP-unit depth into the robot renderer's METRES so the
    # occlusion test in compose_utils.composite_with_depth is a like-for-like comparison:
    #     robot_visible = (robot_mask > 0) & (robot_depth < obj_depth / depth_scale)
    # It therefore has exactly ONE correct value: the dataset's delta_scale (in sim3.json). Leaving
    # it as a hand-set config field meant all four configs shipped `depth_scale: 1.0`, which made the
    # test 0.5 < 5 -> always true, i.e. the gripper was painted over the object in every frame.
    # Default is now "derived". Set `depth_scale_mode: config` (or env DEPTH_SCALE_MODE=config) to
    # restore the old hand-set behaviour -- e.g. to reproduce a run that tuned it deliberately.
    _ds_mode = str(os.environ.get("DEPTH_SCALE_MODE") or cfg.get("depth_scale_mode", "derived")).lower()
    if _ds_mode == "derived":
        with open(cfg["sim3_json"]) as _f:
            _derived = float(json.load(_f)["delta_scale"])
        if abs(_derived - float(cfg.get("depth_scale", _derived))) > 1e-6:
            print(f"[INFO] depth_scale: config had {cfg.get('depth_scale')}, using DERIVED "
                  f"{_derived:.6f} from {cfg['sim3_json']} (set depth_scale_mode: config to override)",
                  flush=True)
        cfg["depth_scale"] = _derived
    else:
        print(f"[INFO] depth_scale: mode=config, using hand-set {cfg['depth_scale']}", flush=True)

    # Z-BUFFER OFFSET for the robot layer, in METRES. Cancels the constant ~4 cm by which the
    # rendered TIAGo arm sits too close to the camera, so the occlusion test is like-for-like:
    #     robot_visible = (robot_mask > 0) & ((robot_depth + off) < obj_depth / depth_scale)
    # Additive because the arm error is additive; a multiplicative depth_scale fudge only matches at
    # one object distance and hides the NEAR finger too (gripper appears to sit beside the object).
    # Measured for this dataset: 0.04. Set 0 to disable.
    global _ik_start_end_json
    _ik_start_end_json = cfg.get("ik_start_end_json")
    print(f"[INFO] episode-QC trimmed range from: {_ik_start_end_json}", flush=True)

    global _robot_depth_offset
    _robot_depth_offset = float(os.environ.get("ROBOT_DEPTH_OFFSET",
                                               cfg.get("robot_depth_offset", 0.0)) or 0.0)
    if _robot_depth_offset:
        print(f"[INFO] robot z-buffer offset: +{_robot_depth_offset*100:.1f} cm "
              f"(cancels the rendered-arm depth error)", flush=True)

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
            # The REAL object gsplat is fitted on a CENTRED square crop (1080x1080) of the
            # 1920x1080 frame, so it renders a layer the 1920x1080 scene render cannot be
            # composited with. Re-centre the principal point and render at the scene's size.
            # Exact, not an approximation: a crop changes cx/cy only, never the focal length.
            # Inert for sim, whose object data dir already supplies 1920x1080 cameras.
            _sw, _sh = int(ref_cam.image_sizes[0]), int(ref_cam.image_sizes[1])
            if (w_, h_) != (_sw, _sh):
                K_ = K_.clone()
                K_[:, 0, 2] += (_sw - w_) / 2.0
                K_[:, 1, 2] += (_sh - h_) / 2.0
                print(f"[INFO] Object[{obj_idx}] fitted on a {w_}x{h_} crop; rendering at the "
                      f"scene's {_sw}x{_sh} with cx,cy recentred to "
                      f"{float(K_[0,0,2]):.1f},{float(K_[0,1,2]):.1f}", flush=True)
                h_, w_ = _sh, _sw
            print(f"[INFO] Object[{obj_idx}] render size: {w_}x{h_}", flush=True)
            runner_cache[obj_idx] = (r, cg, K_, h_, w_)
        return runner_cache[obj_idx]

    # ---- Distractor objects -------------------------------------------------------------------
    # config:
    #   distractors:
    #     - object_index: 0          # which object gsplat to use (index into object_sources)
    #       offset_m: [0.12, 0.0, 0.0]   # world offset from the TARGET's pose, in METRES
    # Metres, not COLMAP units: the offset is multiplied by delta_scale here, so a config value
    # means the same physical distance regardless of the reconstruction's gauge. Mixing those two
    # up is the single most common defect in this pipeline.
    distractor_specs = []
    for _spec in (cfg.get("distractors") or []):
        _idx = int(_spec.get("object_index", 0))
        _r, _cg, _, _, _ = _get_runner(_idx)
        _off_m = np.asarray(_spec.get("offset_m", [0.0, 0.0, 0.0]), dtype=float)
        distractor_specs.append({
            "runner": _r, "cfg": _cg,
            "offset": _off_m * float(cfg["delta_scale"]),
        })
        print(f"[INFO] Distractor: object[{_idx}] offset {_off_m} m "
              f"-> {_off_m * float(cfg['delta_scale'])} colmap units", flush=True)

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
            anchor_xy = None
            if per_demo_deltas is not None:
                demo_entry = per_demo_deltas.get(demo_name, {}) or {}
                anchor_sim = demo_entry.get("anchor_sim") or {}
                anchor_yaw = float(anchor_sim.get("yaw", 0.0))
                # ★ the anchor's XY too: the base perturbation rotates ABOUT THE ANCHOR
                # (base = ax+dx, ay+dy, ayaw+dyaw), so the analytic camera transform needs it.
                if "x" in anchor_sim and "y" in anchor_sim:
                    anchor_xy = (float(anchor_sim["x"]), float(anchor_sim["y"]))
                # ★ Use the SAME anchor the IK used (the robot's recorded base), or the analytic
                # camera would rotate about a different centre than the robot did -- an error of
                # dyaw * 2.83 cm. See ik_pipeline.py's [ANCHOR] note.
                if os.environ.get("ANCHOR_FROM_RECORDED_BASE", "1") == "1":
                    _src = cfg.get("source_h5_dir") or cfg.get("h5_demo_dir")
                    _h5 = os.path.join(_src, f"{demo_name}.h5") if _src else None
                    if _h5 and os.path.isfile(_h5):
                        try:
                            with h5py.File(_h5, "r") as _hf:
                                if "base" in _hf["obs"]:
                                    # start_stop holds GLOBAL frame indices (11031...), not h5 rows,
                                    # so it must NOT be used to index the h5. The base is constant
                                    # through a manipulation demo (measured drift 0.00 cm over
                                    # demo_32), so row 0 is the anchor.
                                    _ms = int(_hf.attrs.get("man_start_index", 0))
                                    # BASE_ANCHOR_ROW0=1 restores the OLD (buggy) row-0 anchor. Off by default; it exists only
                                    # so a "before" half can be generated for an A/B without reverting the fix globally.
                                    if os.environ.get("BASE_ANCHOR_ROW0", "0") == "1": _ms = 0
                                    # ROW 0 IS THE START OF THE APPROACH, NOT THE MANIPULATION BASE.
                                    # The old comment ("the base is constant through a manipulation demo")
                                    # was true of the manip-only capture. THIS capture carries a 170-frame
                                    # approach prefix in which the base DRIVES: measured on demo_71,
                                    # 44.76 cm and 55.2 deg between row 0 and row 170, then 0.00 cm after.
                                    # Anchoring at row 0 rotates every novel pose about a point ~45 cm from
                                    # the robot's real base -- zero error at dyaw=0, ~25 cm at 32 deg.
                                    _bb = np.asarray(_hf["obs"]["base"][_ms], dtype=np.float64)
                                    anchor_xy = (float(_bb[0]), float(_bb[1]))
                                    anchor_yaw = float(_bb[2])
                        except Exception as _e:
                            print(f"[WARN] {demo_name}: recorded-base anchor failed ({_e}); "
                                  f"using derived anchor", flush=True)

            print(f"[INFO] {demo_name}: {len(all_common_frames)} total frames, "
                  f"{len(sampled_frames)} sampled, "
                  f"{len(demo_cam_deltas)} deltas, robot={'yes' if has_robot else 'no'}, "
                  f"anchor_yaw={np.degrees(anchor_yaw):+.2f}°", flush=True)

            obj_world_override = None
            if os.environ.get("GRIPPER_ANCHOR_OBJECT", "") not in ("", "0", "false", "False"):
                obj_world_override = build_gripper_anchor(
                    demo_name, sampled_frames, scene_pose_dict, obj_pose_dict, cfg, start_stop)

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
                anchor_xy=anchor_xy,
                obj_world_override=obj_world_override,
                distractors=distractor_specs,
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
