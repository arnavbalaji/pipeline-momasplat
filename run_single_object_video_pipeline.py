#!/usr/bin/env python3
"""
End-to-end pipeline: video + object name -> segmentation + crop + Fastvggt run.

Steps (each skippable / resumable; outputs reused if present):
  1. extract_frames    : ffmpeg-style frame dump from <video> -> <out>/rgb/
  2. gsam              : HF Grounding DINO + SAM2 image predictor on frame 0
                          with prompt "<object>." -> <out>/gsam_outputs/
  3. sam2_video        : SAM2 video predictor propagates the bbox seed across
                          all frames -> <out>/masks_0/, <out>/masks_combined/
  4. crop              : largest no-padding square centered on frame-0 mask
                          centroid -> <out>/rgb_cropped/, <out>/masks_0_cropped/
                          (or fixed size via --crop-size, edge-padded if it
                          extends past image bounds)
  5. masked_rgb        : background blacked out -> <out>/masked_rgb_cropped/
  6. vggt              : Fastvggt eval_custom_colmap.py with bundle adjustment
                          on <out>/masked_rgb_cropped/, every Nth frame

Default --output-dir: <video_parent>/<video_stem>_<object>_seg

Each step prints what it's doing and skips if its output already exists.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

# ----------------------------------------------------------------------------
# External tool locations on this machine. Override via flags if you move them.
# ----------------------------------------------------------------------------
DEFAULTS = {
    "sam2_python":     "/home/ec2-user/miniconda3/envs/sam2/bin/python",
    "fastvggt_python": "/home/ec2-user/miniconda3/envs/fastvggt/bin/python",
    "gsam_repo":       "/data/sateesh/gsam2/Grounded-SAM-2",
    "gsam_script":     "grounded_sam2_hf_model_demo.py",
    "sam2_repo":       "/home/ec2-user/sam2-momasplat",
    "sam2_video":      "notebooks/run_sam_video.py",
    "fastvggt_repo":   "/home/ec2-user/Fastvggt",
    "fastvggt_script": "eval/eval_custom_colmap.py",
    "grounding_model": "IDEA-Research/grounding-dino-tiny",
    "manual_clicks_app": "/home/ec2-user/pipeline-momasplat/manual_clicks_app.py",
    "manual_clicks_port": 7862,
}


# ----------------------------------------------------------------------------
# Utilities
# ----------------------------------------------------------------------------
def run(cmd, cwd=None, env=None):
    print(f"\n+ [cwd={cwd or os.getcwd()}] " + " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=cwd, env=env, check=True)


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_") or "obj"


def listdir_imgs(d: Path):
    if not d.is_dir():
        return []
    return sorted(p for p in d.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))


# ----------------------------------------------------------------------------
# Step 1: extract frames from video
# ----------------------------------------------------------------------------
def step_extract_frames(video: Path, rgb_dir: Path, py: Path):
    if rgb_dir.is_dir() and listdir_imgs(rgb_dir):
        n = len(listdir_imgs(rgb_dir))
        print(f"[1/6] frames present: {n} in {rgb_dir} (skip)")
        return
    rgb_dir.mkdir(parents=True, exist_ok=True)
    snippet = (
        "import cv2, sys\n"
        f"v = cv2.VideoCapture(r'{video}')\n"
        "i = 0\n"
        "while True:\n"
        "    ok, f = v.read()\n"
        "    if not ok: break\n"
        f"    cv2.imwrite(rf'{rgb_dir}/{{i:05d}}.jpg', f, [cv2.IMWRITE_JPEG_QUALITY, 95]); i += 1\n"
        "v.release()\n"
        "print('extracted', i, 'frames')\n"
    )
    run([py, "-c", snippet])


# ----------------------------------------------------------------------------
# Step 2: GSAM (HF Grounding DINO + SAM2 image predictor) on frame 0
# ----------------------------------------------------------------------------
def step_gsam(frame0: Path, prompt: str, out_dir: Path, model_id: str, py: Path, repo: Path, script: str):
    out_json = out_dir / "grounded_sam2_hf_model_demo_results.json"
    if out_json.exists():
        print(f"[2/6] GSAM result present: {out_json} (skip)")
        return out_json
    out_dir.mkdir(parents=True, exist_ok=True)
    text = prompt.strip().lower().rstrip(".") + "."
    run([py, script,
         "--grounding-model", model_id,
         "--text-prompt", text,
         "--img-path", frame0,
         "--output-dir", out_dir],
        cwd=repo)
    if not out_json.exists():
        sys.exit(f"GSAM produced no result at {out_json}")
    return out_json


def _seed_is_box(start_clicks_json: Path) -> bool:
    """Detect whether start_clicks.json was produced by GSAM (single bbox
    [x1,y1,x2,y2]) or by manual_clicks_app (point list [[x,y],[x,y],...]).
    Returns True for box, False for points."""
    data = json.loads(start_clicks_json.read_text())
    for demo, entry in data.items():
        for k, v in entry.items():
            if k == "start_frame":
                continue
            if isinstance(v, list) and len(v) == 4 and all(isinstance(x, (int, float)) for x in v):
                return True
            return False
    raise SystemExit(f"no object entries in {start_clicks_json}")


def step_manual_clicks(out_dir: Path, rgb_dir: Path, clicks_root: Path,
                       clicks_path: Path, object_name: str,
                       py: Path, app_script: str, port: int):
    """Launch manual_clicks_app and block until the user hits Save & Quit
    (which writes start_clicks.json and os._exit(0)s the server)."""
    if clicks_path.exists():
        try:
            data = json.loads(clicks_path.read_text())
            if data.get("demo_0") and "0" in data["demo_0"]:
                print(f"[2/6] manual start_clicks.json present: {clicks_path} (skip)")
                return
        except Exception:
            pass

    clicks_root.mkdir(parents=True, exist_ok=True)
    demo0 = clicks_root / "demo_0"
    if demo0.is_symlink():
        demo0.unlink()
    elif demo0.exists():
        sys.exit(f"{demo0} exists and is not a symlink — refusing to clobber")
    demo0.symlink_to(out_dir.resolve())

    objects_json = clicks_root / "objects.json"
    objects_json.write_text(json.dumps(
        [{"name": object_name, "components": [object_name]}]))

    print(f"\n{'='*72}")
    print(f"Manual clicks for object={object_name!r}")
    print(f"  Open http://localhost:{port} in your browser (forward the port if remote).")
    print(f"  Annotate frame 0 with positive (green) clicks on the object.")
    print(f"  Hit 'Save & Quit' to write start_clicks.json and continue.")
    print(f"{'='*72}\n")
    cmd = [py, app_script,
           "--data_dir", clicks_root,
           "--output_clicks_json", clicks_path,
           "--objects_json", objects_json,
           "--port", port]
    run(cmd)
    if not clicks_path.exists():
        sys.exit(f"clicks app exited but no start_clicks.json at {clicks_path}")
    data = json.loads(clicks_path.read_text())
    if not data.get("demo_0") or "0" not in data["demo_0"]:
        sys.exit(f"start_clicks.json has no demo_0/'0' entry: {data}")


def step_make_clicks(gsam_json: Path, clicks_path: Path, prompt: str):
    if clicks_path.exists():
        print(f"[3a/6] start_clicks.json present: {clicks_path} (skip)")
        return
    res = json.loads(gsam_json.read_text())
    anns = res.get("annotations", [])
    if not anns:
        sys.exit(f"GSAM detected no '{prompt}' on frame 0. "
                 f"Try a more specific prompt or lower the threshold.")
    # Pick the highest-confidence detection.
    best = max(anns, key=lambda a: a.get("score", 0.0))
    print(f"[3a/6] using GSAM detection: class='{best['class_name']}' "
          f"score={best['score']:.3f} bbox={[round(v, 1) for v in best['bbox']]}")
    clicks_path.parent.mkdir(parents=True, exist_ok=True)
    clicks_path.write_text(json.dumps(
        {"demo_0": {"start_frame": 0, "0": best["bbox"]}}, indent=2))


# ----------------------------------------------------------------------------
# Step 3: SAM2 video propagation
# ----------------------------------------------------------------------------
def step_sam2_video(out_dir: Path, rgb_dir: Path, clicks_root: Path, py: Path, repo: Path, script: str):
    masks0 = out_dir / "masks_0"
    n_rgb = len(listdir_imgs(rgb_dir))
    if masks0.is_dir() and len(listdir_imgs(masks0)) == n_rgb and (out_dir / "masks_combined").is_dir():
        print(f"[3b/6] SAM2 masks present ({len(listdir_imgs(masks0))}/{n_rgb}) (skip)")
        return
    # The SAM2 video script walks <root>/<demo>/rgb/ and writes masks under
    # <root>/<demo>/masks_*. We point demo_0 at out_dir so masks land in place.
    clicks_root.mkdir(parents=True, exist_ok=True)
    demo0 = clicks_root / "demo_0"
    if demo0.is_symlink():
        demo0.unlink()
    elif demo0.exists():
        sys.exit(f"{demo0} exists and is not a symlink — refusing to clobber")
    demo0.symlink_to(out_dir.resolve())
    cmd = [py, script,
           "--root_dir", clicks_root,
           "--num_objects", 1]
    if _seed_is_box(clicks_root / "start_clicks.json"):
        cmd.append("--use_box_prompt")
    run(cmd, cwd=repo)


# ----------------------------------------------------------------------------
# Step 4: square crop (single fixed crop applied identically to all frames)
# ----------------------------------------------------------------------------
def _max_no_pad_square_side(cx: int, cy: int, w: int, h: int) -> int:
    """Largest even square side that fits in [0,w)x[0,h) when centered on
    (cx, cy) with no padding. Returns 2 * min(cx, cy, w-1-cx, h-1-cy)."""
    side = 2 * min(cx, cy, w - 1 - cx, h - 1 - cy)
    return max(side, 0)


def step_crop_raw(rgb_dir: Path, rgb_out: Path, mp4_out: Path,
                  bbox: list, fps: int, py: Path):
    """Crop every frame with an explicit [x0,y0,x1,y1] bbox (edge-pads if it
    extends past image bounds). No mask, no overlay — used by --no-segmentation."""
    n = len(listdir_imgs(rgb_dir))
    if rgb_out.is_dir() and len(listdir_imgs(rgb_out)) == n:
        print(f"[crop_raw] present ({n}) (skip)")
        return
    x0, y0, x1, y1 = [int(v) for v in bbox]
    snippet = f"""
import cv2
from pathlib import Path
from natsort import natsorted

rgb_dir = Path(r'{rgb_dir}')
rgb_out = Path(r'{rgb_out}')
mp4_out = Path(r'{mp4_out}')
fps = {fps}
x0, y0, x1, y1 = {x0}, {y0}, {x1}, {y1}
W, H = x1 - x0, y1 - y0
rgb_out.mkdir(parents=True, exist_ok=True)

frames = natsorted(p.name for p in rgb_dir.iterdir()
                   if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
sample = cv2.imread(str(rgb_dir / frames[0]))
ih, iw = sample.shape[:2]
pl, pt = max(0, -x0), max(0, -y0)
pr, pb = max(0, x1 - iw), max(0, y1 - ih)
sx, sy = x0 + pl, y0 + pt
print(f'bbox=[{{x0}},{{y0}},{{x1}},{{y1}}] on {{iw}}x{{ih}} pad L={{pl}} T={{pt}} R={{pr}} B={{pb}} -> out {{W}}x{{H}}')

vw = cv2.VideoWriter(str(mp4_out), cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))
for fn in frames:
    rgb = cv2.imread(str(rgb_dir / fn))
    rgb_p = cv2.copyMakeBorder(rgb, pt, pb, pl, pr, cv2.BORDER_REPLICATE)
    rgb_c = rgb_p[sy:sy+H, sx:sx+W]
    cv2.imwrite(str(rgb_out / (Path(fn).stem + '.jpg')), rgb_c, [cv2.IMWRITE_JPEG_QUALITY, 92])
    vw.write(rgb_c)
vw.release()
print(f'wrote {{len(frames)}} cropped frames to {{rgb_out}}')
"""
    run([py, "-c", snippet])


def step_crop(out_dir: Path, rgb_dir: Path, mask_dir: Path,
              rgb_out: Path, mask_out: Path, ov_out: Path, mp4_out: Path,
              size: int | None, fps: int, py: Path):
    n = len(listdir_imgs(rgb_dir))
    if (rgb_out.is_dir() and len(listdir_imgs(rgb_out)) == n
            and mask_out.is_dir() and len(listdir_imgs(mask_out)) == n):
        print(f"[4/6] cropped frames+masks present ({n}) (skip)")
        return
    snippet = f"""
import cv2, json, numpy as np, os
from pathlib import Path
from natsort import natsorted

rgb_dir = Path(r'{rgb_dir}')
mask_dir = Path(r'{mask_dir}')
rgb_out = Path(r'{rgb_out}')
mask_out = Path(r'{mask_out}')
ov_out = Path(r'{ov_out}')
mp4_out = Path(r'{mp4_out}')
explicit_size = {repr(size)}
fps = {fps}

frames = natsorted(p.name for p in rgb_dir.iterdir()
                   if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
m0 = cv2.imread(str(mask_dir / (Path(frames[0]).stem + '.png')), cv2.IMREAD_UNCHANGED)
if m0.ndim == 3: m0 = m0[..., 0]
ys, xs = np.where(m0 > 0)
cx, cy = int(round(xs.mean())), int(round(ys.mean()))
H, W = m0.shape[:2]

if explicit_size is None:
    side = 2 * min(cx, cy, W - 1 - cx, H - 1 - cy)
    side = max((side // 32) * 32, 64)  # multiple of 32 for ML kernel friendliness
    print(f'auto crop side = {{side}} (max no-pad: {{2*min(cx, cy, W-1-cx, H-1-cy)}})')
else:
    side = int(explicit_size)
    print(f'crop side = {{side}} (explicit)')

half = side // 2
x0, y0 = cx - half, cy - half
x1, y1 = x0 + side, y0 + side
pl, pt = max(0, -x0), max(0, -y0)
pr, pb = max(0, x1 - W), max(0, y1 - H)
sx, sy = x0 + pl, y0 + pt
print(f'centroid=({{cx}},{{cy}}) crop=[{{x0}},{{y0}},{{x1}},{{y1}}] on {{W}}x{{H}} pad L={{pl}} T={{pt}} R={{pr}} B={{pb}}')

for d in (rgb_out, mask_out, ov_out):
    d.mkdir(parents=True, exist_ok=True)

vw = cv2.VideoWriter(str(mp4_out), cv2.VideoWriter_fourcc(*'mp4v'), fps, (side, side))
for fn in frames:
    stem = Path(fn).stem
    rgb = cv2.imread(str(rgb_dir / fn))
    m = cv2.imread(str(mask_dir / (stem + '.png')), cv2.IMREAD_UNCHANGED)
    if m is None: continue
    if m.ndim == 3: m = m[..., 0]
    rgb_p = cv2.copyMakeBorder(rgb, pt, pb, pl, pr, cv2.BORDER_REPLICATE)
    m_p   = cv2.copyMakeBorder(m,   pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=0)
    rgb_c = rgb_p[sy:sy+side, sx:sx+side]
    m_c   = m_p[sy:sy+side, sx:sx+side]
    cv2.imwrite(str(rgb_out / (stem + '.jpg')), rgb_c, [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(mask_out / (stem + '.png')), m_c)
    mb = (m_c > 0).astype(np.uint8)
    red = np.zeros_like(rgb_c); red[..., 2] = 255
    a = (mb[..., None] * 0.45).astype(np.float32)
    ov = (rgb_c.astype(np.float32) * (1 - a) + red.astype(np.float32) * a).astype(np.uint8)
    cnts, _ = cv2.findContours(mb, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(ov, cnts, -1, (0, 255, 255), 2)
    cv2.imwrite(str(ov_out / (stem + '.jpg')), ov, [cv2.IMWRITE_JPEG_QUALITY, 88])
    vw.write(ov)
vw.release()
print(f'wrote {{len(frames)}} cropped frames to {{rgb_out}}')
"""
    run([py, "-c", snippet])


# ----------------------------------------------------------------------------
# Step 5: masked RGB (background blacked out)
# ----------------------------------------------------------------------------
def step_masked_rgb(rgb_dir: Path, mask_dir: Path, out_dir: Path, mp4_out: Path,
                    fps: int, py: Path, bg_color=(255, 255, 255)):
    """Background pixels filled with bg_color (default white) — vggt feature
    extraction does much better than with black, which produces phantom
    features along the cropped silhouette."""
    n = len(listdir_imgs(rgb_dir))
    if out_dir.is_dir() and len(listdir_imgs(out_dir)) == n:
        print(f"[5/6] masked RGB present ({n}) (skip)")
        return
    snippet = f"""
import cv2, numpy as np
from pathlib import Path
from natsort import natsorted
rgb_dir = Path(r'{rgb_dir}')
mask_dir = Path(r'{mask_dir}')
out_dir = Path(r'{out_dir}')
mp4_out = Path(r'{mp4_out}')
fps = {fps}
bg = np.array({tuple(int(c) for c in bg_color)}, dtype=np.uint8)  # BGR
out_dir.mkdir(parents=True, exist_ok=True)
frames = natsorted(p.name for p in rgb_dir.iterdir()
                   if p.suffix.lower() in ('.jpg','.jpeg','.png'))
sample = cv2.imread(str(rgb_dir / frames[0])); h, w = sample.shape[:2]
vw = cv2.VideoWriter(str(mp4_out), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
for fn in frames:
    stem = Path(fn).stem
    rgb = cv2.imread(str(rgb_dir / fn))
    m = cv2.imread(str(mask_dir / (stem + '.png')), cv2.IMREAD_UNCHANGED)
    if m.ndim == 3: m = m[..., 0]
    mb = (m > 0)[..., None]
    out = np.where(mb, rgb, bg).astype(np.uint8)
    cv2.imwrite(str(out_dir / (stem + '.jpg')), out, [cv2.IMWRITE_JPEG_QUALITY, 92])
    vw.write(out)
vw.release()
print('wrote', len(frames), 'masked RGB ->', out_dir)
"""
    run([py, "-c", snippet])


# ----------------------------------------------------------------------------
# Step 6: Fastvggt eval_custom_colmap
# ----------------------------------------------------------------------------
def step_vggt(out_dir: Path, masked_rgb_dir: Path, sampling_rate: int, use_ba: bool,
              max_reproj: float, wandb_name: str, wandb_mode: str,
              extra_vggt_args: list[str], py: Path, repo: Path, script: str):
    run_dir = out_dir / "fastvggt_run"
    sparse_done = run_dir / ("sparse_ba" if use_ba else "sparse")
    if sparse_done.is_dir():
        print(f"[6/6] vggt outputs present at {sparse_done} (skip)")
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    images_link = run_dir / "images"
    if images_link.is_symlink():
        images_link.unlink()
    elif images_link.exists():
        sys.exit(f"{images_link} exists and is not a symlink — refusing to clobber")
    images_link.symlink_to(masked_rgb_dir.resolve())

    cmd = [py, script,
           "--data_path", run_dir / "images",
           "--output_path", run_dir,
           "--wandb_name", wandb_name,
           "--max_reproj_error", max_reproj]
    if use_ba:
        cmd.append("--use_ba")
    if sampling_rate > 1:
        cmd += ["--sample", "--sampling_rate", sampling_rate]
    cmd += list(extra_vggt_args)

    env = os.environ.copy()
    if wandb_mode != "online":
        env["WANDB_MODE"] = wandb_mode
    run(cmd, cwd=repo, env=env)


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path, help="input video file")
    ap.add_argument("object_name", type=str, help='target text prompt for GSAM, e.g. "cup"')
    ap.add_argument("--output-dir", type=Path, default=None,
                    help="output dir (default: <video_parent>/<video_stem>_<object>_seg)")
    ap.add_argument("--crop-size", type=int, default=None,
                    help="square crop side in px; default = largest no-padding square (rounded to /32)")
    ap.add_argument("--fps", type=int, default=15, help="output mp4 framerate (default 15)")
    ap.add_argument("--vggt-sampling-rate", type=int, default=4,
                    help="run vggt on every Nth image (default 4)")
    ap.add_argument("--vggt-no-ba", action="store_true",
                    help="disable bundle adjustment (default: --use_ba is on)")
    ap.add_argument("--vggt-max-reproj", type=float, default=40.0,
                    help="--max_reproj_error for eval_custom_colmap (default 40)")
    ap.add_argument("--vggt-extra-args", nargs=argparse.REMAINDER, default=[],
                    help="anything after this is forwarded verbatim to eval_custom_colmap.py")
    ap.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online",
                    help="WANDB_MODE for the vggt run (default online; needs WANDB_API_KEY)")
    ap.add_argument("--wandb-name", default=None,
                    help="--wandb_name for vggt (default: <video_stem>_<object>_vggt)")
    ap.add_argument("--grounding-model", default=DEFAULTS["grounding_model"],
                    help=f"HF Grounding DINO model id (default {DEFAULTS['grounding_model']})")
    ap.add_argument("--no-segmentation", action="store_true",
                    help="skip GSAM/SAM2/masked-rgb entirely; just extract frames, "
                         "crop with --crop-bbox, and run vggt on the raw cropped frames")
    ap.add_argument("--crop-bbox", nargs=4, type=int, default=None,
                    metavar=("X0", "Y0", "X1", "Y1"),
                    help="explicit crop window in source-image pixels; required with "
                         "--no-segmentation. Need not be square — will be resized to "
                         "square by --crop-size if set, otherwise used as-is.")
    ap.add_argument("--manual-clicks", action="store_true",
                    help="skip GSAM; launch manual_clicks_app for the user to "
                         "annotate frame 0 with positive/negative clicks")
    ap.add_argument("--manual-clicks-port", type=int,
                    default=DEFAULTS["manual_clicks_port"],
                    help=f"port for manual_clicks_app (default {DEFAULTS['manual_clicks_port']})")
    ap.add_argument("--manual-clicks-app", default=DEFAULTS["manual_clicks_app"],
                    help="path to manual_clicks_app.py")
    ap.add_argument("--skip-vggt", action="store_true",
                    help="run only segmentation + cropping; stop before vggt")
    ap.add_argument("--skip-crop", action="store_true",
                    help="run only segmentation; stop before cropping")
    # Tool-location overrides (rare).
    ap.add_argument("--sam2-python", default=DEFAULTS["sam2_python"])
    ap.add_argument("--fastvggt-python", default=DEFAULTS["fastvggt_python"])
    ap.add_argument("--gsam-repo", default=DEFAULTS["gsam_repo"])
    ap.add_argument("--gsam-script", default=DEFAULTS["gsam_script"])
    ap.add_argument("--sam2-repo", default=DEFAULTS["sam2_repo"])
    ap.add_argument("--sam2-video", default=DEFAULTS["sam2_video"])
    ap.add_argument("--fastvggt-repo", default=DEFAULTS["fastvggt_repo"])
    ap.add_argument("--fastvggt-script", default=DEFAULTS["fastvggt_script"])
    args = ap.parse_args()

    video = args.video.resolve()
    if not video.is_file():
        sys.exit(f"video not found: {video}")
    obj_slug = slug(args.object_name)
    if args.output_dir is None:
        args.output_dir = video.parent / f"{video.stem}_{obj_slug}_seg"
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rgb_dir          = out_dir / "rgb"
    gsam_out_dir     = out_dir / "gsam_outputs"
    clicks_root      = out_dir / "clicks_root"
    clicks_path      = clicks_root / "start_clicks.json"
    mask_dir         = out_dir / "masks_0"
    rgb_cropped      = out_dir / "rgb_cropped"
    mask_cropped     = out_dir / "masks_0_cropped"
    overlay_cropped  = out_dir / "overlay_cup_cropped"
    overlay_mp4      = out_dir / "overlay_cup_cropped.mp4"
    masked_rgb       = out_dir / "masked_rgb_cropped"
    masked_rgb_mp4   = out_dir / "masked_rgb_cropped.mp4"
    wandb_name       = args.wandb_name or f"{video.stem}_{obj_slug}_vggt"
    sam2_py          = Path(args.sam2_python)
    fastvggt_py      = Path(args.fastvggt_python)

    print(f"video       = {video}")
    print(f"object      = {args.object_name!r} (slug={obj_slug})")
    print(f"output_dir  = {out_dir}")
    print(f"wandb_name  = {wandb_name}  mode={args.wandb_mode}")
    print(f"vggt sampling_rate = {args.vggt_sampling_rate}  use_ba={not args.vggt_no_ba}")

    # 1
    step_extract_frames(video, rgb_dir, sam2_py)
    frames = listdir_imgs(rgb_dir)
    if not frames:
        sys.exit("no frames extracted from video")
    frame0 = frames[0]

    if args.no_segmentation:
        if not args.crop_bbox:
            sys.exit("--no-segmentation requires --crop-bbox X0 Y0 X1 Y1")
        # No GSAM / SAM2 / masked-rgb. Just crop raw frames and feed to vggt.
        step_crop_raw(rgb_dir, rgb_cropped, overlay_mp4,
                      args.crop_bbox, args.fps, sam2_py)
        vggt_input = rgb_cropped
    else:
        # 2 + 3a (auto: GSAM, or manual: clicks app)
        if args.manual_clicks:
            step_manual_clicks(out_dir, rgb_dir, clicks_root, clicks_path,
                               obj_slug, sam2_py, args.manual_clicks_app,
                               args.manual_clicks_port)
        else:
            gsam_json = step_gsam(frame0, args.object_name, gsam_out_dir,
                                  args.grounding_model, sam2_py,
                                  Path(args.gsam_repo), args.gsam_script)
            step_make_clicks(gsam_json, clicks_path, args.object_name)

        # 3b
        step_sam2_video(out_dir, rgb_dir, clicks_root,
                        sam2_py, Path(args.sam2_repo), args.sam2_video)

        if args.skip_crop:
            print("--skip-crop set; stopping after segmentation.")
            return

        # 4 + 5
        step_crop(out_dir, rgb_dir, mask_dir,
                  rgb_cropped, mask_cropped, overlay_cropped, overlay_mp4,
                  args.crop_size, args.fps, sam2_py)
        step_masked_rgb(rgb_cropped, mask_cropped, masked_rgb, masked_rgb_mp4,
                        args.fps, sam2_py)
        vggt_input = masked_rgb

    if args.skip_vggt:
        print("--skip-vggt set; stopping before vggt.")
        return

    # 6
    step_vggt(out_dir, vggt_input,
              sampling_rate=args.vggt_sampling_rate,
              use_ba=(not args.vggt_no_ba),
              max_reproj=args.vggt_max_reproj,
              wandb_name=wandb_name,
              wandb_mode=args.wandb_mode,
              extra_vggt_args=args.vggt_extra_args,
              py=fastvggt_py, repo=Path(args.fastvggt_repo),
              script=args.fastvggt_script)

    print(f"\n[done] outputs in {out_dir}")


if __name__ == "__main__":
    main()
