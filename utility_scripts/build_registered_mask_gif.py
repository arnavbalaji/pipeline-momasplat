"""Build a side-by-side GIF of COLMAP-registered RGB | scene_mask | overlay.

Inputs:
  --sparse_dir   <colmap>/sparse/0  (where images.bin lives)
  --images_dir   shared_frames_<merged|merged_cropped>/
  --masks_dir    <colmap>/scene_masks/  (white = scene-only, black = object pixels carved out)
  --out_gif      output path
  --max_frames   sample at most this many frames (evenly), default 60
  --fps          gif fps, default 8
  --wandb_key    optional key under which to log to wandb (uses WANDB_RUN_ID env if set)

Designed to be called as a step inside run_scene_gsplat_with_gsam.py after
COLMAP completes and scene_masks/ exists. If WANDB_RUN_ID is set it resumes
that run and logs the GIF as a wandb.Video; otherwise it just writes the GIF
locally so the file can still be eyeballed.
"""
from __future__ import annotations
import argparse, os, struct, sys
import numpy as np


def read_registered_image_names(images_bin: str):
    """Yield image_name strings from a COLMAP images.bin file."""
    names = []
    with open(images_bin, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            f.read(4 + 4*4 + 3*8 + 4)  # IMAGE_ID, QVEC(4f64=32 wait QVEC is 4*8) → recompute
    # COLMAP binary layout (from scene/reconstruction.cc):
    #   uint32  IMAGE_ID
    #   double QW, QX, QY, QZ
    #   double TX, TY, TZ
    #   uint32 CAMERA_ID
    #   char[] NAME (null-terminated)
    #   uint64 NUM_POINTS2D
    #   { double X, Y; uint64 POINT3D_ID } * NUM_POINTS2D
    with open(images_bin, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            _img_id = struct.unpack("<I", f.read(4))[0]
            _qvec = struct.unpack("<4d", f.read(32))
            _tvec = struct.unpack("<3d", f.read(24))
            _cam_id = struct.unpack("<I", f.read(4))[0]
            chars = []
            while True:
                c = f.read(1)
                if c == b"\x00" or c == b"":
                    break
                chars.append(c)
            name = b"".join(chars).decode("utf-8", errors="replace")
            num_p2 = struct.unpack("<Q", f.read(8))[0]
            f.read(num_p2 * 24)
            names.append(name)
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sparse_dir", required=True)
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--masks_dir", required=True)
    ap.add_argument("--out_gif", required=True)
    ap.add_argument("--max_frames", type=int, default=60)
    ap.add_argument("--fps", type=int, default=8)
    ap.add_argument("--max_side", type=int, default=480, help="downsize each panel's long edge")
    ap.add_argument("--wandb_key", default="scene/registered_vs_mask")
    args = ap.parse_args()

    images_bin = os.path.join(args.sparse_dir, "images.bin")
    if not os.path.isfile(images_bin):
        print(f"[error] no images.bin at {images_bin}"); sys.exit(2)

    names = read_registered_image_names(images_bin)
    names = sorted(set(names))
    print(f"[registered_mask_gif] {len(names)} registered images")
    if len(names) > args.max_frames:
        step = len(names) / args.max_frames
        names = [names[int(round(i * step))] for i in range(args.max_frames)]
    print(f"[registered_mask_gif] sampled {len(names)} for GIF")

    import imageio.v2 as iio
    import cv2

    frames = []
    for nm in names:
        rgb_p = os.path.join(args.images_dir, nm)
        # mask filename mirrors image filename in scene_masks/
        mask_p = os.path.join(args.masks_dir, nm)
        if not os.path.isfile(rgb_p) or not os.path.isfile(mask_p):
            print(f"  skip (missing): {nm}")
            continue
        rgb = iio.imread(rgb_p)
        if rgb.ndim == 3 and rgb.shape[2] == 4:
            rgb = rgb[..., :3]
        mask = iio.imread(mask_p)
        if mask.ndim == 3:
            mask = mask[..., 0]
        mask_rgb = np.stack([mask, mask, mask], axis=-1)
        # overlay: red tint where scene mask says "carve out" (mask==0)
        overlay = rgb.copy().astype(np.float32)
        carve = mask < 128
        overlay[carve] = 0.4 * overlay[carve] + 0.6 * np.array([220, 30, 30], dtype=np.float32)
        overlay = np.clip(overlay, 0, 255).astype(np.uint8)

        H, W = rgb.shape[:2]
        max_side = args.max_side
        if max(H, W) > max_side:
            scale = max_side / max(H, W)
            new = (int(W*scale), int(H*scale))
            rgb       = cv2.resize(rgb, new)
            mask_rgb  = cv2.resize(mask_rgb, new, interpolation=cv2.INTER_NEAREST)
            overlay   = cv2.resize(overlay, new)

        # add 4-px white separator between panels
        sep = np.full((rgb.shape[0], 4, 3), 255, dtype=np.uint8)
        panel = np.concatenate([rgb, sep, mask_rgb, sep, overlay], axis=1)
        # caption strip
        cap_h = 24
        cap = np.full((cap_h, panel.shape[1], 3), 0, dtype=np.uint8)
        cv2.putText(cap, nm, (4, cap_h-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255,255,255), 1, cv2.LINE_AA)
        frames.append(np.concatenate([cap, panel], axis=0))

    if not frames:
        print("[registered_mask_gif] no frames built; abort"); sys.exit(3)
    os.makedirs(os.path.dirname(args.out_gif), exist_ok=True)
    iio.mimsave(args.out_gif, frames, fps=args.fps, loop=0)
    print(f"[registered_mask_gif] wrote {args.out_gif} ({len(frames)} frames)")

    # Optional wandb log (resume parent run via WANDB_RUN_ID env)
    if os.environ.get("WANDB_RUN_ID"):
        try:
            import wandb
            wandb.init(
                project=os.environ.get("WANDB_PROJECT", "3dmoma_pipeline"),
                id=os.environ["WANDB_RUN_ID"],
                resume="allow",
            )
            wandb.log({args.wandb_key: wandb.Video(args.out_gif, fps=args.fps, format="gif")})
            wandb.finish()
            print(f"[registered_mask_gif] logged to wandb run {os.environ['WANDB_RUN_ID']} as '{args.wandb_key}'")
        except Exception as e:
            print(f"[registered_mask_gif] wandb log failed: {e}")
    else:
        print("[registered_mask_gif] no WANDB_RUN_ID in env; skipped wandb log")


if __name__ == "__main__":
    main()
