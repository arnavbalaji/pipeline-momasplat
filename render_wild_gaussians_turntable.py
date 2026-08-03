import argparse
import os

import numpy as np
from PIL import Image
from tqdm import tqdm

from nerfbaselines import load_checkpoint
from processing_utils.object_render_utils import (
    canonical_turntable_poses,
    save_mp4_and_frames,
)
from processing_utils.scene_render_utils import load_colmap_cameras, make_camera, render_frame


def _dataset_camtoworlds(dataset):
    cameras = dataset["cameras"]
    poses = []
    for idx in range(len(dataset["image_paths"])):
        pose34 = cameras[idx].poses
        pose44 = np.eye(4, dtype=np.float64)
        pose44[:3, :] = pose34
        poses.append(pose44)
    return np.stack(poses, axis=0)


def render_canonical_turntable(dataset, method, out_dir, latitudes_deg, frames_per_latitude,
                               output_stem=None, radius_scale=1.0, radius_override=None,
                               save_frames=False, fps=5, anchor_index=0):
    camtoworlds = _dataset_camtoworlds(dataset)
    poses, stem, orbit_frame = canonical_turntable_poses(
        camtoworlds,
        latitudes_deg=latitudes_deg,
        frames_per_latitude=frames_per_latitude,
        radius_scale=radius_scale,
        radius_override=radius_override,
        output_stem=output_stem,
    )

    anchor_camera = dataset["cameras"][anchor_index]
    print(
        "[Canonical] "
        f"look-at=[{orbit_frame['look_at'][0]:.3f}, {orbit_frame['look_at'][1]:.3f}, {orbit_frame['look_at'][2]:.3f}] "
        f"axis=[{orbit_frame['orbit_axis'][0]:.3f}, {orbit_frame['orbit_axis'][1]:.3f}, {orbit_frame['orbit_axis'][2]:.3f}] "
        f"radius={orbit_frame['radius']:.3f} "
        f"latitudes={latitudes_deg} "
        f"anchor_index={anchor_index}",
        flush=True,
    )

    frames_pil = []
    for pose34 in tqdm(poses, desc="Canonical turntable"):
        camera = make_camera(
            pose34,
            anchor_camera.intrinsics,
            anchor_camera.image_sizes,
            anchor_camera.camera_models,
        )
        outputs = render_frame(method, camera)
        frames_pil.append(Image.fromarray(outputs["color"]))

    return save_mp4_and_frames(frames_pil, out_dir, stem, "turntable", save_frames, fps)


def _parse_latitudes(raw_value):
    return [float(token.strip()) for token in raw_value.split(",") if token.strip()]


def main():
    parser = argparse.ArgumentParser(
        description="Render one canonical multi-latitude turntable from a WildGaussians checkpoint."
    )
    parser.add_argument("--checkpoint", required=True, help="Path to WildGaussians checkpoint directory, e.g. checkpoint-7000")
    parser.add_argument("--input_bundle", required=True, help="Path to the matching input bundle with images/ and sparse/")
    parser.add_argument("--out_dir", required=True, help="Output directory for MP4 and optional frames")
    parser.add_argument("--latitudes_deg", type=_parse_latitudes, default=[0.0, 30.0], help="Comma-separated orbit latitudes in degrees")
    parser.add_argument("--frames_per_latitude", type=int, default=60, help="Frames for each 360-degree latitude segment")
    parser.add_argument("--fps", type=int, default=5, help="Output video frame rate")
    parser.add_argument("--output_stem", default=None, help="Optional output stem")
    parser.add_argument("--radius_scale", type=float, default=1.0, help="Scale factor applied to the auto-derived canonical radius")
    parser.add_argument("--radius_override", type=float, default=None, help="Override canonical orbit radius")
    parser.add_argument("--anchor_index", type=int, default=0, help="Training camera metadata to reuse for intrinsics and appearance context")
    parser.add_argument("--save_frames", action="store_true", help="Also save individual PNG frames")
    args = parser.parse_args()

    print(f"[INFO] checkpoint:  {args.checkpoint}", flush=True)
    print(f"[INFO] input_bundle: {args.input_bundle}", flush=True)
    print(f"[INFO] out_dir:      {args.out_dir}", flush=True)
    os.makedirs(args.out_dir, exist_ok=True)

    dataset = load_colmap_cameras(
        args.input_bundle,
        images_dir=os.path.join(args.input_bundle, "images"),
    )

    with load_checkpoint(args.checkpoint, backend="python") as (method, _):
        mp4_path = render_canonical_turntable(
            dataset, method, args.out_dir,
            latitudes_deg=args.latitudes_deg,
            frames_per_latitude=args.frames_per_latitude,
            output_stem=args.output_stem,
            radius_scale=args.radius_scale,
            radius_override=args.radius_override,
            save_frames=args.save_frames,
            fps=args.fps,
            anchor_index=args.anchor_index,
        )
    print(f"[DONE] Canonical turntable saved to {mp4_path}", flush=True)


if __name__ == "__main__":
    main()
