#!/usr/bin/env python3
"""Extend an existing COLMAP seed model with additional images.

This script intentionally does not use VGGT camera predictions for new images.
It uses the existing reconstruction as the 3D anchor, VGGSfM as a 2D tracker,
and COLMAP's image_registrator for absolute pose estimation.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from itertools import combinations
import json
import math
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
FASTVGGT_ROOT = REPO_ROOT / "Fastvggt"
if str(FASTVGGT_ROOT) not in sys.path:
    sys.path.insert(0, str(FASTVGGT_ROOT))

import pycolmap  # noqa: E402
import torch  # noqa: E402
from vggt.dependency.vggsfm_utils import (  # noqa: E402
    build_vggsfm_tracker,
    predict_tracks_in_chunks,
)


@dataclass(frozen=True)
class SeedAnchorSet:
    image_id: int
    image_name: str
    keypoint_indices: np.ndarray
    point3D_ids: np.ndarray
    points_xy_full: np.ndarray
    points_xy_track: np.ndarray


@dataclass
class CandidateObservation:
    xy: np.ndarray
    score: float
    source_seed_image_id: int
    source_seed_keypoint_idx: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extend a COLMAP seed model with candidate images using VGGSfM "
            "correspondences and COLMAP image_registrator."
        )
    )
    parser.add_argument(
        "--seed_model",
        type=Path,
        default=REPO_ROOT / "first_images/bbox_tracks_fullframe_init/sparse_ba",
    )
    parser.add_argument(
        "--image_dir",
        type=Path,
        default=REPO_ROOT / "no_mask_images",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=REPO_ROOT / "first_images/base_image_set_extension_experiments",
    )
    parser.add_argument("--colmap_bin", default="colmap")
    parser.add_argument("--tracker_weights", type=Path, default=None)
    parser.add_argument("--track_max_side", type=int, default=768)
    parser.add_argument("--candidate_batch_size", type=int, default=12)
    parser.add_argument("--anchors_per_seed", type=int, default=4096)
    parser.add_argument("--track_chunk_size", type=int, default=1024)
    parser.add_argument(
        "--max_candidates",
        type=int,
        default=None,
        help="Optional debug limit on candidate images.",
    )
    parser.add_argument("--visibility_thresh", type=float, default=0.2)
    parser.add_argument("--min_pair_matches", type=int, default=40)
    parser.add_argument("--abs_pose_max_error", type=float, default=12.0)
    parser.add_argument("--abs_pose_min_num_inliers", type=int, default=30)
    parser.add_argument(
        "--modify_existing_frames",
        action="store_true",
        help=(
            "Allow COLMAP image_registrator to move seed image poses during "
            "registration by passing --Mapper.fix_existing_images 0. By "
            "default seed image poses stay fixed."
        ),
    )
    parser.add_argument(
        "--run_global_ba",
        action="store_true",
        help=(
            "Run a final COLMAP bundle_adjuster pass after image registration. "
            "This is the refinement mode to test whether the added images "
            "improve the existing reconstruction."
        ),
    )
    parser.add_argument(
        "--tracker_dtype",
        choices=("auto", "float32", "float16", "bfloat16"),
        default="auto",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--random_seed", type=int, default=0)
    return parser.parse_args()


def resolve_dtype(device: str, requested: str) -> torch.dtype:
    if requested == "float32" or device == "cpu":
        return torch.float32
    if requested == "float16":
        return torch.float16
    if requested == "bfloat16":
        return torch.bfloat16
    return torch.float16


def list_images(image_dir: Path) -> list[Path]:
    suffixes = {".jpg", ".jpeg", ".png"}
    return sorted(p for p in image_dir.iterdir() if p.suffix.lower() in suffixes)


def compute_track_size(width: int, height: int, max_side: int) -> tuple[int, int]:
    scale = min(1.0, max_side / max(width, height))
    track_w = max(16, int(round(width * scale / 8.0) * 8))
    track_h = max(16, int(round(height * scale / 8.0) * 8))
    return track_w, track_h


def load_image_tensor(path: Path, track_size: tuple[int, int]) -> torch.Tensor:
    image = Image.open(path).convert("RGB")
    image = image.resize(track_size, Image.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1)


def reconstruction_image_map(reconstruction: pycolmap.Reconstruction) -> dict[str, pycolmap.Image]:
    return {image.name: image for image in reconstruction.images.values()}


def active_seed_image_ids(reconstruction: pycolmap.Reconstruction) -> set[int]:
    result = set()
    for image_id, image in reconstruction.images.items():
        if not image.registered:
            continue
        if any(point.has_point3D() for point in image.points2D):
            result.add(int(image_id))
    return result


def seed_keypoints_by_image(
    reconstruction: pycolmap.Reconstruction,
    active_image_ids: set[int] | None = None,
) -> dict[int, np.ndarray]:
    result = {}
    for image_id, image in reconstruction.images.items():
        if active_image_ids is not None and int(image_id) not in active_image_ids:
            continue
        result[image_id] = np.asarray([point.xy for point in image.points2D], dtype=np.float32)
    return result


def build_anchor_sets(
    reconstruction: pycolmap.Reconstruction,
    active_image_ids: set[int],
    image_paths_by_name: dict[str, Path],
    full_size: tuple[int, int],
    track_size: tuple[int, int],
    anchors_per_seed: int,
    rng: np.random.Generator,
) -> list[SeedAnchorSet]:
    full_w, full_h = full_size
    track_w, track_h = track_size
    scale = np.asarray([track_w / full_w, track_h / full_h], dtype=np.float64)
    anchors = []

    for image_id, image in sorted(reconstruction.images.items()):
        if int(image_id) not in active_image_ids:
            continue
        if image.name not in image_paths_by_name:
            raise FileNotFoundError(f"Seed image {image.name} is missing from image_dir")

        keypoint_indices = []
        point3D_ids = []
        points_xy_full = []
        for point2D_idx, point in enumerate(image.points2D):
            if not point.has_point3D():
                continue
            xy = np.asarray(point.xy, dtype=np.float64)
            if not (0 <= xy[0] < full_w and 0 <= xy[1] < full_h):
                continue
            keypoint_indices.append(point2D_idx)
            point3D_ids.append(int(point.point3D_id))
            points_xy_full.append(xy)

        keypoint_indices = np.asarray(keypoint_indices, dtype=np.int64)
        point3D_ids = np.asarray(point3D_ids, dtype=np.int64)
        points_xy_full = np.asarray(points_xy_full, dtype=np.float64)
        if keypoint_indices.size == 0:
            print(f"[anchors] skipping seed image with no valid 3D anchors: {image.name}")
            continue
        if keypoint_indices.size > anchors_per_seed:
            choice = rng.choice(keypoint_indices.size, size=anchors_per_seed, replace=False)
            keypoint_indices = keypoint_indices[choice]
            point3D_ids = point3D_ids[choice]
            points_xy_full = points_xy_full[choice]

        anchors.append(
            SeedAnchorSet(
                image_id=int(image_id),
                image_name=image.name,
                keypoint_indices=keypoint_indices,
                point3D_ids=point3D_ids,
                points_xy_full=points_xy_full,
                points_xy_track=points_xy_full * scale,
            )
        )

    return anchors


def make_tracker(device: str, dtype: torch.dtype, weights: Path | None):
    tracker = build_vggsfm_tracker(None if weights is None else str(weights))
    tracker = tracker.to(device=device, dtype=dtype).eval()
    return tracker


def track_seed_to_candidates(
    tracker,
    seed_image: torch.Tensor,
    candidate_images: list[torch.Tensor],
    seed_fmap: torch.Tensor | None,
    candidate_fmaps: list[torch.Tensor] | None,
    query_points_track: np.ndarray,
    full_size: tuple[int, int],
    device: str,
    dtype: torch.dtype,
    chunk_size: int,
    fine_tracking: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return candidate tracks in full-frame coordinates and visibility scores."""
    autocast_context = (
        torch.cuda.amp.autocast(dtype=dtype)
        if device.startswith("cuda") and dtype != torch.float32
        else nullcontext()
    )
    with torch.no_grad(), autocast_context:
        images = torch.stack([seed_image, *candidate_images], dim=0)
        if seed_fmap is not None and candidate_fmaps is not None:
            fmaps = torch.stack([seed_fmap, *candidate_fmaps], dim=0)
        else:
            fmaps = tracker.process_images_to_fmaps(images)
        query_points = torch.from_numpy(query_points_track.astype(np.float32)).to(
            device=device, dtype=dtype
        )[None]
        chunks = list(torch.split(query_points, chunk_size, dim=1))
        tracks, visibility, _ = predict_tracks_in_chunks(
            tracker,
            images[None],
            chunks,
            fmaps[None],
            fine_tracking=fine_tracking,
        )
        tracks = tracks.squeeze(0).float().cpu().numpy()
        visibility = visibility.squeeze(0).float().cpu().numpy()

    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    _, track_h, track_w = seed_image.shape
    full_w, full_h = full_size
    tracks[..., 0] *= full_w / track_w
    tracks[..., 1] *= full_h / track_h
    return tracks[1:], visibility[1:]


def collect_candidate_observations(
    reconstruction: pycolmap.Reconstruction,
    image_paths_by_name: dict[str, Path],
    candidate_names: list[str],
    anchors: list[SeedAnchorSet],
    track_size: tuple[int, int],
    full_size: tuple[int, int],
    args: argparse.Namespace,
) -> dict[str, dict[int, CandidateObservation]]:
    dtype = resolve_dtype(args.device, args.tracker_dtype)
    tracker = make_tracker(args.device, dtype, args.tracker_weights)
    observations = {name: {} for name in candidate_names}
    image_tensor_cache: dict[str, torch.Tensor] = {}
    fmap_cache: dict[str, torch.Tensor] = {}

    def image_tensor(image_name: str) -> torch.Tensor:
        cached = image_tensor_cache.get(image_name)
        if cached is None:
            cached = load_image_tensor(
                image_paths_by_name[image_name],
                track_size,
            ).to(device=args.device, dtype=dtype)
            image_tensor_cache[image_name] = cached
        return cached

    def image_fmap(image_name: str) -> torch.Tensor:
        cached = fmap_cache.get(image_name)
        if cached is None:
            with torch.no_grad():
                cached = tracker.process_images_to_fmaps(image_tensor(image_name)[None])[0]
            fmap_cache[image_name] = cached
        return cached

    for seed_number, anchor in enumerate(anchors, start=1):
        print(
            f"[tracking] seed {seed_number}/{len(anchors)} {anchor.image_name}: "
            f"{len(anchor.keypoint_indices)} anchors"
        )
        if len(anchor.keypoint_indices) == 0:
            continue
        seed_image = image_tensor(anchor.image_name)
        seed_fmap = image_fmap(anchor.image_name)

        for start in range(0, len(candidate_names), args.candidate_batch_size):
            batch_names = candidate_names[start : start + args.candidate_batch_size]
            batch_images = [image_tensor(name) for name in batch_names]
            batch_fmaps = [image_fmap(name) for name in batch_names]
            tracks, visibility = track_seed_to_candidates(
                tracker,
                seed_image,
                batch_images,
                seed_fmap,
                batch_fmaps,
                anchor.points_xy_track,
                full_size,
                args.device,
                dtype,
                args.track_chunk_size,
            )
            for batch_index, candidate_name in enumerate(batch_names):
                xy = tracks[batch_index]
                scores = visibility[batch_index]
                finite = np.isfinite(xy).all(axis=1)
                in_bounds = (
                    (xy[:, 0] >= 0)
                    & (xy[:, 0] < full_size[0])
                    & (xy[:, 1] >= 0)
                    & (xy[:, 1] < full_size[1])
                )
                valid = finite & in_bounds & (scores >= args.visibility_thresh)
                for local_index in np.flatnonzero(valid):
                    point3D_id = int(anchor.point3D_ids[local_index])
                    score = float(scores[local_index])
                    current = observations[candidate_name].get(point3D_id)
                    if current is not None and current.score >= score:
                        continue
                    observations[candidate_name][point3D_id] = CandidateObservation(
                        xy=xy[local_index].astype(np.float32),
                        score=score,
                        source_seed_image_id=anchor.image_id,
                        source_seed_keypoint_idx=int(anchor.keypoint_indices[local_index]),
                    )

            print(
                f"[tracking]   candidates {start + 1}-"
                f"{start + len(batch_names)} / {len(candidate_names)}"
            )

    del tracker
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()
    return observations


def create_colmap_database(database_path: Path, colmap_bin: str) -> None:
    if database_path.exists():
        database_path.unlink()
    database_path.parent.mkdir(parents=True, exist_ok=True)
    process = subprocess.run(
        [
            colmap_bin,
            "database_creator",
            "--database_path",
            str(database_path),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if process.returncode != 0:
        raise RuntimeError(
            "COLMAP database_creator failed for "
            f"{database_path}:\n{process.stdout}"
        )


def initialize_registration_database(
    database_path: Path,
    reconstruction: pycolmap.Reconstruction,
    active_image_ids: set[int],
    seed_keypoints: dict[int, np.ndarray],
    colmap_bin: str,
) -> dict:
    """Create the registration DB with seed images and keypoints only.

    image_registrator uses the input COLMAP model as the registered seed
    reconstruction. For all-at-once registration, the database only needs the
    image/keypoint rows for seed images plus seed-candidate matches written
    later. Recomputing seed-to-seed verified geometry is quadratic in the seed
    count and unnecessary here.
    """
    create_colmap_database(database_path, colmap_bin)

    cameras = list(reconstruction.cameras.values())
    if len(cameras) != 1:
        raise ValueError(f"Expected one shared camera, found {len(cameras)}")
    camera_id = int(cameras[0].camera_id)

    seed_images = {
        int(image_id): image
        for image_id, image in reconstruction.images.items()
        if int(image_id) in active_image_ids
    }

    seed_pair_matches: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for point3D in reconstruction.points3D.values():
        track_elements = list(point3D.track.elements)
        for element1, element2 in combinations(track_elements, 2):
            image_id1 = int(element1.image_id)
            image_id2 = int(element2.image_id)
            if image_id1 == image_id2:
                continue
            if image_id1 > image_id2:
                image_id1, image_id2 = image_id2, image_id1
                point2D_idx1 = int(element2.point2D_idx)
                point2D_idx2 = int(element1.point2D_idx)
            else:
                point2D_idx1 = int(element1.point2D_idx)
                point2D_idx2 = int(element2.point2D_idx)
            seed_pair_matches.setdefault((image_id1, image_id2), []).append(
                (point2D_idx1, point2D_idx2)
            )

    database = pycolmap.Database()
    database.open(str(database_path))
    try:
        database.write_camera(cameras[0], use_camera_id=True)

        for image_id, image in sorted(seed_images.items()):
            database.write_image(
                pycolmap.Image(id=image_id, name=image.name, camera_id=camera_id),
                use_image_id=True,
            )
            database.write_keypoints(image_id, seed_keypoints[image_id].astype(np.float32))

        options = pycolmap.TwoViewGeometryOptions()
        options.min_num_inliers = 1
        options.compute_relative_pose = True
        verified_seed_pairs = 0
        for (image_id1, image_id2), pair_matches in seed_pair_matches.items():
            matches = np.asarray(pair_matches, dtype=np.uint32)
            database.write_matches(image_id1, image_id2, matches)
            geometry = pycolmap.estimate_calibrated_two_view_geometry(
                cameras[0],
                seed_keypoints[image_id1],
                cameras[0],
                seed_keypoints[image_id2],
                matches,
                options,
            )
            if len(geometry.inlier_matches) == 0:
                continue
            database.write_two_view_geometry(image_id1, image_id2, geometry)
            verified_seed_pairs += 1
    finally:
        database.close()

    return {
        "database_path": str(database_path),
        "seed_images": len(seed_images),
        "verified_seed_pairs": verified_seed_pairs,
        "seed_seed_geometry_skipped": False,
    }


def add_candidates_to_database(
    database_path: Path,
    reconstruction: pycolmap.Reconstruction,
    active_image_ids: set[int],
    seed_keypoints: dict[int, np.ndarray],
    candidate_names: list[str],
    candidate_observations_by_name: dict[str, dict[int, CandidateObservation]],
    min_pair_matches: int,
) -> dict:
    cameras = list(reconstruction.cameras.values())
    if len(cameras) != 1:
        raise ValueError(f"Expected one shared camera, found {len(cameras)}")
    camera = cameras[0]
    camera_id = int(camera.camera_id)

    seed_images = {
        int(image_id): image
        for image_id, image in reconstruction.images.items()
        if int(image_id) in active_image_ids
    }
    seed_name_by_id = {int(image_id): image.name for image_id, image in seed_images.items()}
    next_candidate_image_id = max(seed_images) + 1

    options = pycolmap.TwoViewGeometryOptions()
    options.min_num_inliers = min_pair_matches
    options.compute_relative_pose = True

    candidate_summaries = {}
    verified_pair_inliers = {}
    total_attempted_pairs = 0
    total_verified_pairs = 0
    total_written_matches = 0

    database = pycolmap.Database()
    database.open(str(database_path))
    try:
        for candidate_offset, candidate_name in enumerate(candidate_names):
            candidate_image_id = next_candidate_image_id + candidate_offset
            candidate_observations = candidate_observations_by_name.get(candidate_name, {})
            point_items = sorted(candidate_observations.items())
            candidate_keypoints = np.asarray(
                [obs.xy for _, obs in point_items], dtype=np.float32
            ).reshape((-1, 2))
            candidate_keypoint_index_by_point3D = {
                point3D_id: index for index, (point3D_id, _) in enumerate(point_items)
            }

            database.write_image(
                pycolmap.Image(
                    id=candidate_image_id,
                    name=candidate_name,
                    camera_id=camera_id,
                ),
                use_image_id=True,
            )
            database.write_keypoints(candidate_image_id, candidate_keypoints)

            grouped_by_seed: dict[int, list[tuple[int, int]]] = {}
            for point3D_id, observation in candidate_observations.items():
                candidate_idx = candidate_keypoint_index_by_point3D[point3D_id]
                grouped_by_seed.setdefault(observation.source_seed_image_id, []).append(
                    (observation.source_seed_keypoint_idx, candidate_idx)
                )

            attempted_pairs = 0
            verified_pairs = {}
            written_matches = 0
            for seed_image_id, pair_matches in grouped_by_seed.items():
                if len(pair_matches) < min_pair_matches:
                    continue
                attempted_pairs += 1
                matches = np.asarray(pair_matches, dtype=np.uint32)
                database.write_matches(seed_image_id, candidate_image_id, matches)
                geometry = pycolmap.estimate_calibrated_two_view_geometry(
                    camera,
                    seed_keypoints[seed_image_id],
                    camera,
                    candidate_keypoints,
                    matches,
                    options,
                )
                if len(geometry.inlier_matches) < min_pair_matches:
                    continue
                database.write_two_view_geometry(seed_image_id, candidate_image_id, geometry)
                pair_key = f"{seed_name_by_id[seed_image_id]}__{candidate_name}"
                verified_pairs[pair_key] = int(len(geometry.inlier_matches))
                written_matches += int(len(matches))

            candidate_summaries[candidate_name] = {
                "candidate_image_id": int(candidate_image_id),
                "observations": len(candidate_observations),
                "attempted_pairs": attempted_pairs,
                "verified_pairs": len(verified_pairs),
                "verified_pair_inliers": verified_pairs,
                "written_matches": written_matches,
            }
            verified_pair_inliers.update(verified_pairs)
            total_attempted_pairs += attempted_pairs
            total_verified_pairs += len(verified_pairs)
            total_written_matches += written_matches
    finally:
        database.close()

    return {
        "database_path": str(database_path),
        "candidate_images": len(candidate_names),
        "candidate_observations": {
            name: candidate_summaries[name]["observations"]
            for name in candidate_names
        },
        "attempted_pairs": total_attempted_pairs,
        "verified_pairs": total_verified_pairs,
        "verified_pair_inliers": verified_pair_inliers,
        "written_matches": total_written_matches,
        "candidates": candidate_summaries,
    }


def run_command(command: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("[cmd]", " ".join(command))
    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.run(
            command,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    if process.returncode != 0:
        raise RuntimeError(
            f"Command failed with exit code {process.returncode}. See {log_path}"
        )


def registration_command(
    args: argparse.Namespace,
    database_path: Path,
    input_model: Path,
    output_model: Path,
    *,
    fix_existing_frames: bool,
) -> list[str]:
    command = [
        args.colmap_bin,
        "image_registrator",
        "--database_path",
        str(database_path),
        "--input_path",
        str(input_model),
        "--output_path",
        str(output_model),
        "--Mapper.fix_existing_images",
        "1" if fix_existing_frames else "0",
        "--Mapper.extract_colors",
        "0",
        "--Mapper.ba_refine_focal_length",
        "0",
        "--Mapper.ba_refine_principal_point",
        "0",
        "--Mapper.ba_refine_extra_params",
        "0",
        "--Mapper.abs_pose_max_error",
        str(args.abs_pose_max_error),
        "--Mapper.abs_pose_min_num_inliers",
        str(args.abs_pose_min_num_inliers),
        "--Mapper.min_num_matches",
        str(args.min_pair_matches),
    ]
    return command


def bundle_adjuster_command(
    args: argparse.Namespace,
    input_model: Path,
    output_model: Path,
) -> list[str]:
    return [
        args.colmap_bin,
        "bundle_adjuster",
        "--input_path",
        str(input_model),
        "--output_path",
        str(output_model),
        "--BundleAdjustment.refine_focal_length",
        "0",
        "--BundleAdjustment.refine_principal_point",
        "0",
        "--BundleAdjustment.refine_extra_params",
        "0",
    ]


def point_reprojection_error(
    reconstruction: pycolmap.Reconstruction,
    image: pycolmap.Image,
    point,
) -> float | None:
    if not point.has_point3D():
        return None
    point3D = reconstruction.points3D[point.point3D_id]
    camera = reconstruction.cameras[image.camera_id]
    camera_point = image.cam_from_world * point3D.xyz
    if camera_point[2] <= 0:
        return None
    projected = camera.img_from_cam(camera_point)
    return float(np.linalg.norm(projected - point.xy))


def model_stats(
    model_path: Path,
    seed_names: set[str],
    candidate_names: set[str],
    original_seed_model: pycolmap.Reconstruction,
) -> dict:
    reconstruction = pycolmap.Reconstruction(str(model_path))
    image_stats = {}
    registered_candidates = []
    for image in reconstruction.images.values():
        errors = [
            error
            for point in image.points2D
            for error in [point_reprojection_error(reconstruction, image, point)]
            if error is not None
        ]
        stats = {
            "registered": bool(image.registered),
            "observations": len(errors),
            "mean_error": float(np.mean(errors)) if errors else None,
            "median_error": float(np.median(errors)) if errors else None,
        }
        image_stats[image.name] = stats
        if image.name in candidate_names and image.registered:
            registered_candidates.append(image.name)

    drift = seed_pose_drift(original_seed_model, reconstruction, seed_names)
    all_errors = [
        stats["mean_error"] for stats in image_stats.values() if stats["mean_error"] is not None
    ]
    return {
        "model_path": str(model_path),
        "registered_images": int(reconstruction.num_reg_images()),
        "points3D": int(reconstruction.num_points3D()),
        "registered_candidates": len(registered_candidates),
        "registered_candidate_names": sorted(registered_candidates),
        "mean_image_error": float(np.mean(all_errors)) if all_errors else None,
        "median_image_error": float(np.median(all_errors)) if all_errors else None,
        "seed_pose_drift": drift,
        "images": image_stats,
    }


def rotation_angle_degrees(rotation_delta: np.ndarray) -> float:
    value = (np.trace(rotation_delta) - 1.0) / 2.0
    value = float(np.clip(value, -1.0, 1.0))
    return float(math.degrees(math.acos(value)))


def camera_center(image: pycolmap.Image) -> np.ndarray:
    matrix = np.asarray(image.cam_from_world.matrix(), dtype=np.float64)
    rotation = matrix[:3, :3]
    translation = matrix[:3, 3]
    return -rotation.T @ translation


def seed_pose_drift(
    original: pycolmap.Reconstruction,
    current: pycolmap.Reconstruction,
    seed_names: set[str],
) -> dict:
    original_by_name = reconstruction_image_map(original)
    current_by_name = reconstruction_image_map(current)
    translation_drifts = []
    rotation_drifts = []
    for name in seed_names:
        if name not in original_by_name or name not in current_by_name:
            continue
        original_image = original_by_name[name]
        current_image = current_by_name[name]
        translation_drifts.append(
            float(np.linalg.norm(camera_center(current_image) - camera_center(original_image)))
        )
        r0 = np.asarray(original_image.cam_from_world.matrix(), dtype=np.float64)[:3, :3]
        r1 = np.asarray(current_image.cam_from_world.matrix(), dtype=np.float64)[:3, :3]
        rotation_drifts.append(rotation_angle_degrees(r1 @ r0.T))
    return {
        "mean_translation": float(np.mean(translation_drifts)) if translation_drifts else None,
        "max_translation": float(np.max(translation_drifts)) if translation_drifts else None,
        "mean_rotation_deg": float(np.mean(rotation_drifts)) if rotation_drifts else None,
        "max_rotation_deg": float(np.max(rotation_drifts)) if rotation_drifts else None,
    }


def run_all_at_once_registration(
    args: argparse.Namespace,
    seed_model: Path,
    image_paths_by_name: dict[str, Path],
    candidate_names: list[str],
    full_size: tuple[int, int],
    track_size: tuple[int, int],
    rng: np.random.Generator,
) -> dict:
    original_seed = pycolmap.Reconstruction(str(seed_model))
    active_seed_ids = active_seed_image_ids(original_seed)
    original_seed_names = {
        image.name
        for image_id, image in original_seed.images.items()
        if int(image_id) in active_seed_ids
    }
    branch_dir = args.out_dir / "all_at_once"
    branch_dir.mkdir(parents=True, exist_ok=True)
    final_model = branch_dir / "final_model"
    registered_model = branch_dir / "registered_model"
    database_path = branch_dir / "registration.db"
    log_path = branch_dir / "image_registrator.log"
    ba_log_path = branch_dir / "bundle_adjuster.log"

    if final_model.exists():
        shutil.rmtree(final_model)
    if registered_model.exists():
        shutil.rmtree(registered_model)
    final_model.mkdir(parents=True, exist_ok=True)
    if args.run_global_ba:
        registered_model.mkdir(parents=True, exist_ok=True)

    seed_keypoints = seed_keypoints_by_image(original_seed, active_seed_ids)
    database_summary = initialize_registration_database(
        database_path,
        original_seed,
        active_seed_ids,
        seed_keypoints,
        args.colmap_bin,
    )
    print(
        "[all-at-once] initialized database with "
        f"{database_summary['seed_images']} seed images"
    )

    anchors = build_anchor_sets(
        original_seed,
        active_seed_ids,
        image_paths_by_name,
        full_size,
        track_size,
        args.anchors_per_seed,
        rng,
    )
    print(f"[all-at-once] using {len(anchors)} anchor images from seed model")

    observations = collect_candidate_observations(
        original_seed,
        image_paths_by_name,
        candidate_names,
        anchors,
        track_size,
        full_size,
        args,
    )
    candidate_db_summary = add_candidates_to_database(
        database_path,
        original_seed,
        active_seed_ids,
        seed_keypoints,
        candidate_names,
        observations,
        args.min_pair_matches,
    )
    print(
        "[all-at-once] wrote "
        f"{candidate_db_summary['candidate_images']} candidate images and "
        f"{candidate_db_summary['verified_pairs']} verified seed-candidate pairs"
    )

    run_command(
        registration_command(
            args,
            database_path,
            seed_model,
            registered_model if args.run_global_ba else final_model,
            fix_existing_frames=not args.modify_existing_frames,
        ),
        log_path,
    )
    if args.run_global_ba:
        run_command(
            bundle_adjuster_command(
                args,
                registered_model,
                final_model,
            ),
            ba_log_path,
        )

    final_stats = model_stats(final_model, original_seed_names, set(candidate_names), original_seed)
    attempts = []
    registered_candidates = []
    unregistered_candidates = []
    for candidate_name in candidate_names:
        candidate_db = candidate_db_summary["candidates"][candidate_name]
        image_stats = final_stats["images"].get(candidate_name)
        registered = bool(image_stats and image_stats["registered"])
        if registered:
            registered_candidates.append(candidate_name)
        else:
            unregistered_candidates.append(candidate_name)
        attempts.append(
            {
                "candidate": candidate_name,
                "registered": registered,
                "observations": candidate_db["observations"],
                "database": candidate_db,
                "stats": image_stats,
            }
        )

    return {
        "mode": "all_at_once",
        "final_model": str(final_model),
        "registered_model": str(registered_model) if args.run_global_ba else str(final_model),
        "modify_existing_frames": bool(args.modify_existing_frames),
        "fix_existing_frames": not bool(args.modify_existing_frames),
        "run_global_ba": bool(args.run_global_ba),
        "database": {
            **database_summary,
            "candidates": candidate_db_summary,
        },
        "registered_candidates": registered_candidates,
        "unregistered_candidates": unregistered_candidates,
        "attempts": attempts,
        "final_stats": final_stats,
    }


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, sort_keys=True)


def main() -> None:
    args = parse_args()
    args.seed_model = args.seed_model.resolve()
    args.image_dir = args.image_dir.resolve()
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if shutil.which(args.colmap_bin) is None:
        raise FileNotFoundError(f"COLMAP binary not found: {args.colmap_bin}")

    rng = np.random.default_rng(args.random_seed)
    reconstruction = pycolmap.Reconstruction(str(args.seed_model))
    seed_ids = active_seed_image_ids(reconstruction)
    seed_names = {
        image.name
        for image_id, image in reconstruction.images.items()
        if int(image_id) in seed_ids
    }
    image_paths = list_images(args.image_dir)
    image_paths_by_name = {path.name: path for path in image_paths}
    candidate_names = [path.name for path in image_paths if path.name not in seed_names]
    if args.max_candidates is not None:
        candidate_names = candidate_names[: args.max_candidates]

    if not image_paths:
        raise FileNotFoundError(f"No images found under {args.image_dir}")
    first_size = Image.open(image_paths[0]).size
    for path in image_paths:
        size = Image.open(path).size
        if size != first_size:
            raise ValueError(f"All images must share one size; {path} has {size}, expected {first_size}")

    track_size = compute_track_size(first_size[0], first_size[1], args.track_max_side)
    if min(track_size) < 128:
        raise ValueError(
            "--track_max_side is too small for the VGGSfM correlation pyramid; "
            f"got tracking size {track_size}. Use at least 256 for 16:9 images."
        )
    print(f"[setup] seed images: {len(seed_names)}")
    print(f"[setup] candidate images: {len(candidate_names)}")
    print(f"[setup] full size: {first_size}, tracking size: {track_size}")

    report = run_all_at_once_registration(
        args,
        args.seed_model,
        image_paths_by_name,
        candidate_names,
        first_size,
        track_size,
        rng,
    )
    report_path = args.out_dir / "all_at_once_registration_report.json"
    write_json(report_path, report)
    print(
        "[done] all-at-once report written to "
        f"{report_path}"
    )
    print(
        f"[done] registered {len(report['registered_candidates'])} / {len(candidate_names)} candidates"
    )


if __name__ == "__main__":
    main()
