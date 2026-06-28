#!/usr/bin/env python3
"""Sequentially register images into an existing COLMAP model.

This script intentionally does not use VGGT camera predictions for new images.
It uses the existing reconstruction as the 3D anchor, VGGSfM as a 2D tracker,
and COLMAP's image_registrator for absolute pose estimation.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
import shutil
import sqlite3
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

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
        description="Sequentially register images using VGGSfM correspondences and COLMAP image_registrator."
    )
    parser.add_argument(
        "--seed_model",
        type=Path,
        default=REPO_ROOT / "first_images/no_crop_triangulated/sparse_ba",
    )
    parser.add_argument(
        "--image_dir",
        type=Path,
        default=REPO_ROOT / "no_mask_images",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=REPO_ROOT / "first_images/no_crop_registration_experiments",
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
    parser.add_argument("--min_reliable_observations", type=int, default=80)
    parser.add_argument("--max_reliable_error", type=float, default=6.0)
    parser.add_argument("--abs_pose_max_error", type=float, default=12.0)
    parser.add_argument("--abs_pose_min_num_inliers", type=int, default=30)
    parser.add_argument(
        "--sequential_anchor_images",
        type=int,
        default=5,
        help="Maximum registered anchor images to use for each sequential candidate.",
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


def load_image_stack(
    paths: Iterable[Path],
    track_size: tuple[int, int],
    device: str,
    dtype: torch.dtype,
) -> torch.Tensor:
    images = torch.stack([load_image_tensor(path, track_size) for path in paths], dim=0)
    return images.to(device=device, dtype=dtype)


def reconstruction_image_map(reconstruction: pycolmap.Reconstruction) -> dict[str, pycolmap.Image]:
    return {image.name: image for image in reconstruction.images.values()}


def seed_keypoints_by_image(
    reconstruction: pycolmap.Reconstruction,
) -> dict[int, np.ndarray]:
    result = {}
    for image_id, image in reconstruction.images.items():
        result[image_id] = np.asarray([point.xy for point in image.points2D], dtype=np.float32)
    return result


def build_anchor_sets(
    reconstruction: pycolmap.Reconstruction,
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
        if not image.registered:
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


def select_anchor_sets(anchors: list[SeedAnchorSet], max_anchor_images: int | None) -> list[SeedAnchorSet]:
    anchors = sorted(anchors, key=lambda anchor: len(anchor.keypoint_indices), reverse=True)
    if max_anchor_images is not None:
        anchors = anchors[:max_anchor_images]
    return anchors


def make_tracker(device: str, dtype: torch.dtype, weights: Path | None):
    tracker = build_vggsfm_tracker(None if weights is None else str(weights))
    tracker = tracker.to(device=device, dtype=dtype).eval()
    return tracker


def track_seed_to_candidates(
    tracker,
    seed_path: Path,
    candidate_paths: list[Path],
    query_points_track: np.ndarray,
    track_size: tuple[int, int],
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
        image_paths = [seed_path, *candidate_paths]
        images = load_image_stack(image_paths, track_size, device, dtype)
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

    track_w, track_h = track_size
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

    for seed_number, anchor in enumerate(anchors, start=1):
        seed_path = image_paths_by_name[anchor.image_name]
        print(
            f"[tracking] seed {seed_number}/{len(anchors)} {anchor.image_name}: "
            f"{len(anchor.keypoint_indices)} anchors"
        )
        if len(anchor.keypoint_indices) == 0:
            continue

        for start in range(0, len(candidate_names), args.candidate_batch_size):
            batch_names = candidate_names[start : start + args.candidate_batch_size]
            batch_paths = [image_paths_by_name[name] for name in batch_names]
            tracks, visibility = track_seed_to_candidates(
                tracker,
                seed_path,
                batch_paths,
                anchor.points_xy_track,
                track_size,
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


COLMAP_PAIR_ID_MULTIPLIER = 2147483647


def colmap_pair_id(image_id1: int, image_id2: int) -> int:
    left, right = sorted((int(image_id1), int(image_id2)))
    return COLMAP_PAIR_ID_MULTIPLIER * left + right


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
    seed_keypoints: dict[int, np.ndarray],
    min_pair_matches: int,
    colmap_bin: str,
) -> dict:
    """Create the reusable registration DB with the current seed model images."""
    create_colmap_database(database_path, colmap_bin)

    cameras = list(reconstruction.cameras.values())
    if len(cameras) != 1:
        raise ValueError(f"Expected one shared camera, found {len(cameras)}")
    camera = cameras[0]
    camera_id = int(camera.camera_id)

    seed_images = {int(image_id): image for image_id, image in reconstruction.images.items()}
    seed_point3D_to_keypoint = {}
    for image_id, image in seed_images.items():
        seed_point3D_to_keypoint[image_id] = {
            int(point.point3D_id): point2D_idx
            for point2D_idx, point in enumerate(image.points2D)
            if point.has_point3D()
        }

    verified_seed_pairs = 0
    database = pycolmap.Database()
    database.open(str(database_path))
    try:
        database.write_camera(camera, use_camera_id=True)

        for image_id, image in sorted(seed_images.items()):
            database.write_image(
                pycolmap.Image(id=image_id, name=image.name, camera_id=camera_id),
                use_image_id=True,
            )
            database.write_keypoints(image_id, seed_keypoints[image_id].astype(np.float32))

        options = pycolmap.TwoViewGeometryOptions()
        options.min_num_inliers = min_pair_matches
        options.compute_relative_pose = True

        for left_pos, image_id1 in enumerate(sorted(seed_images)):
            points1 = seed_point3D_to_keypoint[image_id1]
            if not points1:
                continue
            for image_id2 in sorted(seed_images)[left_pos + 1 :]:
                points2 = seed_point3D_to_keypoint[image_id2]
                shared_point_ids = sorted(set(points1).intersection(points2))
                if len(shared_point_ids) < min_pair_matches:
                    continue
                matches = np.asarray(
                    [
                        [points1[point3D_id], points2[point3D_id]]
                        for point3D_id in shared_point_ids
                    ],
                    dtype=np.uint32,
                )
                database.write_matches(image_id1, image_id2, matches)
                geometry = pycolmap.estimate_calibrated_two_view_geometry(
                    camera,
                    seed_keypoints[image_id1],
                    camera,
                    seed_keypoints[image_id2],
                    matches,
                    options,
                )
                if len(geometry.inlier_matches) < min_pair_matches:
                    continue
                database.write_two_view_geometry(image_id1, image_id2, geometry)
                verified_seed_pairs += 1
    finally:
        database.close()

    return {
        "database_path": str(database_path),
        "seed_images": len(seed_images),
        "verified_seed_pairs": verified_seed_pairs,
    }


def add_candidate_to_database(
    database_path: Path,
    reconstruction: pycolmap.Reconstruction,
    seed_keypoints: dict[int, np.ndarray],
    candidate_name: str,
    candidate_observations: dict[int, CandidateObservation],
    min_pair_matches: int,
) -> dict:
    cameras = list(reconstruction.cameras.values())
    if len(cameras) != 1:
        raise ValueError(f"Expected one shared camera, found {len(cameras)}")
    camera = cameras[0]
    camera_id = int(camera.camera_id)

    seed_images = {int(image_id): image for image_id, image in reconstruction.images.items()}
    seed_name_by_id = {int(image_id): image.name for image_id, image in seed_images.items()}
    candidate_image_id = max(seed_images) + 1

    point_items = sorted(candidate_observations.items())
    candidate_keypoints = np.asarray(
        [obs.xy for _, obs in point_items], dtype=np.float32
    ).reshape((-1, 2))
    candidate_keypoint_index_by_point3D = {
        point3D_id: index for index, (point3D_id, _) in enumerate(point_items)
    }

    grouped_by_seed: dict[int, list[tuple[int, int]]] = {}
    for point3D_id, observation in candidate_observations.items():
        candidate_idx = candidate_keypoint_index_by_point3D[point3D_id]
        grouped_by_seed.setdefault(observation.source_seed_image_id, []).append(
            (observation.source_seed_keypoint_idx, candidate_idx)
        )

    verified_pairs = {}
    attempted_pairs = 0
    written_matches = 0

    database = pycolmap.Database()
    database.open(str(database_path))
    try:
        database.write_image(
            pycolmap.Image(id=candidate_image_id, name=candidate_name, camera_id=camera_id),
            use_image_id=True,
        )
        database.write_keypoints(candidate_image_id, candidate_keypoints)

        options = pycolmap.TwoViewGeometryOptions()
        options.min_num_inliers = min_pair_matches
        options.compute_relative_pose = True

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
            verified_pairs[(seed_name_by_id[seed_image_id], candidate_name)] = int(
                len(geometry.inlier_matches)
            )
            written_matches += int(len(matches))
    finally:
        database.close()

    return {
        "database_path": str(database_path),
        "candidate_image_id": int(candidate_image_id),
        "candidate_images": 1,
        "candidate_observations": {candidate_name: len(candidate_observations)},
        "attempted_pairs": attempted_pairs,
        "verified_pairs": len(verified_pairs),
        "verified_pair_inliers": {
            f"{seed}__{candidate}": count
            for (seed, candidate), count in sorted(verified_pairs.items())
        },
        "written_matches": written_matches,
    }


def point3D_to_keypoint_index(image: pycolmap.Image) -> dict[int, int]:
    return {
        int(point.point3D_id): point2D_idx
        for point2D_idx, point in enumerate(image.points2D)
        if point.has_point3D()
    }


def delete_pair_rows_for_image(database_path: Path, image_id: int) -> None:
    with sqlite3.connect(database_path) as connection:
        cursor = connection.execute("SELECT image_id FROM images WHERE image_id != ?", (image_id,))
        pair_ids = [
            (colmap_pair_id(image_id, row[0]),)
            for row in cursor.fetchall()
        ]
        if pair_ids:
            connection.executemany("DELETE FROM matches WHERE pair_id = ?", pair_ids)
            connection.executemany("DELETE FROM two_view_geometries WHERE pair_id = ?", pair_ids)
        connection.commit()


def sync_accepted_seed_image_in_database(
    database_path: Path,
    reconstruction: pycolmap.Reconstruction,
    seed_keypoints: dict[int, np.ndarray],
    accepted_image_id: int,
    min_pair_matches: int,
) -> dict:
    """Backfill DB seed-to-seed matches for a newly accepted registered image."""
    if accepted_image_id not in reconstruction.images:
        raise KeyError(f"Accepted image id {accepted_image_id} is missing from reconstruction")

    cameras = list(reconstruction.cameras.values())
    if len(cameras) != 1:
        raise ValueError(f"Expected one shared camera, found {len(cameras)}")
    camera = cameras[0]

    seed_images = {
        int(image_id): image
        for image_id, image in reconstruction.images.items()
        if image.registered
    }
    point_maps = {
        image_id: point3D_to_keypoint_index(image)
        for image_id, image in seed_images.items()
    }

    delete_pair_rows_for_image(database_path, accepted_image_id)
    with sqlite3.connect(database_path) as connection:
        connection.execute("DELETE FROM keypoints WHERE image_id = ?", (accepted_image_id,))
        connection.commit()

    verified_pairs = 0
    written_matches = 0
    database = pycolmap.Database()
    database.open(str(database_path))
    try:
        database.write_keypoints(
            accepted_image_id,
            seed_keypoints[accepted_image_id].astype(np.float32),
        )

        options = pycolmap.TwoViewGeometryOptions()
        options.min_num_inliers = min_pair_matches
        options.compute_relative_pose = True

        for other_image_id in sorted(seed_images):
            if other_image_id == accepted_image_id:
                continue

            image_id1, image_id2 = sorted((accepted_image_id, other_image_id))
            points1 = point_maps[image_id1]
            points2 = point_maps[image_id2]
            shared_point_ids = sorted(set(points1).intersection(points2))
            if len(shared_point_ids) < min_pair_matches:
                continue

            matches = np.asarray(
                [
                    [points1[point3D_id], points2[point3D_id]]
                    for point3D_id in shared_point_ids
                ],
                dtype=np.uint32,
            )
            database.write_matches(image_id1, image_id2, matches)
            geometry = pycolmap.estimate_calibrated_two_view_geometry(
                camera,
                seed_keypoints[image_id1],
                camera,
                seed_keypoints[image_id2],
                matches,
                options,
            )
            if len(geometry.inlier_matches) < min_pair_matches:
                continue
            database.write_two_view_geometry(image_id1, image_id2, geometry)
            verified_pairs += 1
            written_matches += int(len(matches))
    finally:
        database.close()

    return {
        "accepted_image_id": int(accepted_image_id),
        "registered_seed_images": len(seed_images),
        "verified_pairs": verified_pairs,
        "written_matches": written_matches,
    }


def remove_candidate_from_database(database_path: Path, candidate_image_id: int) -> None:
    delete_pair_rows_for_image(database_path, candidate_image_id)
    with sqlite3.connect(database_path) as connection:
        connection.execute("DELETE FROM descriptors WHERE image_id = ?", (candidate_image_id,))
        connection.execute("DELETE FROM keypoints WHERE image_id = ?", (candidate_image_id,))
        connection.execute("DELETE FROM images WHERE image_id = ?", (candidate_image_id,))
        connection.commit()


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
    # COLMAP 3.10 does not expose Mapper.image_list_path for image_registrator.
    # Keep only the current unregistered candidate in the reusable DB.
    return command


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


def is_candidate_reliable(stats: dict, candidate_name: str, args: argparse.Namespace) -> bool:
    image_stats = stats["images"].get(candidate_name)
    if not image_stats or not image_stats["registered"]:
        return False
    if image_stats["observations"] < args.min_reliable_observations:
        return False
    mean_error = image_stats["mean_error"]
    return mean_error is not None and mean_error <= args.max_reliable_error


def run_sequential_registration(
    args: argparse.Namespace,
    seed_model: Path,
    image_paths_by_name: dict[str, Path],
    candidate_names: list[str],
    full_size: tuple[int, int],
    track_size: tuple[int, int],
    rng: np.random.Generator,
) -> dict:
    original_seed = pycolmap.Reconstruction(str(seed_model))
    original_seed_names = {
        image.name for image in original_seed.images.values() if image.registered
    }
    branch_dir = args.out_dir / "sequential"
    branch_dir.mkdir(parents=True, exist_ok=True)
    current_model = branch_dir / "current_model"
    scratch_model = branch_dir / "scratch_model"
    database_path = branch_dir / "registration.db"
    log_path = branch_dir / "image_registrator.log"

    if current_model.exists():
        shutil.rmtree(current_model)
    if scratch_model.exists():
        shutil.rmtree(scratch_model)
    shutil.copytree(seed_model, current_model)

    initial_reconstruction = pycolmap.Reconstruction(str(current_model))
    initial_seed_keypoints = seed_keypoints_by_image(initial_reconstruction)
    database_summary = initialize_registration_database(
        database_path,
        initial_reconstruction,
        initial_seed_keypoints,
        args.min_pair_matches,
        args.colmap_bin,
    )
    print(
        "[sequential] initialized reusable database with "
        f"{database_summary['seed_images']} seed images"
    )

    accepted = []
    rejected = []
    attempts = []

    for candidate_index, candidate_name in enumerate(candidate_names, start=1):
        print(
            f"[sequential] candidate {candidate_index}/{len(candidate_names)} "
            f"{candidate_name}"
        )

        current_reconstruction = pycolmap.Reconstruction(str(current_model))
        seed_keypoints = seed_keypoints_by_image(current_reconstruction)
        anchors = build_anchor_sets(
            current_reconstruction,
            image_paths_by_name,
            full_size,
            track_size,
            args.anchors_per_seed,
            rng,
        )
        anchors = select_anchor_sets(anchors, args.sequential_anchor_images)
        print(
            f"[sequential]   using {len(anchors)} anchor images from current model"
        )

        observations = collect_candidate_observations(
            current_reconstruction,
            image_paths_by_name,
            [candidate_name],
            anchors,
            track_size,
            full_size,
            args,
        )
        observation_count = len(observations[candidate_name])
        print(f"[sequential]   candidate observations: {observation_count}")
        if observation_count < args.abs_pose_min_num_inliers:
            rejected.append(candidate_name)
            attempts.append(
                {
                    "candidate": candidate_name,
                    "accepted": False,
                    "reason": "too_few_observations",
                    "observations": observation_count,
                }
            )
            continue

        db_summary = add_candidate_to_database(
            database_path,
            current_reconstruction,
            seed_keypoints,
            candidate_name,
            observations[candidate_name],
            args.min_pair_matches,
        )
        if db_summary["verified_pairs"] == 0:
            remove_candidate_from_database(database_path, db_summary["candidate_image_id"])
            rejected.append(candidate_name)
            attempts.append(
                {
                    "candidate": candidate_name,
                    "accepted": False,
                    "reason": "no_verified_pairs",
                    "observations": observation_count,
                    "database": db_summary,
                }
            )
            continue

        if scratch_model.exists():
            shutil.rmtree(scratch_model)
        scratch_model.mkdir(parents=True, exist_ok=True)
        try:
            run_command(
                registration_command(
                    args,
                    database_path,
                    current_model,
                    scratch_model,
                    fix_existing_frames=True,
                ),
                log_path,
            )
        except RuntimeError as error:
            remove_candidate_from_database(database_path, db_summary["candidate_image_id"])
            rejected.append(candidate_name)
            attempts.append(
                {
                    "candidate": candidate_name,
                    "accepted": False,
                    "reason": "image_registrator_failed",
                    "observations": observation_count,
                    "error": str(error),
                    "database": db_summary,
                }
            )
            continue

        candidate_stats = model_stats(
            scratch_model, original_seed_names, {candidate_name}, original_seed
        )
        accepted_candidate = is_candidate_reliable(candidate_stats, candidate_name, args)
        attempts.append(
            {
                "candidate": candidate_name,
                "accepted": accepted_candidate,
                "reason": "accepted" if accepted_candidate else "failed_reliability",
                "observations": observation_count,
                "database": db_summary,
                "stats": candidate_stats["images"].get(candidate_name),
            }
        )
        if accepted_candidate:
            accepted.append(candidate_name)
            if current_model.exists():
                shutil.rmtree(current_model)
            shutil.move(str(scratch_model), str(current_model))
            promoted_reconstruction = pycolmap.Reconstruction(str(current_model))
            promoted_seed_keypoints = seed_keypoints_by_image(promoted_reconstruction)
            promotion_summary = sync_accepted_seed_image_in_database(
                database_path,
                promoted_reconstruction,
                promoted_seed_keypoints,
                db_summary["candidate_image_id"],
                args.min_pair_matches,
            )
            attempts[-1]["database_promotion"] = promotion_summary
            print(f"[sequential]   accepted {candidate_name}")
        else:
            remove_candidate_from_database(database_path, db_summary["candidate_image_id"])
            rejected.append(candidate_name)
            print(f"[sequential]   rejected {candidate_name}")

    final_model = branch_dir / "final_model"
    if final_model.exists():
        shutil.rmtree(final_model)
    shutil.copytree(current_model, final_model)
    final_stats = model_stats(final_model, original_seed_names, set(candidate_names), original_seed)
    if scratch_model.exists():
        shutil.rmtree(scratch_model)
    if current_model.exists():
        shutil.rmtree(current_model)
    return {
        "mode": "sequential",
        "final_model": str(final_model),
        "database": database_summary,
        "accepted": accepted,
        "rejected": rejected,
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
    seed_names = {image.name for image in reconstruction.images.values()}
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

    report = run_sequential_registration(
        args,
        args.seed_model,
        image_paths_by_name,
        candidate_names,
        first_size,
        track_size,
        rng,
    )
    write_json(args.out_dir / "sequential_registration_report.json", report)
    print(
        "[done] sequential report written to "
        f"{args.out_dir / 'sequential_registration_report.json'}"
    )
    print(
        f"[done] accepted {len(report['accepted'])} / {len(candidate_names)} candidates"
    )


if __name__ == "__main__":
    main()
