"""
Register frames from one or more new viewpoints into an existing COLMAP sparse model.

All viewpoints are registered in a single pass (one feature extraction, one
matching, one image_registrator call).

Automates the cross-registration workflow:
  1. Create combined frames directory (existing + prefixed new frames)
  2. Copy database, create combined prefixed image list
  3. COLMAP feature_extractor  — SIFT features for all new frames
  4. COLMAP vocab_tree_matcher  — cross-video matching
  5. COLMAP image_registrator   — register new frames into existing model
  6. Post-process: remove old frames, strip prefix

Requires conda env: colmap-env

Usage (single viewpoint):
    python register_colmap.py \
        --existing_model /path/to/scene_colmap \
        --viewpoints vp1:/path/to/frames:/path/to/homo90.txt \
        --out_dir /path/to/output \
        --gpu 0

Usage (multiple viewpoints in one pass):
    python register_colmap.py \
        --existing_model /path/to/scene_colmap \
        --viewpoints \
            vp1:/path/to/vp1/shared_frames_merged:/path/to/vp1/homo90.txt \
            vp2:/path/to/vp2/shared_frames_merged:/path/to/vp2/homo90.txt \
            vp3:/path/to/vp3/shared_frames_merged:/path/to/vp3/homo90.txt \
        --out_dir /path/to/output \
        --gpu 0
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


COLMAP_BIN = "/home/ec2-user/miniconda3/envs/colmap-env/bin/colmap"
COLMAP_LIB = "/home/ec2-user/miniconda3/envs/colmap-env/lib"
VOCAB_TREE_DEFAULT = "/home/ec2-user/epic-fields-code/vocab_bins/vocab_tree_flickr100K_words32K.bin"

# Scripts for post-processing
SCRIPT_DIR = Path(__file__).resolve().parent
REMOVE_FROM_COLMAP = SCRIPT_DIR / "utility_scripts" / "remove_from_colmap.py"
RENAME_COLMAP = SCRIPT_DIR / "utility_scripts" / "rename_colmap.py"


def _run(cmd, desc, env=None):
    """Run a shell command, exit on failure."""
    print(f"\n>>> {desc}")
    print(f"  {cmd}")
    result = subprocess.run(cmd, shell=True, env=env)
    if result.returncode != 0:
        print(f"  FAILED (exit code {result.returncode})")
        sys.exit(1)
    print(f"  Done.")


def _colmap_env(gpu):
    """Build environment dict for COLMAP commands."""
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{COLMAP_LIB}:{env.get('LD_LIBRARY_PATH', '')}"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    return env


def _parse_viewpoint(spec: str):
    """Parse 'prefix:frames_dir:homo_path[:offset]' into (prefix, Path, Path, int).

    The optional offset is the global frame offset to apply when renaming
    frames in post-processing (e.g. 24995 for the second merged folder).
    Default offset is 0.
    """
    parts = spec.split(":")
    if len(parts) not in (3, 4):
        sys.exit(f"Error: viewpoint spec must be 'prefix:frames_dir:homo_path[:offset]', got: {spec}")
    prefix, frames_dir, homo_path = parts[0], parts[1], parts[2]
    offset = int(parts[3]) if len(parts) == 4 else 0
    if not prefix.endswith("_"):
        prefix += "_"
    return prefix, Path(frames_dir).resolve(), Path(homo_path).resolve(), offset


def register(existing_model: Path, viewpoints: list[tuple[str, Path, Path, int]],
             out_dir: Path, gpu: int, sparse_idx: int, vocab_tree: Path):

    existing_model = existing_model.resolve()
    out_dir = out_dir.resolve()
    vocab_tree = vocab_tree.resolve()

    # --- Validate inputs ---
    colmap_dir = existing_model / "colmap"
    sparse_in = colmap_dir / "sparse" / str(sparse_idx)
    db_path = colmap_dir / "database.db"
    # Find existing frames directory
    frames_dir = colmap_dir / "images"
    if not frames_dir.is_dir():
        frames_dir = existing_model / "frames"
    if not frames_dir.is_dir():
        alt_frames = existing_model.parent / "shared_frames_merged"
        if alt_frames.is_dir():
            frames_dir = alt_frames
        else:
            sys.exit(f"Error: Cannot find existing frames directory. "
                     f"Tried colmap/images, frames/, and shared_frames_merged/")

    for path, label in [(sparse_in, "sparse model"), (db_path, "database.db"),
                         (frames_dir, "frames dir"), (vocab_tree, "vocab_tree")]:
        if not path.exists():
            sys.exit(f"Error: {label} not found: {path}")

    for prefix, vp_frames, vp_homo, offset in viewpoints:
        if not vp_frames.is_dir():
            sys.exit(f"Error: frames dir not found for {prefix}: {vp_frames}")
        if not vp_homo.exists():
            sys.exit(f"Error: homo90.txt not found for {prefix}: {vp_homo}")

    env = _colmap_env(gpu)

    # --- Step 1: Create combined frames directory ---
    print(f"\n{'='*60}")
    print(f"Step 1: Creating combined frames directory")
    combined_frames = out_dir / "frames"
    combined_frames.mkdir(parents=True, exist_ok=True)

    # Symlink existing frames (original names)
    existing_count = 0
    for f in sorted(frames_dir.iterdir()):
        if f.is_file():
            link = combined_frames / f.name
            if not link.exists():
                os.symlink(f.resolve(), link)
            existing_count += 1
    print(f"  Linked {existing_count} existing frames from {frames_dir}")

    # Symlink new frames from all viewpoints with their prefixes
    all_homo_frames = []  # list of (prefix, filename) for the combined image list
    total_new = 0
    for prefix, vp_frames, vp_homo, offset in viewpoints:
        with open(vp_homo) as fh:
            homo_frames = [line.strip() for line in fh if line.strip()]
        vp_count = 0
        for fname in homo_frames:
            src = vp_frames / fname
            if src.exists():
                link = combined_frames / f"{prefix}{fname}"
                if not link.exists():
                    os.symlink(src.resolve(), link)
                vp_count += 1
                all_homo_frames.append(f"{prefix}{fname}")
            else:
                print(f"  Warning: {src} not found, skipping")
        print(f"  Linked {vp_count} frames with prefix '{prefix}'")
        total_new += vp_count

    print(f"  Total new frames: {total_new}")

    # --- Step 2: Copy database, create combined image list ---
    print(f"\n{'='*60}")
    print(f"Step 2: Copying database and creating combined image list")
    out_db = out_dir / "database.db"
    if not out_db.exists():
        shutil.copy2(db_path, out_db)
        print(f"  Copied database.db → {out_db}")
    else:
        print(f"  database.db already exists, reusing")

    combined_homo = out_dir / "combined_homo90.txt"
    with open(combined_homo, "w") as fh:
        for frame in all_homo_frames:
            fh.write(f"{frame}\n")
    print(f"  Wrote combined image list ({len(all_homo_frames)} frames) → {combined_homo}")

    sparse_out = out_dir / "sparse"
    sparse_out.mkdir(exist_ok=True)

    # --- Step 3: Feature extraction for all new frames ---
    print(f"\n{'='*60}")
    print(f"Step 3: Extracting SIFT features for {total_new} new frames")
    _run(
        f"{COLMAP_BIN} feature_extractor "
        f"--database_path {out_db} "
        f"--image_path {combined_frames} "
        f"--image_list_path {combined_homo} "
        f"--ImageReader.single_camera 1 "
        f"--ImageReader.existing_camera_id 1 "
        f"--FeatureExtraction.use_gpu 1 "
        f"--FeatureExtraction.gpu_index 0",
        desc="COLMAP feature_extractor",
        env=env,
    )

    # --- Step 4: Exhaustive matching ---
    # The default vocab_tree_matcher path requires a faiss-format vocab tree
    # (COLMAP switched flann->faiss in May 2025); the on-disk vocab tree is
    # legacy flann. Exhaustive matching avoids the dependency entirely; for
    # a few hundred new frames it's also fast enough to be competitive.
    print(f"\n{'='*60}")
    print(f"Step 4: Exhaustive matching")
    _run(
        f"{COLMAP_BIN} exhaustive_matcher "
        f"--database_path {out_db} "
        f"--FeatureMatching.use_gpu 1 "
        f"--FeatureMatching.gpu_index 0",
        desc="COLMAP exhaustive_matcher",
        env=env,
    )

    # --- Step 5: Image registration ---
    print(f"\n{'='*60}")
    print(f"Step 5: Registering all new frames into existing model")
    _run(
        f"{COLMAP_BIN} image_registrator "
        f"--database_path {out_db} "
        f"--input_path {sparse_in} "
        f"--output_path {sparse_out}",
        desc="COLMAP image_registrator",
        env=env,
    )

    # --- Step 6: Post-process — remove old frames, apply global offsets ---
    print(f"\n{'='*60}")
    print(f"Step 6: Post-processing — removing base model frames, applying offsets")

    import pycolmap
    recon = pycolmap.Reconstruction(str(sparse_out))

    prefix_to_offset = {p: o for p, _, _, o in viewpoints}

    # Remove base model images (those without any viewpoint prefix)
    ids_to_remove = [iid for iid, img in recon.images.items()
                     if not any(img.name.startswith(p) for p in prefix_to_offset)]
    print(f"  Removing {len(ids_to_remove)} base model images")
    for iid in ids_to_remove:
        recon.deregister_image(iid)

    # Strip prefix and apply global offset to frame numbers
    for img in recon.images.values():
        for prefix, offset in prefix_to_offset.items():
            if img.name.startswith(prefix):
                local_num = int(img.name[len(prefix):].replace(".png", ""))
                global_num = local_num + offset
                img.name = f"{global_num:06d}.png"
                break

    sparse_final = out_dir / "sparse_final"
    sparse_final.mkdir(exist_ok=True)
    recon.write_text(str(sparse_final))

    # Reload to get accurate count
    recon2 = pycolmap.Reconstruction(str(sparse_final))
    nums = sorted([int(img.name.replace(".png", "")) for img in recon2.images.values()])
    print(f"  Final model: {len(recon2.images)} images, range {nums[0]:06d}-{nums[-1]:06d}")

    # --- Summary ---
    prefixes = [p for p, _, _, _ in viewpoints]
    print(f"\n{'='*60}")
    print(f"Registration complete!")
    print(f"  Base model:     {existing_model}")
    print(f"  Viewpoints:     {', '.join(prefixes)} ({total_new} total new frames)")
    print(f"  Output model:   {sparse_final}")
    print(f"  Workspace:      {out_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Register new viewpoint frames into an existing COLMAP model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--existing_model", type=Path, required=True,
                        help="Path to existing scene_colmap dir (with colmap/sparse/0/, colmap/database.db)")
    parser.add_argument("--viewpoints", nargs="+", required=True,
                        help="One or more viewpoint specs: 'prefix:frames_dir:homo_path'")
    parser.add_argument("--out_dir", type=Path, required=True,
                        help="Output directory for registration workspace")
    parser.add_argument("--gpu", type=int, default=0,
                        help="GPU index for COLMAP (default: 0)")
    parser.add_argument("--sparse_idx", type=int, default=0,
                        help="Sparse model index in existing model (default: 0)")
    parser.add_argument("--vocab_tree", type=Path, default=Path(VOCAB_TREE_DEFAULT),
                        help="Path to vocab tree binary")

    args = parser.parse_args()
    vps = [_parse_viewpoint(spec) for spec in args.viewpoints]
    register(args.existing_model, vps, args.out_dir, args.gpu, args.sparse_idx,
             args.vocab_tree)


if __name__ == "__main__":
    main()
