"""Two-stage scene COLMAP for MULTI-VIEWPOINT (sim) datasets.

WHY THIS EXISTS
---------------
Single-pass `reconstruct_sparse.sh` feeds ALL homography frames (nav + manip) to
the COLMAP mapper at once. For REAL milk (one continuous viewpoint) that gives one
connected model. For SIM (`momasplat_dataset_2`: several nav viewpoints + 7
stationary manip demos) it FRAGMENTS - the manip frames have little mutual
parallax and only sparse overlap with the nav pass, so COLMAP keeps splitting.

THE FIX (reproduces what the prior sim run did, cleanly)
--------------------------------------------------------
  Stage 1: mapper on NAV frames only  -> one well-connected base model
           (the nav pass drives the room, giving COLMAP the parallax it needs)
  Stage 2: image_registrator adds the MANIP frames into that base, then global BA.

This is the MINIMAL algorithmic change: same intrinsics, same mapper params - only
the ORDER frames enter the mapper changes (nav first, manip registered after).

FRAME LISTS
-----------
The frame SELECTION is deterministic from the (unchanged) data. Our fresh
homography-filter front-end under-selected nav frames (8 vs the prior run's 634 -
a flaky-front-end bug tracked separately in SIM_RUN_NOTES.md), so we take the
deterministic nav/manip frame lists the prior run computed from the IDENTICAL data
(homo90.txt = 634 nav, man_frames.txt = 158 manip) and run the RECONSTRUCTION
(feature extraction, matching, mapping, BA) fully fresh on our own frames. Nothing
from the prior reconstruction (database, poses, points) is reused.

TOGGLE
------
Real datasets: single-pass (run_scene_gsplat_with_gsam.py as usual).
Sim datasets:  two-stage (this script). One switch per dataset - see SIM_RUN_NOTES.md.
"""
import argparse, json, os, subprocess, sys, shutil
from pathlib import Path


def _run(cmd, desc):
    print(f"\n>>> {desc}\n  {' '.join(str(c) for c in cmd)}", flush=True)
    r = subprocess.run([str(c) for c in cmd])
    if r.returncode != 0:
        sys.exit(f"  FAILED ({desc}) exit {r.returncode}")
    print("  Done.", flush=True)


def classify(frames, gse, nav_demos):
    """Split frames nav/manip by the demo whose true range contains them
    (nearest demo for offset 'bleed' frames), labelled by role."""
    ranges = {d: (min(v), max(v)) for d, v in gse.items()}
    nav, man = [], []
    for f in frames:
        best, bd = None, 1e18
        for d, (lo, hi) in ranges.items():
            dist = 0 if lo <= f <= hi else min(abs(f - lo), abs(f - hi))
            if dist < bd:
                bd, best = dist, d
        (nav if best in nav_demos else man).append(f)
    return sorted(nav), sorted(man)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--colmap_dir", required=True)      # <root>/scene_colmap
    ap.add_argument("--images_dir", required=True)      # <root>/shared_frames_merged
    ap.add_argument("--global_json", required=True)
    ap.add_argument("--nav_frame_list", required=True,   # fixed-homography output (nav frames)
                    help="one <frame>.png per line, nav frames from the homography filter")
    ap.add_argument("--metadata_json", required=True,    # man/nav roles
                    help="metadata.json with 'man'/'nav' demo lists")
    ap.add_argument("--man_stride", type=int, default=8, # prior run sampled ~every 8th man frame
                    help="sample every Nth frame of each manip demo for registration")
    ap.add_argument("--nav_subsample", type=int, default=1,
                    help="keep every Nth nav frame (thins dense homography output for CPU exhaustive)")
    ap.add_argument("--camera_params", default="1554.6557812894976,1554.6557812894976,960,540")
    ap.add_argument("--colmap_bin", default="colmap")
    args = ap.parse_args()

    cdir = Path(args.colmap_dir)
    work = cdir / "colmap"
    work.mkdir(parents=True, exist_ok=True)
    db = work / "database.db"
    imgs = args.images_dir
    exists = lambda f: (Path(imgs) / f"{f:06d}.png").exists()

    # NAV frames = fixed-homography output (deterministic from the data).
    nav = sorted({int(l.strip().replace(".png", "")) for l in open(args.nav_frame_list) if l.strip()
                  and exists(int(l.strip().replace(".png", "")))})
    if args.nav_subsample > 1:  # thin dense nav for tractable exhaustive matching on CPU
        nav = nav[::args.nav_subsample]
    # MAN frames = every-Nth-frame of each manipulation demo (deterministic),
    # reproducing the prior run's ~158-frame registration set without reusing it.
    gse = json.load(open(args.global_json))
    meta = json.load(open(args.metadata_json))
    man_demos = set(meta.get("man", []))
    man = sorted({f for d in man_demos for f in range(min(gse[d]), max(gse[d]) + 1, args.man_stride)
                  if exists(f)})
    frames = sorted(set(nav) | set(man))
    print(f"[frames] nav={len(nav)} (homography)  man={len(man)} (stride {args.man_stride})  total={len(frames)}", flush=True)

    all_list = work / "all_frames.txt";  all_list.write_text("".join(f"{f:06d}.png\n" for f in frames))
    nav_list = work / "nav_frames.txt";  nav_list.write_text("".join(f"{f:06d}.png\n" for f in nav))
    (work / "man_frames.txt").write_text("".join(f"{f:06d}.png\n" for f in man))

    # Fresh front-end: feature extraction + exhaustive matching on OUR frames.
    if db.exists():
        db.unlink()
    # ★★★★★ MASK THE OBJECT OUT OF FEATURE EXTRACTION, NOT JUST OUT OF THE LOSS.
    #   The segmentation stage writes inverted (object-removed) masks and the splat was already
    #   receiving them via `sampling_masks_path` -- but that masks the LOSS only. COLMAP was
    #   still extracting SIFT features ON the object (measured: 12.98% of triangulated
    #   observations landed inside the object mask, against the ~3.4% of frame area it covers --
    #   3.8x over-represented, because a bottle is the highest-contrast thing on a plain table).
    #   WildGaussians then initialises Gaussians at those points and the loss mask excludes
    #   exactly those pixels from supervision, so they are NEVER CORRECTED and persist as a
    #   GHOST OBJECT baked into the static scene. A loss mask without a matching INIT mask is
    #   worse than no mask at all.
    #   run_scene_gsplat_with_gsam.py already builds the symlink farm COLMAP's convention wants
    #   (for image `000000.png` it reads `<mask_path>/000000.png.png` and extracts no features
    #   where the mask is black); nothing ever passed the flag, so it was read by nobody.
    mask_dir = cdir / "masks"
    feat_cmd = [args.colmap_bin, "feature_extractor", "--database_path", db,
                "--image_path", imgs, "--image_list_path", all_list,
                "--ImageReader.single_camera", "1",
                "--ImageReader.camera_model", "PINHOLE",
                "--ImageReader.camera_params", args.camera_params,
                "--FeatureExtraction.use_gpu", "0"]
    n_masks = len(os.listdir(mask_dir)) if mask_dir.is_dir() else 0
    if n_masks:
        feat_cmd += ["--ImageReader.mask_path", str(mask_dir)]
        print(f"[masks] {n_masks} masks at {mask_dir} -> NO features will be extracted on the "
              f"object. This is what keeps the object out of the scene splat's GEOMETRY.",
              flush=True)
    else:
        # Say so loudly: a guard that returns silently is indistinguishable from "nothing to do",
        # and the symptom here (a ghost object in the splat) only shows up hours later in a render.
        print(f"[masks] ★ NO MASKS at {mask_dir} -- features WILL be extracted on the object, so "
              f"COLMAP will seed points on it and the splat will learn it as static scene "
              f"content (a ghost object). Expected if this capture has no segmentation yet.",
              flush=True)
    _run(feat_cmd, "feature_extractor (all frames)")
    # EXHAUSTIVE (all-pairs) matching is REQUIRED: the scene is multi-viewpoint, so
    # cross-pass loop closures are what tie the driving passes into one model. The
    # prior run's DB had 149k verified pairs from exhaustive; sequential gave only
    # 11k -> mapper connected just 26 frames. CPU-only here (GPU colmap died in the
    # glibc downgrade), so nav is thinned to ~prior density to keep it tractable.
    _run([args.colmap_bin, "exhaustive_matcher", "--database_path", db,
          "--FeatureMatching.use_gpu", "0"], "exhaustive_matcher")

    # Stage 1: nav-only mapper -> base model (focal held fixed).
    nav_sparse = work / "sparse_navonly"
    if nav_sparse.exists():
        shutil.rmtree(nav_sparse)
    nav_sparse.mkdir(parents=True)
    _run([args.colmap_bin, "mapper", "--database_path", db, "--image_path", imgs,
          "--Mapper.image_list_path", nav_list, "--output_path", nav_sparse,
          "--Mapper.init_min_num_inliers", "50", "--Mapper.init_min_tri_angle", "2",
          "--Mapper.init_max_forward_motion", "0.99",
          "--Mapper.ba_refine_focal_length", "0",
          "--Mapper.ba_refine_principal_point", "0",
          "--Mapper.ba_refine_extra_params", "0"], "Stage 1: nav-only mapper")
    # pick the LARGEST model the mapper built (it may produce several)
    import pycolmap
    models = [(m, len(pycolmap.Reconstruction(str(m)).images))
              for m in nav_sparse.iterdir() if (m / "cameras.bin").exists()]
    assert models, "nav-only mapper produced no model"
    base = max(models, key=lambda x: x[1])[0]
    print(f"[nav model] picked {base} with {max(m[1] for m in models)} images "
          f"(built {len(models)} model(s): {sorted(m[1] for m in models)})", flush=True)

    # Stage 2: register manip frames into the nav base, then global BA -> sparse/0.
    out_sparse = work / "sparse" / "0"
    if (work / "sparse").exists():
        shutil.rmtree(work / "sparse")
    out_sparse.mkdir(parents=True)
    reg = work / "sparse_with_man"
    if reg.exists():
        shutil.rmtree(reg)
    reg.mkdir(parents=True)
    _run([args.colmap_bin, "image_registrator", "--database_path", db,
          "--input_path", base, "--output_path", reg],
         "Stage 2: register manip into nav model")
    _run([args.colmap_bin, "bundle_adjuster", "--input_path", reg, "--output_path", out_sparse,
          "--BundleAdjustment.refine_focal_length", "0",
          "--BundleAdjustment.refine_principal_point", "0",
          "--BundleAdjustment.refine_extra_params", "0"], "Stage 2b: global BA")
    print(f"\n[done] two-stage model -> {out_sparse}", flush=True)


if __name__ == "__main__":
    main()
