#!/usr/bin/env python3
"""
Generate per-viewpoint × per-IoU object_gsplat configs from a processed dataset.

For each (viewpoint, iou_threshold) pair, emits one YAML config and (per
viewpoint, IoU-independent) one vggt_demo_names_<viewpoint>.json. Reads
viewpoint and task_type from <root>/metadata.json (rich or flat format) and
respects <root>/skip_demos.json if present.

Usage:
  python utility_scripts/generate_obj_configs.py \
      --root-dir /mnt/efs/drawer_data_merged_processed \
      --object-index 0 \
      --iou-thresholds 0.7 0.8
"""
import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE_CONFIG = REPO_ROOT / "configs" / "base_obj_config.yaml"

# Constant intrinsics fallback used when <root>/intrinsics.json is absent.
# Sourced from /mnt/efs/man_merged_3viewpoints_processed/intrinsics.json (Tiago xtion head cam, 1920×1080).
DEFAULT_INTRINSICS = {"fx": 1507.21, "fy": 1508.42, "cx": 960, "cy": 540}


def load_metadata(path):
    md = json.load(open(path))
    if isinstance(md.get("demos"), dict):
        nav, man, view_of = [], [], {}
        for demo, entry in md["demos"].items():
            tt = entry.get("task_type", "man") if isinstance(entry, dict) else "man"
            view = entry.get("viewpoint", "default") if isinstance(entry, dict) else "default"
            view_of[demo] = view
            (nav if tt == "nav" else man).append(demo)
        return nav, man, view_of
    # Flat {"nav": [...], "man": [...]} — no per-demo viewpoint info available
    return list(md.get("nav", [])), list(md.get("man", [])), {}


def load_skip_set(path):
    if not path.exists():
        return set()
    return set(json.load(open(path)).get("skip", []))


def write_yaml(path, data):
    """Dump dict to YAML with insertion-order preservation."""
    with open(path, "w") as f:
        yaml.safe_dump(data, f, default_flow_style=False, sort_keys=False)


def build_config(root, object_index, iou, viewpoint, nav, demo_names_file,
                 has_intrinsics, max_steps, use_ba, center_crop, max_reproj_error,
                 cuda_devices, skip, wandb_project, reference_frame_idx=None,
                 il_frames_subdir="il_frames_padded", suffix_extra="",
                 disable_demo_filter=False):
    paths = {
        "root_dir": str(root),
        "metadata_json": "metadata.json",
        "colmap_path": "scene_colmap",
        "il_frames_subdir": il_frames_subdir,
    }
    if has_intrinsics:
        paths["intrinsics_json"] = "intrinsics.json"

    params = {
        "object_index": object_index,
        "iou_threshold": iou,
        "skip": skip,
        "use_ba": bool(use_ba),
        "suffix": f"_{viewpoint}{suffix_extra}",
        "center_crop": bool(center_crop),
        "nav_demo": list(nav),
        "max_reproj_error": max_reproj_error,
        "demo_names_vggt": demo_names_file,
        "max_steps": max_steps,
        "wandb_project": wandb_project,
    }
    if reference_frame_idx is not None:
        params["reference_frame_idx"] = reference_frame_idx

    cfg = {"base": "base_obj_config.yaml", "paths": paths, "params": params}
    if cuda_devices is not None:
        cfg["env"] = {"cuda_devices": str(cuda_devices)}
    return cfg


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root-dir", required=True)
    p.add_argument("--object-index", required=True, type=int)
    p.add_argument("--iou-thresholds", nargs="+", type=float, default=[0.7, 0.8])
    p.add_argument("--max-steps", type=int, default=60000)
    p.add_argument("--max-reproj-error", type=float, default=50)
    p.add_argument("--use-ba", dest="use_ba", action="store_true", default=True)
    p.add_argument("--no-use-ba", dest="use_ba", action="store_false")
    p.add_argument("--center-crop", dest="center_crop", action="store_true", default=True)
    p.add_argument("--no-center-crop", dest="center_crop", action="store_false")
    p.add_argument("--cuda-devices", default=None,
                   help='Override env.cuda_devices (e.g. "0"). Default: inherit from base_obj_config.')
    p.add_argument("--skip", default="",
                   help='params.skip token string (space-separated). E.g. "sim3 gsplat" for VGGT-only.')
    p.add_argument("--wandb-project", default=None,
                   help="params.wandb_project. Default: basename of root_dir.")
    p.add_argument("--base-config", default=str(DEFAULT_BASE_CONFIG),
                   help="Path to base_obj_config.yaml to copy into <root>/configs/")
    p.add_argument("--reference-indices", default=None,
                   help="Path to .reference_indices_per_view.json. Default: <root>/.reference_indices_per_view.json "
                        "if present (auto-detected). Resolved global frames are injected as params.reference_frame_idx.")
    p.add_argument("--test", action="store_true",
                   help="Also emit test-mode configs pointing at il_frames_padded_test_<view>/ "
                        "(suffix _test, max_steps capped at 1000). Run make_test_subset.py first.")
    p.add_argument("--force", action="store_true", help="Overwrite existing files")
    args = p.parse_args()

    root = Path(args.root_dir).resolve()
    if not root.exists():
        sys.exit(f"root_dir does not exist: {root}")

    metadata_path = root / "metadata.json"
    if not metadata_path.exists():
        sys.exit(f"metadata.json not found at {metadata_path}\n"
                 f"  If your metadata is at the merged-source level, symlink it:\n"
                 f"    ln -s /path/to/source/metadata.json {metadata_path}")

    nav_all, man_all, view_of = load_metadata(metadata_path)
    skip_set = load_skip_set(root / "skip_demos.json")
    if skip_set:
        print(f"[gen] Excluding {len(skip_set)} skipped demo(s): {sorted(skip_set)}")

    nav = [d for d in nav_all if d not in skip_set]
    man = [d for d in man_all if d not in skip_set]

    if not nav:
        sys.exit("[gen] ERROR: no nav demos available after skip filter — Sim3 cannot anchor.")
    if not man:
        sys.exit("[gen] ERROR: no man demos available after skip filter.")

    if view_of:
        by_view = defaultdict(list)
        for d in man:
            by_view[view_of.get(d, "default")].append(d)
        by_view = dict(by_view)
    else:
        print("[gen] No per-demo viewpoint info in metadata; bundling all man demos as one viewpoint 'all'.")
        by_view = {"all": man}

    print(f"[gen] Nav demos: {nav}")
    for view, demos in by_view.items():
        marker = " [WARN: < 3 demos, VGGT may be degenerate]" if len(demos) < 3 else ""
        print(f"[gen] Viewpoint {view!r}: {len(demos)} man demo(s) {demos}{marker}")

    configs_dir = root / "configs"
    configs_dir.mkdir(exist_ok=True)

    base_dst = configs_dir / "base_obj_config.yaml"
    if not base_dst.exists() or args.force:
        shutil.copy(args.base_config, base_dst)
        print(f"[gen] Copied base config -> {base_dst}")
    else:
        print(f"[gen] Kept existing {base_dst} (use --force to overwrite)")

    # Load resolved reference indices if present, to inject params.reference_frame_idx per viewpoint.
    ref_path = Path(args.reference_indices) if args.reference_indices else (root / ".reference_indices_per_view.json")
    refs_by_view = {}
    if ref_path.exists():
        try:
            ref_data = json.load(open(ref_path))
            for view, rec in ref_data.items():
                gf = rec.get("global_frame")
                if gf:
                    refs_by_view[view] = gf
            print(f"[gen] Loaded {len(refs_by_view)} resolved reference frames from {ref_path}: {refs_by_view}")
        except Exception as e:
            print(f"[gen] WARNING: failed to read {ref_path}: {e}")
    else:
        print(f"[gen] No reference_indices file at {ref_path} — configs will omit reference_frame_idx.")

    wandb_project = args.wandb_project or root.name
    print(f"[gen] wandb_project: {wandb_project}")

    intrinsics_path = root / "intrinsics.json"
    if not intrinsics_path.exists():
        with open(intrinsics_path, "w") as f:
            json.dump(DEFAULT_INTRINSICS, f, indent=2)
        print(f"[gen] {intrinsics_path} not present — wrote DEFAULT_INTRINSICS fallback "
              f"({DEFAULT_INTRINSICS}). Replace with the actual cam calibration if known.")
    has_intrinsics = True

    written_configs = []
    for view, demos in by_view.items():
        if not demos:
            print(f"[gen] Skipping viewpoint {view!r}: no man demos after skip filter")
            continue

        demo_names_file = f"vggt_demo_names_{view}.json"
        demo_names_path = root / demo_names_file
        union = list(dict.fromkeys(demos + nav))
        if not demo_names_path.exists() or args.force:
            with open(demo_names_path, "w") as f:
                json.dump(union, f, indent=2)
            print(f"[gen] Wrote {demo_names_path} ({len(union)} demos)")
        else:
            print(f"[gen] Kept existing {demo_names_path}")

        for iou in args.iou_thresholds:
            iou_tag = f"{int(round(iou * 100)):03d}"   # 0.7 -> "070", 0.75 -> "075"
            cfg_name = f"obj_config_obj{args.object_index}_{view}_iou{iou_tag}.yaml"
            cfg_path = configs_dir / cfg_name

            if cfg_path.exists() and not args.force:
                print(f"[gen] Kept existing {cfg_path}")
                written_configs.append(cfg_path)
                continue

            cfg = build_config(
                root=root, object_index=args.object_index, iou=iou,
                viewpoint=view, nav=nav, demo_names_file=demo_names_file,
                has_intrinsics=has_intrinsics, max_steps=args.max_steps,
                use_ba=args.use_ba, center_crop=args.center_crop,
                max_reproj_error=args.max_reproj_error,
                cuda_devices=args.cuda_devices,
                skip=args.skip,
                wandb_project=wandb_project,
                reference_frame_idx=refs_by_view.get(view),
            )
            write_yaml(cfg_path, cfg)
            written_configs.append(cfg_path)
            print(f"[gen] Wrote {cfg_path}")

            if args.test:
                test_cfg_name = f"obj_config_obj{args.object_index}_{view}_iou{iou_tag}_test.yaml"
                test_cfg_path = configs_dir / test_cfg_name
                if test_cfg_path.exists() and not args.force:
                    print(f"[gen] Kept existing {test_cfg_path}")
                    written_configs.append(test_cfg_path)
                else:
                    test_cfg = build_config(
                        root=root, object_index=args.object_index, iou=iou,
                        viewpoint=view, nav=nav, demo_names_file=demo_names_file,
                        has_intrinsics=has_intrinsics, max_steps=min(args.max_steps, 1000),
                        use_ba=args.use_ba, center_crop=args.center_crop,
                        max_reproj_error=args.max_reproj_error,
                        cuda_devices=args.cuda_devices,
                        skip=args.skip,
                        wandb_project=wandb_project,
                        reference_frame_idx=refs_by_view.get(view),
                        il_frames_subdir=f"il_frames_padded_test_{view}",
                        suffix_extra="_test",
                    )
                    write_yaml(test_cfg_path, test_cfg)
                    written_configs.append(test_cfg_path)
                    print(f"[gen] Wrote {test_cfg_path} (test, points at il_frames_padded_test_{view}/)")

    # Always emit a combined "all_views" config (one per IoU) that unions all man demos + nav.
    all_man_demos = []
    for view, demos in by_view.items():
        all_man_demos.extend(demos)
    all_demo_names_file = "vggt_demo_names_all_views.json"
    all_demo_names_path = root / all_demo_names_file
    all_union = list(dict.fromkeys(all_man_demos + nav))
    if not all_demo_names_path.exists() or args.force:
        with open(all_demo_names_path, "w") as f:
            json.dump(all_union, f, indent=2)
        print(f"[gen] Wrote {all_demo_names_path} ({len(all_union)} demos: all viewpoints + nav)")
    else:
        print(f"[gen] Kept existing {all_demo_names_path}")

    for iou in args.iou_thresholds:
        iou_tag = f"{int(round(iou * 100)):03d}"
        cfg_name = f"obj_config_obj{args.object_index}_all_views_iou{iou_tag}.yaml"
        cfg_path = configs_dir / cfg_name
        if cfg_path.exists() and not args.force:
            print(f"[gen] Kept existing {cfg_path}")
            written_configs.append(cfg_path)
            continue
        cfg = build_config(
            root=root, object_index=args.object_index, iou=iou,
            viewpoint="all_views", nav=nav, demo_names_file=all_demo_names_file,
            has_intrinsics=has_intrinsics, max_steps=args.max_steps,
            use_ba=args.use_ba, center_crop=args.center_crop,
            max_reproj_error=args.max_reproj_error,
            cuda_devices=args.cuda_devices,
            skip=args.skip,
            wandb_project=wandb_project,
            reference_frame_idx=None,  # no single resolved ref makes sense across viewpoints
        )
        write_yaml(cfg_path, cfg)
        written_configs.append(cfg_path)
        print(f"[gen] Wrote {cfg_path} (combined all-viewpoints)")

        if args.test:
            test_cfg_name = f"obj_config_obj{args.object_index}_all_views_iou{iou_tag}_test.yaml"
            test_cfg_path = configs_dir / test_cfg_name
            if test_cfg_path.exists() and not args.force:
                print(f"[gen] Kept existing {test_cfg_path}")
                written_configs.append(test_cfg_path)
            else:
                test_cfg = build_config(
                    root=root, object_index=args.object_index, iou=iou,
                    viewpoint="all_views", nav=nav, demo_names_file=all_demo_names_file,
                    has_intrinsics=has_intrinsics, max_steps=min(args.max_steps, 1000),
                    use_ba=args.use_ba, center_crop=args.center_crop,
                    max_reproj_error=args.max_reproj_error,
                    cuda_devices=args.cuda_devices,
                    skip=args.skip,
                    wandb_project=wandb_project,
                    reference_frame_idx=None,
                    il_frames_subdir="il_frames_padded_test_all_views",
                    suffix_extra="_test",
                )
                write_yaml(test_cfg_path, test_cfg)
                written_configs.append(test_cfg_path)
                print(f"[gen] Wrote {test_cfg_path} (test, all-viewpoints)")

    print(f"\n[gen] Done. {len(written_configs)} configs ready under {configs_dir}/")
    print("[gen] Launch them with:")
    for p in written_configs:
        rel = p.relative_to(root) if str(p).startswith(str(root)) else p
        print(f"  python run_object_gsplat.py --config {p}")


if __name__ == "__main__":
    main()
