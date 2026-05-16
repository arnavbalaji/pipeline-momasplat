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
import random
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
                 run_suffix_token="", vggt_max_frames=None, nav_stride=None,
                 _passthrough=None, disable_demo_filter=False):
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
        "suffix": f"_{viewpoint}{suffix_extra}{run_suffix_token}",
        "center_crop": bool(center_crop),
        "nav_demo": list(nav),
        "max_reproj_error": max_reproj_error,
        "demo_names_vggt": demo_names_file,
        "max_steps": max_steps,
        "wandb_project": wandb_project,
    }
    if reference_frame_idx is not None:
        params["reference_frame_idx"] = reference_frame_idx
    if vggt_max_frames is not None:
        params["vggt_max_frames"] = int(vggt_max_frames)
    if nav_stride is not None:
        params["nav_stride"] = int(nav_stride)
    # Sim3 pose-outlier flags (passthrough from unified config)
    for k in ("filter_pose_outliers", "pose_outlier_zscore", "pose_outlier_min_inliers"):
        v = _passthrough.get(k) if isinstance(_passthrough, dict) else None
        if v is not None:
            params[k] = v

    cfg = {"base": "base_obj_config.yaml", "paths": paths, "params": params}
    if cuda_devices is not None:
        cfg["env"] = {"cuda_devices": str(cuda_devices)}
    return cfg


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root-dir", required=True)
    p.add_argument("--object-index", required=True, type=int)
    p.add_argument("--config", default=None,
                   help="Optional unified-config YAML to read params.iou_thresholds from. "
                        "CLI --iou-thresholds overrides if explicitly passed.")
    p.add_argument("--iou-thresholds", nargs="+", type=float, default=None,
                   help="IoU thresholds to sweep. If omitted, falls back to params.iou_thresholds "
                        "in --config, else [0.7, 0.8].")
    p.add_argument("--num-subsets", type=int, default=None,
                   help="Number of random man-demo subsets to emit (default mode). "
                        "Falls back to params.num_subsets in --config, else 3.")
    p.add_argument("--subset-size", type=int, default=None,
                   help="Size of each random subset (man demos only; nav is unioned in). "
                        "Falls back to params.subset_size in --config, else 20.")
    p.add_argument("--seed", type=int, default=None,
                   help="RNG seed for subset sampling. Falls back to params.subset_seed, else 42.")
    p.add_argument("--by-viewpoint", action="store_true",
                   help="Use legacy per-viewpoint grouping instead of random subsets.")
    p.add_argument("--run-suffix", default=None,
                   help="String appended to the per-config suffix and config filename so a new "
                        "sweep writes to fresh output dirs without clobbering an earlier sweep. "
                        "Falls back to params.run_suffix in --config. Example: 'with_reference_frame'.")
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
    p.add_argument("--explicit-demos", default=None,
                   help="Comma-separated demo list. Bypasses random-subsets / by-viewpoint and emits "
                        "exactly one config + one vggt_demo_names_<explicit-name>.json. "
                        "Use with --explicit-name and --explicit-base-view (for ref-frame lookup).")
    p.add_argument("--explicit-name", default=None,
                   help="Tag used as the viewpoint key for the single explicit-demos config "
                        "(e.g. 'view1_r0_demo5'). Required with --explicit-demos.")
    p.add_argument("--explicit-base-view", default=None,
                   help="Underlying viewpoint (e.g. 'view1') used to look up reference_frame_idx "
                        "for the explicit config. Required with --explicit-demos.")
    p.add_argument("--force", action="store_true", help="Overwrite existing files")
    args = p.parse_args()

    root = Path(args.root_dir).resolve()
    if not root.exists():
        sys.exit(f"root_dir does not exist: {root}")

    cfg_params = {}
    if args.config:
        cfg_path = Path(args.config).resolve()
        if not cfg_path.exists():
            sys.exit(f"--config not found: {cfg_path}")
        cfg_data = yaml.safe_load(open(cfg_path)) or {}
        cfg_params = cfg_data.get("params") or {}
        print(f"[gen] Loaded params from {cfg_path}")

    def _resolve(cli_val, key, default):
        if cli_val is not None:
            return cli_val
        if key in cfg_params and cfg_params[key] is not None:
            return cfg_params[key]
        return default

    args.iou_thresholds = (
        [float(x) for x in args.iou_thresholds]
        if args.iou_thresholds is not None
        else [float(x) for x in _resolve(None, "iou_thresholds", [0.7, 0.8])]
    )
    args.num_subsets = int(_resolve(args.num_subsets, "num_subsets", 3))
    args.subset_size = int(_resolve(args.subset_size, "subset_size", 20))
    args.seed = int(_resolve(args.seed, "subset_seed", 42))
    args.run_suffix = _resolve(args.run_suffix, "run_suffix", "") or ""
    cfg_vggt_max_frames = cfg_params.get("vggt_max_frames")
    cfg_nav_stride = cfg_params.get("nav_stride")
    if args.run_suffix and not args.run_suffix.startswith("_"):
        run_suffix_token = f"_{args.run_suffix}"
    else:
        run_suffix_token = args.run_suffix  # already starts with "_" or is ""
    print(f"[gen] iou_thresholds={args.iou_thresholds}  "
          f"num_subsets={args.num_subsets}  subset_size={args.subset_size}  seed={args.seed}  "
          f"mode={'by-viewpoint' if args.by_viewpoint else 'random-subsets'}")

    metadata_path = root / "metadata.json"
    if not metadata_path.exists():
        sys.exit(f"metadata.json not found at {metadata_path}\n"
                 f"  If your metadata is at the merged-source level, symlink it:\n"
                 f"    ln -s /path/to/source/metadata.json {metadata_path}")

    nav_all, man_all, view_of = load_metadata(metadata_path)
    # If the unified config explicitly pins params.nav_demo (list of demos),
    # use it to override the auto-discovered set — restricts obj-gsplat to the
    # user-specified nav candidates.
    cfg_nav_override = cfg_params.get("nav_demo")
    if cfg_nav_override:
        if isinstance(cfg_nav_override, str):
            cfg_nav_override = [cfg_nav_override]
        nav_all = [d for d in cfg_nav_override if d in nav_all]
        print(f"[gen] params.nav_demo override → nav candidates: {nav_all}")
    skip_set = load_skip_set(root / "skip_demos.json")
    if skip_set:
        print(f"[gen] Excluding {len(skip_set)} skipped demo(s): {sorted(skip_set)}")

    nav = [d for d in nav_all if d not in skip_set]
    man = [d for d in man_all if d not in skip_set]

    if not nav:
        sys.exit("[gen] ERROR: no nav demos available after skip filter — Sim3 cannot anchor.")
    if not man:
        sys.exit("[gen] ERROR: no man demos available after skip filter.")

    # Group man demos by viewpoint first — we always sample within a viewpoint
    # (mixed-viewpoint VGGT runs produce broken geometry per the empirical
    # findings in the run-object-gsplat skill).
    if view_of:
        man_by_view = defaultdict(list)
        for d in man:
            man_by_view[view_of.get(d, "default")].append(d)
        man_by_view = dict(man_by_view)
    else:
        print("[gen] No per-demo viewpoint info in metadata; bundling all man demos as one viewpoint 'all'.")
        man_by_view = {"all": man}

    if args.explicit_demos:
        if not args.explicit_name or not args.explicit_base_view:
            sys.exit("[gen] --explicit-demos requires --explicit-name and --explicit-base-view")
        explicit_demos = [d.strip() for d in args.explicit_demos.split(",") if d.strip()]
        if not explicit_demos:
            sys.exit("[gen] --explicit-demos parsed to an empty list")
        unknown = [d for d in explicit_demos if d not in man]
        if unknown:
            sys.exit(f"[gen] --explicit-demos contains demo(s) not in man-pool (post-skip): {unknown}")
        by_view = {args.explicit_name: explicit_demos}
        print(f"[gen] Explicit-demos mode: name={args.explicit_name!r} base_view={args.explicit_base_view!r} "
              f"demos={explicit_demos}")
    elif args.by_viewpoint:
        # Legacy mode: one config per viewpoint, all demos in that viewpoint.
        by_view = man_by_view
    else:
        # Default: per-viewpoint × num_subsets random samples of subset_size demos.
        by_view = {}
        rng = random.Random(args.seed)
        for v, vdemos in man_by_view.items():
            if not vdemos:
                continue
            k = min(args.subset_size, len(vdemos))
            if k < args.subset_size:
                print(f"[gen]   {v}: only {len(vdemos)} man demos — clamping subset_size to {k}")
            for i in range(1, args.num_subsets + 1):
                # Salt the seed by viewpoint name so subsets per view are independent
                # but reproducible. Different viewpoints draw different demos.
                v_rng = random.Random(f"{args.seed}|{v}|{i}")
                sample = sorted(v_rng.sample(vdemos, k))
                by_view[f"{v}_subset{i}"] = sample
        print(f"[gen] Per-viewpoint random subsets (seed={args.seed}, size={args.subset_size}, "
              f"n_per_view={args.num_subsets}):")
        for name, demos in by_view.items():
            print(f"[gen]   {name}: {demos}")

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

    # Reference-frame resolution order (highest to lowest):
    #   1. --reference-indices <path> on CLI: explicit JSON override
    #   2. params.reference_frames in --config (a {view: global_frame} map)
    #   3. <root>/.reference_indices_per_view.json (resolver output)
    #   4. None (configs omit reference_frame_idx; VGGT picks its internal default)
    refs_by_view = {}
    if args.reference_indices:
        ref_path = Path(args.reference_indices)
        if not ref_path.exists():
            sys.exit(f"--reference-indices not found: {ref_path}")
        ref_data = json.load(open(ref_path))
        for view, rec in ref_data.items():
            gf = rec.get("global_frame") if isinstance(rec, dict) else rec
            if gf is not None:
                refs_by_view[view] = int(gf)
        print(f"[gen] Loaded reference frames from --reference-indices {ref_path}: {refs_by_view}")
    elif cfg_params.get("reference_frames"):
        local_se_path = root / "start_end_frames.json"
        global_se_path = root / "global_start_end_frames.json"
        local_se = json.load(open(local_se_path)) if local_se_path.exists() else None
        global_se = json.load(open(global_se_path)) if global_se_path.exists() else None
        for v, entry in cfg_params["reference_frames"].items():
            if entry is None:
                continue
            if isinstance(entry, dict):
                demo = entry.get("demo")
                local_frame = entry.get("local_frame")
                if demo is None or local_frame is None:
                    sys.exit(f"[gen] reference_frames[{v}] dict must have 'demo' and 'local_frame' keys; got {entry}")
                if local_se is None or global_se is None:
                    sys.exit(f"[gen] need both start_end_frames.json and global_start_end_frames.json under {root} "
                             f"to convert local→global; missing files for reference_frames[{v}].")
                if demo not in global_se or demo not in local_se:
                    sys.exit(f"[gen] reference_frames[{v}].demo={demo!r} not found in start_end_frames JSON(s).")
                offset = int(global_se[demo][0]) - int(local_se[demo][0])
                refs_by_view[str(v)] = int(local_frame) + offset
            else:
                refs_by_view[str(v)] = int(entry)
        print(f"[gen] Loaded reference frames from --config params.reference_frames: {refs_by_view}")
    else:
        auto_path = root / ".reference_indices_per_view.json"
        if auto_path.exists():
            try:
                ref_data = json.load(open(auto_path))
                for view, rec in ref_data.items():
                    gf = rec.get("global_frame") if isinstance(rec, dict) else None
                    if gf:
                        refs_by_view[view] = int(gf)
                print(f"[gen] Auto-loaded {len(refs_by_view)} reference frames from {auto_path}: {refs_by_view}")
            except Exception as e:
                print(f"[gen] WARNING: failed to read {auto_path}: {e}")
        else:
            print(f"[gen] No reference frames specified (CLI / config / {auto_path.name}) — "
                  f"configs will omit reference_frame_idx.")

    # Resolution order for wandb project:
    #   1. --wandb-project on CLI (explicit override)
    #   2. params.wandb_project_name in --config + "_obj_gsplat" suffix
    #      (keeps obj-gsplat runs in their own project, separate from seg/scene
    #      which use the un-suffixed name from unified_config.yaml)
    #   3. fallback: basename of root_dir
    if args.wandb_project:
        wandb_project = args.wandb_project
    elif cfg_params.get("wandb_project_name"):
        wandb_project = f"{cfg_params['wandb_project_name']}_obj_gsplat"
    else:
        wandb_project = root.name
    print(f"[gen] wandb_project: {wandb_project}")

    intrinsics_path = root / "intrinsics.json"
    if not intrinsics_path.exists():
        with open(intrinsics_path, "w") as f:
            json.dump(DEFAULT_INTRINSICS, f, indent=2)
        print(f"[gen] {intrinsics_path} not present — wrote DEFAULT_INTRINSICS fallback "
              f"({DEFAULT_INTRINSICS}). Replace with the actual cam calibration if known.")
    has_intrinsics = True

    def _resolve_ref(view_key):
        # Match exact key first; fall back to stripping "_subset<N>" so a unified-config
        # entry keyed on the base viewpoint ("view1") applies to every subset of it.
        if view_key in refs_by_view:
            return refs_by_view[view_key]
        if args.explicit_demos and view_key == args.explicit_name:
            return refs_by_view.get(args.explicit_base_view)
        base = view_key.split("_subset")[0]
        return refs_by_view.get(base)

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
            cfg_name = f"obj_config_obj{args.object_index}_{view}{run_suffix_token}_iou{iou_tag}.yaml"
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
                reference_frame_idx=_resolve_ref(view),
                run_suffix_token=run_suffix_token,
                vggt_max_frames=cfg_vggt_max_frames,
                nav_stride=cfg_nav_stride,
                _passthrough=cfg_params,
            )
            write_yaml(cfg_path, cfg)
            written_configs.append(cfg_path)
            print(f"[gen] Wrote {cfg_path}")

            if args.test:
                test_cfg_name = f"obj_config_obj{args.object_index}_{view}{run_suffix_token}_iou{iou_tag}_test.yaml"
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
                        reference_frame_idx=_resolve_ref(view),
                        run_suffix_token=run_suffix_token,
                        vggt_max_frames=cfg_vggt_max_frames,
                        nav_stride=cfg_nav_stride,
                        _passthrough=cfg_params,
                        il_frames_subdir=f"il_frames_padded_test_{view}",
                        suffix_extra="_test",
                    )
                    write_yaml(test_cfg_path, test_cfg)
                    written_configs.append(test_cfg_path)
                    print(f"[gen] Wrote {test_cfg_path} (test, points at il_frames_padded_test_{view}/)")

    # In random-subsets mode the subsets are themselves cross-viewpoint samples,
    # so the combined "all_views" config is redundant.
    if not args.by_viewpoint:
        print(f"\n[gen] Done. {len(written_configs)} configs ready under {configs_dir}/")
        print("[gen] Launch them with:")
        for p in written_configs:
            print(f"  python run_object_gsplat.py --config {p}")
        return

    # Per-viewpoint mode: also emit a combined "all_views" config (one per IoU).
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
        cfg_name = f"obj_config_obj{args.object_index}_all_views{run_suffix_token}_iou{iou_tag}.yaml"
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
            run_suffix_token=run_suffix_token,
            vggt_max_frames=cfg_vggt_max_frames,
            nav_stride=cfg_nav_stride,
            _passthrough=cfg_params,
        )
        write_yaml(cfg_path, cfg)
        written_configs.append(cfg_path)
        print(f"[gen] Wrote {cfg_path} (combined all-viewpoints)")

        if args.test:
            test_cfg_name = f"obj_config_obj{args.object_index}_all_views{run_suffix_token}_iou{iou_tag}_test.yaml"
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
                    run_suffix_token=run_suffix_token,
                    vggt_max_frames=cfg_vggt_max_frames,
                    nav_stride=cfg_nav_stride,
                    _passthrough=cfg_params,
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
