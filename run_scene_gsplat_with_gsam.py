import os
import json
import time
import argparse

from pipeline_utils import load_config, run_command, get_video_longside
from processing_utils import wandb_logging


def _write_filtered_split_lists(*, input_dir, colmap_path, global_frames_json, test_holdout_every_n=8, exclude_frames=None):
    """Build train_list.txt / test_list.txt under colmap_path that exclude any
    image whose frame index falls inside a skipped demo's padded range.

    Reads `<input_dir>/skip_demos.json` (per-dataset) and `global_frames_json`
    (the same file COLMAP/preprocess use). For each skipped demo, the *padded*
    range `[padded_start, padded_end]` (entries 2,3 of the global json tuple)
    is treated as exclusive — any image with frame index inside [start, end]
    inclusive is dropped. nerfbaselines' colmap loader auto-honors these files
    (datasets/colmap.py:413).

    No-op when skip_demos.json is missing or has empty `skip` list.
    """
    skip_path = os.path.join(input_dir, "skip_demos.json")
    if not os.path.exists(skip_path):
        print(f"[filter_skip_demos] {skip_path} not found, skipping split filter")
        return
    import json as _json
    with open(skip_path) as f:
        skip_data = _json.load(f)
    skip_demos = skip_data.get("skip", []) if isinstance(skip_data, dict) else list(skip_data)
    # Per-frame exclude list (e.g. registered frames whose object masks are stale/missing).
    # Normalize to bare stems so callers can pass either "001713" or "001713.png".
    exclude_set = {os.path.splitext(str(x))[0] for x in (exclude_frames or [])}
    if not skip_demos and not exclude_set:
        print(f"[filter_skip_demos] skip list + exclude_frames empty, no filtering needed")
        return
    if not os.path.exists(global_frames_json):
        print(f"[filter_skip_demos] {global_frames_json} not found, cannot resolve frame ranges")
        return
    with open(global_frames_json) as f:
        global_frames = _json.load(f)

    # Each demo's actual contribution in merged.mp4 spans [span_lo, next_demo.span_lo - 1]
    # (the 4th tuple entry is just il_end + buffer, not the true upper bound — see
    # gap frames between demo_N.span_hi and demo_{N+1}.span_lo that the segmenter
    # produced as all-ones masks). Sort all demos by span_lo, then for each skipped
    # demo set hi = (next demo's span_lo - 1) or the on-disk max for the final demo.
    def _span_lo(entry):
        return entry[2] if len(entry) >= 4 else entry[0]
    sorted_demos = sorted(global_frames.items(), key=lambda kv: _span_lo(kv[1]))
    span_los = [_span_lo(e) for _, e in sorted_demos]
    next_lo_by_demo = {sorted_demos[i][0]: span_los[i + 1] for i in range(len(sorted_demos) - 1)}
    skipped_ranges = []
    for d in skip_demos:
        if d not in global_frames:
            print(f"[filter_skip_demos] WARN: {d} listed in skip_demos.json but absent from global_frames")
            continue
        lo = _span_lo(global_frames[d])
        hi = next_lo_by_demo.get(d, _span_lo(global_frames[d]) + 10**9) - 1
        skipped_ranges.append((int(lo), int(hi), d))

    def _is_skipped(frame_idx):
        for lo, hi, _name in skipped_ranges:
            if lo <= frame_idx <= hi:
                return True
        return False

    # Read COLMAP image names (the loader reads from sparse/0 by default,
    # falling back to sparse — match that probe order).
    images_dict = None
    for sparse_sub in ("sparse/0", "sparse/1", "sparse"):
        sparse_dir = os.path.join(colmap_path, sparse_sub)
        if os.path.exists(os.path.join(sparse_dir, "images.bin")):
            from nerfbaselines.datasets._colmap_utils import read_images_binary
            images_dict = read_images_binary(os.path.join(sparse_dir, "images.bin"))
            break
        if os.path.exists(os.path.join(sparse_dir, "images.txt")):
            from nerfbaselines.datasets._colmap_utils import read_images_text
            images_dict = read_images_text(os.path.join(sparse_dir, "images.txt"))
            break
    if images_dict is None:
        print(f"[filter_skip_demos] no COLMAP images.{{bin,txt}} found under {colmap_path}/sparse* — skipping")
        return

    image_names = sorted(im.name for im in images_dict.values())  # natural sort by 6-digit zero-pad

    kept = []
    dropped = []
    unparseable = 0
    for name in image_names:
        stem = os.path.splitext(name)[0]
        try:
            frame_idx = int(stem)
        except ValueError:
            unparseable += 1
            kept.append(name)  # don't drop names we can't parse
            continue
        if _is_skipped(frame_idx) or stem in exclude_set:
            dropped.append(name)
        else:
            kept.append(name)

    # Test holdout: every-Nth from the KEPT list (matches nerfbaselines LLFF default
    # of every-8th when test_holdout_every_n=8).
    test_set = set(kept[i] for i in range(0, len(kept), test_holdout_every_n)) if test_holdout_every_n > 1 else set()
    train_list = [n for n in kept if n not in test_set]
    test_list = [n for n in kept if n in test_set]

    train_path = os.path.join(colmap_path, "train_list.txt")
    test_path = os.path.join(colmap_path, "test_list.txt")
    with open(train_path, "w") as f:
        f.write("\n".join(train_list) + "\n")
    with open(test_path, "w") as f:
        f.write("\n".join(test_list) + "\n")
    print(f"[filter_skip_demos] wrote {train_path} ({len(train_list)} images), {test_path} ({len(test_list)} images); "
          f"dropped {len(dropped)} skipped-demo frames from {len(image_names)} registered "
          f"(skipped demos: {[n for _,_,n in skipped_ranges]}, unparseable filenames: {unparseable})")


def _write_summary(path, records):
    """Write a timing summary file with one section per completed step."""
    with open(path, "w") as f:
        for r in records:
            f.write(f"[{r['step']}]\n")
            f.write(f"  command:  {r['cmd']}\n")
            f.write(f"  log:      {r['log']}\n")
            f.write(f"  duration: {r['duration']:.1f}s\n")
            f.write(f"  status:   {r['status']}\n\n")
        total = sum(r['duration'] for r in records)
        f.write(f"TOTAL: {total:.1f}s\n")


def main():
    parser = argparse.ArgumentParser(description="Run Scene COLMAP + Wild-Gaussians Training + Interpolation")
    parser.add_argument("--config", type=str, required=True, help="Path to config_scene.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)

    skip = cfg['params'].get('skip', "")

    epic_code_dir = cfg['paths']['epic_fields_code_dir']
    env_cfg  = cfg['env']
    data_cfg = cfg['data']

    input_dir       = os.path.abspath(data_cfg['input_dir'])
    # nav_demos_for_colmap (COLMAP-specific subset) takes precedence over the
    # dataset-wide nav_demo classification. Falls back to data.nav_demo, then
    # to auto-derived from <input_dir>/metadata.json.
    nav_demo        = (
        data_cfg.get('nav_demos_for_colmap')
        or data_cfg.get('nav_demo', None)
    )
    remove_list     = data_cfg.get('remove_list', None)
    colmap_dir_name = data_cfg.get('colmap_dir_name', 'scene_colmap')
    colmap_subdir   = data_cfg.get('colmap_subdir', 'colmap')

    # nav_demo fallback: derive from <input_dir>/metadata.json when not set.
    # Rich format: {"demos": {"demo_X": {"task_type": "nav"|"man", ...}}}
    # Flat format: {"nav": ["demo_X", ...], "man": [...]}
    if nav_demo is None:
        meta_path = os.path.join(input_dir, "metadata.json")
        if os.path.exists(meta_path):
            try:
                with open(meta_path) as _f:
                    _meta = json.load(_f)
                if isinstance(_meta, dict) and 'demos' in _meta:
                    nav_demo = [k for k, v in _meta['demos'].items()
                                if v.get('task_type') == 'nav']
                elif isinstance(_meta, dict) and 'nav' in _meta:
                    nav_demo = list(_meta['nav'])
                if nav_demo:
                    print(f"[nav_demo] auto-derived {len(nav_demo)} from "
                          f"metadata.json: {sorted(nav_demo)}")
                else:
                    print(f"[nav_demo] metadata.json has no nav demos")
            except Exception as _e:
                print(f"[nav_demo] failed to read {meta_path}: {_e}")
        else:
            print(f"[nav_demo] no metadata.json at {meta_path}")

    # skip_demos.json (per-dataset, written next to merged.mp4) drops demos from
    # the COLMAP feed entirely. Filter nav_demo by it and pass the residual list
    # through to demo.py via --skip_demos so add_frames can also drop their
    # frames from homo90.txt.
    skip_demos_json = os.path.join(input_dir, "skip_demos.json")
    skip_demos      = []
    if os.path.exists(skip_demos_json):
        try:
            with open(skip_demos_json) as _f:
                _data = json.load(_f)
            skip_demos = list(_data.get('skip', []))
        except Exception as _e:
            print(f"[skip_demos] failed to read {skip_demos_json}: {_e}")
        if skip_demos:
            if isinstance(nav_demo, list):
                pre = list(nav_demo)
                nav_demo = [d for d in nav_demo if d not in set(skip_demos)]
                dropped = sorted(set(pre) - set(nav_demo))
                if dropped:
                    print(f"[skip_demos] removed {dropped} from nav_demo")
            print(f"[skip_demos] {len(skip_demos)} demos will be dropped from "
                  f"COLMAP feed: {skip_demos}")

    center_crop_colmap = cfg['params'].get('center_crop_colmap', False)
    homo_overlap       = cfg['params'].get('homo_overlap', None)
    colmap_dir_suffix  = cfg['params'].get('colmap_dir_suffix', '')

    # Video path fed to COLMAP (cropped version if center_crop_colmap is set)
    colmap_video = os.path.join(input_dir, "merged_cropped.mp4" if center_crop_colmap else "merged.mp4")

    # Shared frames dir — keyed to the video used so cropped/non-cropped never mix:
    #   merged.mp4         → shared_frames_merged/
    #   merged_cropped.mp4 → shared_frames_merged_cropped/
    video_stem = "merged_cropped" if center_crop_colmap else "merged"
    shared_frames_dir = os.path.join(input_dir, f"shared_frames_{video_stem}")

    # Derived paths — build suffix shared by colmap dir, gsplat output dir, and log dir
    effective_colmap_dir = colmap_dir_name
    if center_crop_colmap:
        effective_colmap_dir += "_cropped"
    if homo_overlap is not None:
        effective_colmap_dir += f"_homo{homo_overlap}"
    if colmap_dir_suffix:
        effective_colmap_dir += f"_{colmap_dir_suffix}"
    colmap_out_path = os.path.join(input_dir, effective_colmap_dir)

    # Scene masks: run_segmentation.py writes them WITHOUT the homo_overlap suffix.
    seg_effective_colmap_dir = colmap_dir_name
    if center_crop_colmap:
        seg_effective_colmap_dir += "_cropped"
    seg_colmap_out_path = os.path.join(input_dir, seg_effective_colmap_dir)
    scene_masks_path = os.path.join(seg_colmap_out_path, "scene_masks")

    # gsplat output: explicit override, or gsplat_scene_{suffix} mirroring the colmap dir suffix
    _gsplat_default = os.path.join(input_dir, "gsplat_scene" + effective_colmap_dir[len(colmap_dir_name):])
    gsplat_output_dir  = os.path.abspath(data_cfg.get('gsplat_output_dir', _gsplat_default))
    os.makedirs(gsplat_output_dir, exist_ok=True)
    global_frames_json = os.path.join(input_dir, "global_start_end_frames.json")
    log_dir            = os.path.join(input_dir, "scene_logs", effective_colmap_dir)
    os.makedirs(log_dir, exist_ok=True)

    # Wandb: do NOT init in the parent — nerfbaselines' WandbLogger does its
    # own wandb.init() in the train subprocess. Two processes can't be
    # attached to the same run simultaneously, so attempting to resume from
    # the child while the parent still holds the run hangs for 90s and then
    # fails. Instead, just set WANDB_PROJECT and WANDB_NAME via env so the
    # child creates a run with the right project + suffixed name. Side
    # effect: parent-side per-step timing only lands in scene_logs/summary.txt,
    # not wandb (which is fine — gsplat training is the meaningful payload).
    wandb_project = cfg['params'].get('wandb_project_name')
    if wandb_project:
        os.environ["WANDB_PROJECT"] = wandb_project
    # Pre-load the API key so the child doesn't drop into interactive auth
    # in tmux subshells where the parent shell's WANDB_API_KEY didn't propagate.
    wandb_logging._ensure_wandb_api_key()
    from datetime import datetime as _dt
    os.environ["WANDB_NAME"] = _dt.now().strftime("%Y-%m-%d_%H%M") + "_scene_gsplat"
    print(f"[wandb] project={wandb_project or '(auto)'} name={os.environ['WANDB_NAME']}")

    # Timing summary state
    step_records = []
    summary_path = os.path.join(log_dir, "summary.txt")

    def run_step(step_name, cmd, log_file, **kwargs):
        """Wrapper around run_command that records timing and writes summary.txt."""
        t0 = time.time()
        status = "OK"
        try:
            run_command(cmd, log_file=log_file, **kwargs)
        except SystemExit:
            status = "FAILED"
            raise
        finally:
            elapsed = time.time() - t0
            step_records.append({
                "step": step_name,
                "cmd": cmd,
                "log": log_file,
                "duration": elapsed,
                "status": status,
            })
            _write_summary(summary_path, step_records)

    # Dump the fully-merged config into the per-experiment log dir for reproducibility
    import yaml as _yaml
    dumped_cfg_path = os.path.join(log_dir, "run_config.yaml")
    with open(dumped_cfg_path, "w") as f:
        _yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
    print(f"Merged config written to: {dumped_cfg_path}")

    # Ensure run_segmentation.py was run first
    if "gsplat" not in skip:
        assert os.path.isdir(scene_masks_path) and any(os.scandir(scene_masks_path)), (
            f"scene_masks not found at {scene_masks_path}. "
            f"Run run_segmentation.py first to generate it."
        )

    # -------------------------------------------------------------------------
    # Task 2: COLMAP / Epic Fields Demo
    # -------------------------------------------------------------------------
    colmap_model_path = os.path.join(colmap_out_path, "colmap")
    if 'colmap' not in skip and os.path.isdir(colmap_model_path) and any(os.scandir(colmap_model_path)):
        print(f"Skipping COLMAP: model already exists at {colmap_model_path}")
    elif 'colmap' not in skip:
        # COLMAP feature_extractor reads masks from <colmap_out_path>/masks/
        # using its <image_filename>.png convention (e.g. for image
        # "000000.png" it reads "<masks_dir>/000000.png.png"). Our segmentation
        # pipeline writes the inverted scene mask at <scene_masks>/000000.png.
        # Synthesize the COLMAP-shaped masks/ dir as a symlink view of the
        # canonical scene_masks/ to bridge the two conventions. Do this for
        # both the segmentation-side scene_masks_path AND the COLMAP-side
        # masks dir, since with homo_overlap suffix they diverge.
        if os.path.isdir(scene_masks_path) and any(os.scandir(scene_masks_path)):
            colmap_masks_dir = os.path.join(colmap_out_path, "masks")
            os.makedirs(colmap_masks_dir, exist_ok=True)
            existing = set(os.listdir(colmap_masks_dir))
            n_added = 0
            for fname in os.listdir(scene_masks_path):
                if not fname.endswith(".png"):
                    continue
                link_name = fname + ".png"  # "000000.png" -> "000000.png.png"
                if link_name in existing:
                    continue
                src = os.path.abspath(os.path.join(scene_masks_path, fname))
                dst = os.path.join(colmap_masks_dir, link_name)
                try:
                    os.symlink(src, dst)
                    n_added += 1
                except FileExistsError:
                    pass
            print(f"[masks] {colmap_masks_dir}: {len(os.listdir(colmap_masks_dir))} "
                  f"symlinks (+{n_added} new) → {scene_masks_path}")
        else:
            print(f"[masks] WARNING: scene_masks_path missing/empty at "
                  f"{scene_masks_path}; COLMAP will run without masks "
                  f"(every frame will MASK_ERROR and be skipped)")

        # Optional center-crop: produces merged_cropped.mp4 used in place of merged.mp4
        if center_crop_colmap:
            crop_script = os.path.join(os.path.dirname(__file__), "center_crop_video.py")
            run_step(
                "center_crop",
                f"python3 {crop_script} "
                f"--input {input_dir}/merged.mp4 "
                f"--output {colmap_video}",
                log_file=os.path.join(log_dir, "04a_center_crop.log"),
                env_name=env_cfg['colmap_env'],
                work_dir=input_dir,
                cuda_visible=env_cfg['cuda_devices']
            )

        demo_script_path = os.path.join(epic_code_dir, "demo", "demo.py")
        opt_cam  = cfg['params'].get('opt_cam', False)
        parallel = cfg['params'].get('parallel', False)
        longside = cfg['params'].get('longside', None) or get_video_longside(colmap_video)
        print(f"Video long side: {longside}px")
        colmap_cmd = (
            f"python3 {demo_script_path} "
            f"--video_path {colmap_video} "
            f"--out_dir {colmap_out_path} "
            f"--start_end_frames {global_frames_json} "
            f"--longside {longside} "
            f"--shared_frames_dir {shared_frames_dir}"
        )
        if nav_demo is not None:
            nav_demo_str = ' '.join(nav_demo) if isinstance(nav_demo, list) else nav_demo
            colmap_cmd += f" --nav_demo {nav_demo_str}"
        if skip_demos:
            colmap_cmd += f" --skip_demos {' '.join(skip_demos)}"
        if remove_list is not None:
            colmap_cmd += f" --remove_list {remove_list}"
        # add_frames window knobs (pulled into config so they're easy to tune
        # per-dataset without touching epic-fields code)
        pre_il_lo_offset    = cfg['params'].get('pre_il_lo_offset', 150)
        pre_il_hi_offset    = cfg['params'].get('pre_il_hi_offset', 50)
        frame_step          = cfg['params'].get('frame_step', 2)
        man_frames_per_demo = cfg['params'].get('man_frames_per_demo', 4)
        max_homo_frames     = cfg['params'].get('max_homo_frames', 1200)
        colmap_cmd += (
            f" --pre_il_lo_offset {pre_il_lo_offset}"
            f" --pre_il_hi_offset {pre_il_hi_offset}"
            f" --frame_step {frame_step}"
            f" --man_frames_per_demo {man_frames_per_demo}"
            f" --max_homo_frames {max_homo_frames}"
        )
        if opt_cam:
            colmap_cmd += " --opt_cam"
        if homo_overlap is not None:
            colmap_cmd += f" --homo_overlap {homo_overlap}"
        if parallel:
            colmap_cmd += " --parallel"
        run_step(
            "scene_colmap",
            colmap_cmd,
            log_file=os.path.join(log_dir, "04_scene_colmap.log"),
            env_name=env_cfg['colmap_env'],
            work_dir=epic_code_dir,
            cuda_visible=env_cfg['cuda_devices']
        )

    # -------------------------------------------------------------------------
    # Side-by-side QA GIF: registered RGB | scene_mask | overlay → wandb
    # Runs only when both sparse/0 and scene_masks/ exist on disk (silently
    # skipped otherwise so it doesn't gate the rest of the pipeline).
    # -------------------------------------------------------------------------
    _sparse0 = os.path.join(colmap_out_path, colmap_subdir, "colmap", "sparse", "0")
    if os.path.isfile(os.path.join(_sparse0, "images.bin")) and os.path.isdir(scene_masks_path):
        _gif_out = os.path.join(log_dir, "registered_vs_mask.gif")
        run_step(
            "registered_vs_mask_gif",
            f"python3 {os.path.join(os.path.dirname(os.path.abspath(__file__)), 'utility_scripts', 'build_registered_mask_gif.py')} "
            f"--sparse_dir {_sparse0} "
            f"--images_dir {shared_frames_dir} "
            f"--masks_dir {scene_masks_path} "
            f"--out_gif {_gif_out} "
            f"--max_frames 60 --fps 6 --max_side 480",
            log_file=os.path.join(log_dir, "04b_registered_vs_mask_gif.log"),
            env_name=env_cfg['nerf_env'],
            cuda_visible=env_cfg['cuda_devices'],
        )

    # -------------------------------------------------------------------------
    # Task 3: NerfBaselines Training
    # -------------------------------------------------------------------------
    if 'gsplat' not in skip:
        method = cfg['params'].get('method', 'wild-gaussians')
        num_iterations = cfg['params'].get('num_iterations', None)
        checkpoint = cfg['params'].get('checkpoint', None)
        images_path = os.path.abspath(data_cfg.get('images_path', shared_frames_dir))
        extra_vars = {"CUDA_LAUNCH_BLOCKING": "1"}

        # Build train_list.txt / test_list.txt from skip_demos.json so frames
        # belonging to bad demos are excluded from gsplat training. nerfbaselines'
        # colmap loader auto-reads <colmap_path>/{train,test}_list.txt when
        # present (datasets/colmap.py:413). Opt-out with `params.filter_skip_demos: false`.
        if cfg['params'].get('filter_skip_demos', True):
            _excl = cfg['params'].get('exclude_frames', None)
            if isinstance(_excl, str) and os.path.isfile(_excl):
                with open(_excl) as _f:
                    _excl = [ln.strip() for ln in _f if ln.strip()]
            _write_filtered_split_lists(
                input_dir=input_dir,
                colmap_path=os.path.join(colmap_out_path, colmap_subdir),
                global_frames_json=global_frames_json,
                test_holdout_every_n=int(cfg['params'].get('test_holdout_every_n', 8)),
                exclude_frames=_excl,
            )
        # WANDB_PROJECT and WANDB_NAME are already in os.environ (set above);
        # run_command's `env = os.environ.copy()` carries them to the child.
        data_arg = (
            f"{colmap_out_path}/{colmap_subdir}"
            f"#images_path={images_path}"
            f"&sampling_masks_path={scene_masks_path}"
        )
        # Dual-log to wandb + tensorboard. nerfbaselines' WandbLogger calls
        # wandb.init() which picks up WANDB_RUN_ID/WANDB_PROJECT/WANDB_RESUME
        # from env (we exported these above) and joins our parent run, so
        # render previews end up alongside the COLMAP timing entries.
        train_cmd = (
            f"nerfbaselines train "
            f"--method {method} "
            f"--data '{data_arg}' "
            f"--output {gsplat_output_dir} "
            f"--logger wandb,tensorboard "
            f"--save-iters 5000::5000"
        )
        # Backend selection. Defaults to "python": nerfbaselines runs the method in
        # the current (nerf_env) interpreter instead of building its own conda backend
        # env, which fails on hosts where the wild-gaussians CUDA-11.8 ext build won't
        # compile. The nerf_env must have the method package + its CUDA extensions.
        # Set params.nerfbaselines_backend to "conda"/"docker" (or null) to opt out.
        nb_backend = cfg['params'].get('nerfbaselines_backend', 'python')
        if nb_backend:
            train_cmd += f" --backend {nb_backend}"
        if num_iterations is not None:
            train_cmd += f" --set iterations={num_iterations}"
        if checkpoint is not None:
            train_cmd += f" --checkpoint {checkpoint}"
        run_step(
            "nerfbaselines_train",
            train_cmd,
            log_file=os.path.join(log_dir, "05_nerfbaselines_train.log"),
            env_name=env_cfg['nerf_env'],
            work_dir=input_dir,
            cuda_visible=env_cfg['cuda_devices'],
            extra_env_vars=extra_vars
        )

    # -------------------------------------------------------------------------
    # Task 4: Frame Interpolation
    # -------------------------------------------------------------------------
    if 'interpolation' not in skip:
        extra_vars = {"CUDA_LAUNCH_BLOCKING": "1"}
        interpolation_cmd = (
            f"python3 /data-local/arnavb21/object-gsplat/interpolate_frames_with_outlier_detection.py "
            f"--data_dir {colmap_out_path}/{colmap_subdir} "
            f"--il_start_end_frames_path {global_frames_json} "
            f"--out_npz {colmap_out_path}/scene_poses_interpolated.npz "
            f"--interpolate_to_end --perc 95 "
            f"--interpolate_back 5"
        )
        run_step(
            "interpolation",
            interpolation_cmd,
            log_file=os.path.join(log_dir, "06_interpolation.log"),
            env_name=env_cfg['nerf_env'],
            work_dir=input_dir,
            cuda_visible=env_cfg['cuda_devices'],
            extra_env_vars=extra_vars
        )


if __name__ == "__main__":
    main()
