#!/usr/bin/env python3
"""Grid search with fixed nav demo. Variant of grid_search_goodness_no_ba.py.

- Fixed nav demo (e.g. demo_79) included in every subset.
- Man seed = single demo (e.g. demo_0).
- 4 disjoint models, K-greedy growth, 400-frame budget.

Uses a separate shared filter that includes the nav demo. Each per-subset
VGGT call adds the nav demo to demo_names_json so its frames are used.
"""
import argparse, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path("/home/ec2-user/pipeline_scratch/remote_control_v4_merged/output")
ALL_DEMOS = [f"demo_{i}" for i in range(24)]  # default view1 pool; overridden in main() from FRAME_COUNTS keys
PIPELINE_DIR = Path("/home/ec2-user/pipeline-momasplat")
GPUS = [1, 2, 3]  # avoid GPU 0 (bbox_editor / BA queue)
BA_GPU = "0"


def make_run_assets(subset_man, nav_demo, run_id, gpu, shared_dir, iou, stride, colmap_path):
    suffix = f"_gridnav_{run_id}"
    dst = ROOT / f"filtered_obj_0{suffix}_all_{iou}"
    if not (dst / "images").exists():
        (dst / "images").mkdir(parents=True, exist_ok=True)
        (dst / "images_cropped").mkdir(parents=True, exist_ok=True)
        for f in (shared_dir / "images").iterdir():
            tgt = dst / "images" / f.name
            if not tgt.exists(): os.link(f, tgt)
        for f in (shared_dir / "images_cropped").iterdir():
            tgt = dst / "images_cropped" / f.name
            if not tgt.exists(): os.link(f, tgt)
    # demo_names_vggt = man demos + nav
    demo_names = sorted(set(subset_man + [nav_demo]))
    json.dump(demo_names, open(ROOT / f"vggt_demo_names_gridnav_{run_id}.json", "w"))
    cfg = ROOT / f"configs/obj_config_gridnav_{run_id}.yaml"
    cfg.write_text(f"""base: base_obj_config.yaml
paths:
  root_dir: {ROOT}
  metadata_json: metadata.json
  colmap_path: {colmap_path}
  il_frames_subdir: il_frames_padded
  intrinsics_json: intrinsics.json
params:
  object_index: 0
  iou_threshold: {iou}
  skip: filter sim3 gsplat
  use_ba: false
  suffix: {suffix}
  center_crop: true
  max_reproj_error: 50
  demo_names_vggt: vggt_demo_names_gridnav_{run_id}.json
  global_json: global_start_end_frames.json
  nav_demo: []
  wandb_project: remote_control_obj_gsplat_grid
  vggt_max_frames: 9999
  post_filter_stride: {stride}
  abs_conf_thresh: 1.1
  filter_pose_outliers: true
env:
  cuda_devices: '{gpu}'
""")
    return cfg, dst


def run_one(cfg, dst):
    g_path = dst / "goodness.json"
    if g_path.exists():
        return cfg, dst, True, json.load(open(g_path))
    log = dst / "run.log"
    try:
        with open(log, "w") as f:
            subprocess.run(
                ["python", "run_object_gsplat.py", "--config", str(cfg)],
                cwd=PIPELINE_DIR, stdout=f, stderr=subprocess.STDOUT,
                check=False, timeout=900,
            )
    except subprocess.TimeoutExpired:
        return cfg, dst, False, None
    if g_path.exists():
        return cfg, dst, True, json.load(open(g_path))
    return cfg, dst, False, None


def launch_ba_run(model_idx, subset_man, nav_demo, shared_dir, iou=0.94, stride=1, colmap_path='scene_colmap_homo0.96_with_last_man', viewpoint='', reflast=False):
    run_id = f"model{model_idx}_ba"
    # Include viewpoint in suffix to avoid collisions when running per-viewpoint K-searches sequentially
    vp = f"_{viewpoint}" if viewpoint else ""
    tag = "_reflast" if reflast else ""
    suffix = f"_gridnav{vp}_{run_id}{tag}"
    dst = ROOT / f"filtered_obj_0{suffix}_all_{iou}"
    # Compute per-demo global frame ranges so we can restrict hardlinks to K-grown demos when reflast is on
    global_se = json.load(open(ROOT / "global_start_end_frames.json"))
    kept_demos = set(subset_man + [nav_demo])
    def name_in_kept(fname):
        n = int(fname.split('.')[0])
        for d in kept_demos:
            v = global_se.get(d)
            if not v: continue
            if d == nav_demo:
                if n >= 25500: return True  # nav frames live in the high range
                continue
            s = min(v[0], v[2]); e = max(v[1], v[3])
            if s <= n <= e: return True
        return False
    if not (dst / "images").exists():
        (dst / "images").mkdir(parents=True, exist_ok=True)
        (dst / "images_cropped").mkdir(parents=True, exist_ok=True)
        for f in (shared_dir / "images").iterdir():
            if reflast and not name_in_kept(f.name): continue
            tgt = dst / "images" / f.name
            if not tgt.exists(): os.link(f, tgt)
        for f in (shared_dir / "images_cropped").iterdir():
            if reflast and not name_in_kept(f.name): continue
            tgt = dst / "images_cropped" / f.name
            if not tgt.exists(): os.link(f, tgt)
    demo_names = sorted(set(subset_man + [nav_demo]))
    json.dump(demo_names, open(ROOT / f"vggt_demo_names_gridnav{vp}_{run_id}{tag}.json", "w"))
    cfg = ROOT / f"configs/obj_config_gridnav{vp}_{run_id}{tag}.yaml"
    # If reflast, pick highest nav-frame number in the dst
    ref_line = ""
    if reflast:
        nav_frames = [int(f.name.split('.')[0]) for f in (dst / "images").iterdir() if int(f.name.split('.')[0]) >= 25500]
        if nav_frames:
            ref_line = f"  reference_frame_idx: {max(nav_frames)}\n"
    cfg.write_text(f"""base: base_obj_config.yaml
paths:
  root_dir: {ROOT}
  metadata_json: metadata.json
  colmap_path: {colmap_path}
  il_frames_subdir: il_frames_padded
  intrinsics_json: intrinsics.json
params:
  object_index: 0
  iou_threshold: {iou}
  skip: filter
  use_ba: true
  suffix: {suffix}
  center_crop: true
  max_reproj_error: 50
  max_steps: 60000
  demo_names_vggt: vggt_demo_names_gridnav{vp}_{run_id}{tag}.json
  global_json: global_start_end_frames.json
  nav_demo: ['{nav_demo}']
  wandb_project: remote_control_v4_obj_gsplat_trained
  vggt_max_frames: 9999
  post_filter_stride: {stride}
  abs_conf_thresh: 1.02
  filter_pose_outliers: true
{ref_line}env:
  cuda_devices: '{BA_GPU}'
""")
    sess = f"gridnav_model{model_idx}_ba"
    subprocess.run(["tmux", "kill-session", "-t", sess], check=False)
    subprocess.run(["tmux", "new-session", "-d", "-s", sess])
    cmd = (f"source ~/.bashrc && conda activate gsplat_wg && "
           f"export WANDB_DIR=/tmp/wandb_{sess} && mkdir -p $WANDB_DIR && "
           f"python run_object_gsplat.py --config {cfg} ; "
           f"echo '--- BA gridnav model{model_idx} finished (exit '$?')'; exec bash")
    subprocess.run(["tmux", "send-keys", "-t", sess, cmd, "Enter"])
    print(f"  >> launched BA for gridnav model {model_idx} on GPU {BA_GPU} (session {sess})")


def run_round(model_idx, step_idx, current_man, nav_demo, candidates, shared_dir, iou, stride, colmap_path, run_prefix=""):
    jobs = []
    for i, c in enumerate(candidates):
        man = current_man + [c]
        run_id = f"{run_prefix}m{model_idx}_s{step_idx}_{c}" if run_prefix else f"m{model_idx}_s{step_idx}_{c}"
        cfg, dst = make_run_assets(man, nav_demo, run_id, GPUS[i % len(GPUS)], shared_dir, iou, stride, colmap_path)
        jobs.append((c, cfg, dst))
    results = {}
    with ThreadPoolExecutor(max_workers=len(GPUS)) as ex:
        future_to_c = {ex.submit(run_one, j[1], j[2]): j[0] for j in jobs}
        for fut in as_completed(future_to_c):
            c = future_to_c[fut]
            _, _, ok, g = fut.result()
            results[c] = (ok, g)
            sys.stdout.write(
                f"  [m{model_idx}.s{step_idx}] {c}: " +
                (f"ok pct={g['pct_above_1_1']:.4f} n={g['n_above_1_1']:,}"
                 if ok else "FAILED") + "\n")
            sys.stdout.flush()
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", nargs="+", default=["demo_0"],
                   help="Man seed demos shared across all models (legacy; ignored if --per-model-seeds given).")
    p.add_argument("--per-model-seeds", nargs="+", default=None,
                   help="One seed demo per model (e.g. --per-model-seeds demo_45 demo_28 demo_46 demo_38). "
                        "Length determines number of models; overrides --seed and --num-models.")
    p.add_argument("--nav-demo", required=True, help="Nav demo fixed across all runs.")
    p.add_argument("--shared-filter", required=True,
                   help="Path to shared filter dir already produced with this nav demo.")
    p.add_argument("--frame-counts", required=True,
                   help="Path to per-demo man frame count JSON (in the shared filter).")
    p.add_argument("--nav-frame-count", type=int, required=True,
                   help="Estimated nav frame count contribution (filter output).")
    p.add_argument("--num-models", type=int, default=4)
    p.add_argument("--max-per-model", type=int, default=4,
                   help="Max man demos to add per model.")
    p.add_argument("--budget", type=int, default=400)
    p.add_argument("--min-pct", type=float, default=0.8)
    p.add_argument("--history", default=str(ROOT / "grid_search_history_nav.json"))
    p.add_argument("--iou-threshold", type=float, default=0.94)
    p.add_argument("--post-filter-stride", type=int, default=1)
    p.add_argument("--colmap-path", default="scene_colmap_homo0.96_with_last_man")
    p.add_argument("--viewpoint", default="", help="Label included in BA output suffix (e.g. 'view2') to avoid cross-viewpoint dir collisions.")
    p.add_argument("--run-prefix", default="", help="Prefix added to per-subset run_ids to bypass cached dirs from prior sweeps.")
    p.add_argument("--reflast", action="store_true", help="Enable reflast: restrict BA dir to K-grown demos only and set reference_frame_idx to highest nav frame.")
    args = p.parse_args()
    HISTORY = Path(args.history)
    FRAME_COUNTS = json.load(open(args.frame_counts))
    shared = Path(args.shared_filter)
    # Derive candidate pool from frame_counts keys so we can run on view2/view3 without editing source
    global ALL_DEMOS
    ALL_DEMOS = sorted(FRAME_COUNTS.keys(), key=lambda d: int(d.split('_')[1]))

    # Per-model seeds (one distinct seed per model) overrides shared --seed.
    if args.per_model_seeds:
        per_model_seeds = [[s] for s in args.per_model_seeds]
        num_models = len(per_model_seeds)
        print(f"per-model seeds: {args.per_model_seeds}  (num_models={num_models})")
    else:
        per_model_seeds = [sorted(args.seed)] * args.num_models
        num_models = args.num_models
        print(f"shared seed across all {num_models} models: {sorted(args.seed)}")

    history = []
    if HISTORY.exists():
        history = json.load(open(HISTORY))
    used = set()
    for h in history:
        for d in h.get("added", []):
            used.add(d)
        # Also reserve prior models' seed demos so they can't be ADDED in new models
        # (matches the per-model in-loop logic). Seed reuse across models still works
        # because --per-model-seeds bypasses `used` at the per-model seed selection.
        for d in h.get("seed_man", []):
            used.add(d)
    start_model = len(history)
    # When --per-model-seeds is given, seeds index from 0 = first new model (offset by start_model).
    # When --seed (shared) is given, every model uses the same seed regardless of offset.
    for m in range(start_model, start_model + num_models):
        seed_idx = m - start_model if args.per_model_seeds else m
        # Guard: in shared-seed mode, m may now exceed args.num_models — clamp.
        if seed_idx >= len(per_model_seeds):
            seed_idx = len(per_model_seeds) - 1
        seed = per_model_seeds[seed_idx]
        seed_frames = sum(FRAME_COUNTS[d] for d in seed) + args.nav_frame_count
        print(f"\n### model {m} seed={seed} seed_frames={seed_frames}/{args.budget} ###")
        if seed_frames > args.budget:
            print(f"!! model {m} seed already over budget; skipping")
            continue
        added, cur_man = [], seed_frames
        for s in range(args.max_per_model):
            cands = [d for d in ALL_DEMOS
                     if d not in seed and d not in used and d not in added
                     and d != args.nav_demo
                     and FRAME_COUNTS[d] > 0
                     and cur_man + FRAME_COUNTS[d] <= args.budget]
            if not cands:
                print(f"!! model {m} step {s}: no feasible (cur={cur_man})")
                break
            print(f"\n=== model {m} step {s} (man={seed+added}, frames={cur_man}, {len(cands)} feasible) ===")
            results = run_round(m, s, seed + added, args.nav_demo, cands, shared,
                                args.iou_threshold, args.post_filter_stride, args.colmap_path,
                                run_prefix=args.run_prefix)
            best_c, best_score = None, -1.0
            for c, (ok, g) in results.items():
                if ok and g.get("pct_above_1_1", -1) > best_score:
                    best_score, best_c = g["pct_above_1_1"], c
            if best_c is None:
                print(f"!! model {m} step {s}: no successful runs")
                break
            if best_score < args.min_pct:
                print(f"!! model {m} step {s}: best {best_c} pct={best_score:.4f} < min; stop")
                break
            added.append(best_c)
            cur_man += FRAME_COUNTS[best_c]
            print(f"=== m{m}.s{s} best={best_c} pct={best_score:.4f} man={seed+added} frames={cur_man} ===")
        used |= set(added)
        # Each model's full subset (seed + added) is reserved so later models
        # can't ADD these demos. Seed reuse across models is still allowed via
        # --per-model-seeds (seeds bypass the `used` check at K-greedy start).
        used |= set(seed)
        history.append({"model": m, "seed_man": seed, "nav": args.nav_demo,
                        "added": added, "frames": cur_man})
        json.dump(history, open(HISTORY, "w"), indent=2)
        print(f"\n*** Model {m} final: man={sorted(seed+added)} nav={args.nav_demo} ({cur_man}f) ***")
        launch_ba_run(m, sorted(seed + added), args.nav_demo, shared,
                      args.iou_threshold, args.post_filter_stride, args.colmap_path,
                      viewpoint=args.viewpoint, reflast=args.reflast)


if __name__ == "__main__":
    main()
