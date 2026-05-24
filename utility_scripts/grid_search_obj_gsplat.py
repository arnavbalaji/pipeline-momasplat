#!/usr/bin/env python3
"""
Beam-grid search over demo subsets for object-gsplat reconstruction.

Round schedule (subset size):  1 -> 3 -> 6 -> 12 -> 20
Beam width per round:          8    8    4    4     4
GPU packing:                   2/g  2/g  1/g  1/g   1/g

Each round emits N configs (one per surviving beam member), launches them in
parallel via tmux (using utility_scripts/launch_obj_gsplat_parallel.sh, which
warms the VGGT ckpt page cache), and only runs filter -> VGGT -> Sim3
(skip="gsplat") so each config completes in ~15-30 min instead of hours.

Pass criteria (per config):
  n_registered > 80  AND  point_err_mean < 4  AND  cam_err_mean < 0.5

Bad-demo blacklist:
  Round 0:  any single-demo config with n_registered < 30.
  Round 1+: demo whose mean reg across configs CONTAINING it is < 0.8 *
            mean reg across configs NOT containing it (>=2 each side).

Beam expansion (round k -> k+1):
  Take top-K passing configs from prior round, ranked
  (reg desc, cam_err asc, point_err asc). For each, grow to next-round
  size by appending highest-rank non-blacklisted demos (rank = round-0
  standalone reg) not already in the subset.

Usage:
  # Initialize state and launch round 0 (or advance to next round if current is done):
  python utility_scripts/grid_search_obj_gsplat.py advance \\
      --root-dir /data/sateesh/3D-moma/man_drawer_merged_processed \\
      --object-index 0 \\
      --view view1 \\
      --config configs/unified_config.yaml \\
      --run-suffix gridsearch_view1_v1 \\
      --gpus 0,1,2,3

  # Inspect state without launching:
  python utility_scripts/grid_search_obj_gsplat.py status \\
      --root-dir ... --run-suffix gridsearch_view1_v1

  # Final summary (after all rounds done):
  python utility_scripts/grid_search_obj_gsplat.py summary \\
      --root-dir ... --run-suffix gridsearch_view1_v1
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
GENERATOR         = REPO_ROOT / "utility_scripts" / "generate_obj_configs.py"
LAUNCHER          = REPO_ROOT / "utility_scripts" / "launch_obj_gsplat_parallel.sh"
REMOTE_DISPATCHER = REPO_ROOT / "utility_scripts" / "remote_dispatch_filtered.py"

SCHEDULE     = [3, 6, 9, 12, 15]
# Default beam widths assume 4 GPUs; auto-rescaled at init time based on --gpus.
BEAM_WIDTHS  = [4, 4, 4]


def beam_widths_for(n_gpus: int):
    """2 subsets per GPU at small sizes (rounds 0-1); 1/GPU at larger sizes to avoid VGGT OOM."""
    return [2 * n_gpus, 2 * n_gpus] + [n_gpus] * max(0, len(SCHEDULE) - 2)

PASS_REG          = 70   # legacy raw-count threshold (kept for blacklist logic).
PASS_REG_PCT      = 0.75 # registered/fed inlier-frame ratio.
PASS_PT_ERR       = 5.0
PASS_CAM_ERR      = 0.5  # reinstated in pass criterion (cam_err_mean upper bound).
PASS_GOODNESS     = 0.8  # pct_above_1_1 minimum (from goodness.json); user-set stop criterion.
BAD_REG_ROUND0    = 30
BAD_RATIO_LATER   = 0.65

# ---------------- metric parsing (compatible with summarize_sweep.py) ----------------

def parse_sim3_log(path: Path):
    """Return dict with cam_err_mean, pt_err_mean, scale (or None values).

    Parses the human-readable lines produced by estimate_sim3_from_cameras.py:
        Scale: <n>
        Mean Camera Center Error: <n>
        Median Camera Center Error: <n>
        --- Model Fidelity (N 3D point pairs) ---
        RMS: <n>  Mean: <n>  Median: <n>     # point-pair residuals
    Multiple "Final Sim(3) Alignment" sections may appear if pose-outlier
    rejection refit; we keep the LAST occurrence of each metric (final fit).
    """
    out = {"cam_err_mean": None, "pt_err_mean": None, "scale": None,
           "cam_err_median": None, "pt_err_median": None}
    if not path.exists():
        return out
    txt = path.read_text(errors="ignore")
    # Use re.findall and take the last match for each pattern (final fit).
    def _last(pat):
        ms = re.findall(pat, txt)
        if not ms:
            return None
        try:
            return float(ms[-1])
        except (TypeError, ValueError):
            return None
    out["scale"]          = _last(r"Scale:\s*([-\d\.eE+]+)")
    out["cam_err_mean"]   = _last(r"Mean Camera Center Error:\s*([-\d\.eE+]+)")
    out["cam_err_median"] = _last(r"Median Camera Center Error:\s*([-\d\.eE+]+)")
    # Point-pair residuals: line "RMS: X  Mean: Y  Median: Z" under
    # "Model Fidelity". User's threshold is on point_err_mean — use Mean.
    pt_match = re.findall(r"RMS:\s*[-\d\.eE+]+\s+Mean:\s*([-\d\.eE+]+)\s+Median:\s*([-\d\.eE+]+)", txt)
    if pt_match:
        try:
            out["pt_err_mean"]   = float(pt_match[-1][0])
            out["pt_err_median"] = float(pt_match[-1][1])
        except (TypeError, ValueError):
            pass
    return out


FASTVGGT_PY = "/home/ec2-user/miniconda3/envs/fastvggt/bin/python"


def count_registered_cameras(sparse_dir: Path):
    """Count registered cameras from a colmap sparse model.

    Falls back to invoking pycolmap from the fastvggt env via subprocess
    when this script's own interpreter doesn't have pycolmap.
    """
    if not sparse_dir.exists():
        return None
    images_bin = sparse_dir / "images.bin"
    images_txt = sparse_dir / "images.txt"
    if images_bin.exists():
        # Try in-process first (only works if caller is in fastvggt env).
        try:
            import pycolmap  # type: ignore
            recon = pycolmap.Reconstruction(str(sparse_dir))
            return len(recon.images)
        except Exception:
            pass
        # Subprocess fallback to fastvggt's python.
        if Path(FASTVGGT_PY).exists():
            try:
                code = (
                    "import pycolmap, sys; "
                    f"r = pycolmap.Reconstruction(r'{sparse_dir}'); "
                    "print(len(r.images))"
                )
                res = subprocess.run([FASTVGGT_PY, "-c", code],
                                     capture_output=True, text=True, timeout=30)
                if res.returncode == 0:
                    return int(res.stdout.strip())
            except Exception:
                pass
    if images_txt.exists():
        # Each registered image = one header line + one points2D line.
        n = 0
        with open(images_txt) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                # Header line starts with an int (image_id) followed by 8 floats + camera_id + name → 10 tokens
                if len(parts) >= 10:
                    try:
                        int(parts[0])
                        float(parts[1])
                        n += 1
                    except ValueError:
                        pass
        return n
    return None


def parse_vggt_log_registered(path: Path):
    """Fallback: scrape registered count from VGGT log."""
    if not path.exists():
        return None
    txt = path.read_text(errors="ignore")
    # Common message: "Registered N images" or "n_registered = N"
    for pat in [r"[Rr]egistered\s+(\d+)\s+image", r"n_registered\s*=\s*(\d+)"]:
        m = re.search(pat, txt)
        if m:
            return int(m.group(1))
    return None


# ---------------- state ------------------------------------------------------

def state_dir_for(root: Path, run_suffix: str) -> Path:
    return root / "grid_search_state" / run_suffix


def load_state(state_dir: Path):
    p = state_dir / "state.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def save_state(state_dir: Path, state: dict):
    state_dir.mkdir(parents=True, exist_ok=True)
    p = state_dir / "state.json"
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(p)


def init_state(view: str, run_suffix: str, beam_widths=None):
    return {
        "version": 2,
        "view": view,
        "run_suffix": run_suffix,
        "schedule": SCHEDULE,
        "beam_widths": beam_widths if beam_widths is not None else BEAM_WIDTHS,
        "round_idx": 0,        # incremental round counter
        "schedule_idx": 0,     # pointer into SCHEDULE/BEAM_WIDTHS — only advances on success
        "blacklist": [],
        "rounds": [],
    }


def _ensure_v2_state(state):
    """Backfill v2 fields on older state files so old sweeps keep working."""
    if "schedule_idx" not in state:
        # For pre-v2 state: schedule_idx == round_idx (every round advanced size).
        state["schedule_idx"] = state.get("round_idx", 0)
    return state


# ---------------- view demo enumeration --------------------------------------

def load_view_demos(root: Path, view: str, exclude: set = None):
    """Load man demos for `view`, minus skip_demos.json and any in `exclude`.

    `exclude` enables disjoint sweeps: pass the demo set that another sweep's
    winner already uses, so this sweep explores a complementary set. Used when
    a sweep saturates the VGGT 400-frame cap and we want to spawn a parallel
    grid search on the remaining demos to build complementary gsplat models.
    """
    exclude = set(exclude or [])
    md = json.loads((root / "metadata.json").read_text())
    skip = set()
    skip_path = root / "skip_demos.json"
    if skip_path.exists():
        skip = set(json.loads(skip_path.read_text()).get("skip", []))
    demos = []
    if isinstance(md.get("demos"), dict):
        for d, info in md["demos"].items():
            if not isinstance(info, dict):
                continue
            if info.get("viewpoint") != view:
                continue
            if info.get("task_type", "man") != "man":
                continue
            if d in skip:
                continue
            if d in exclude:
                continue
            demos.append(d)
    else:
        sys.exit(f"metadata.json at {root} is flat (no per-demo viewpoint info); "
                 f"grid search needs the rich format.")
    demos.sort(key=lambda x: int(x.split("_")[1]))
    return demos


# ---------------- subset planning -------------------------------------------

def round0_singles(view_demos, blacklist, n):
    """Pick n demos evenly spaced across non-blacklisted view_demos."""
    pool = [d for d in view_demos if d not in blacklist]
    if len(pool) <= n:
        return list(pool)
    idxs = [int(round(i * (len(pool) - 1) / (n - 1))) for i in range(n)]
    # de-dupe in case rounding collides
    out, seen = [], set()
    for i in idxs:
        if i in seen:
            for j in range(len(pool)):
                if j not in seen:
                    seen.add(j); out.append(pool[j]); break
        else:
            seen.add(i); out.append(pool[i])
    return out


def rank_passing(configs):
    return sorted(configs, key=lambda c: (-c["metrics"].get("reg") or 0,
                                          c["metrics"].get("cam_err_mean") or 1e9,
                                          c["metrics"].get("pt_err_mean") or 1e9))


def _plan_anchor_novel(state, view_demos, blacklist, anchors,
                       next_round, target_size, beam_width):
    """Anchor + novel-fill plan: every beam member contains the anchor demos
    (proven good) plus distinct sets of UNTESTED demos drawn evenly across the
    untested pool. Falls back to retesting demos if the untested pool is too
    small to fill a unique subset per beam member."""
    tested = set()
    for r in state["rounds"]:
        for c in r["configs"]:
            tested.update(c["demos"])

    anchor_set = set(anchors)
    if len(anchor_set) > target_size:
        anchor_set = set(list(anchor_set)[:target_size])
        anchors = list(anchor_set)

    n_var = target_size - len(anchor_set)
    novel_pool = sorted(
        [d for d in view_demos
         if d not in tested and d not in blacklist and d not in anchor_set],
        key=lambda d: int(d.split("_")[1]),
    )
    # If novel pool is too thin, top up with tested demos (excluding anchors
    # and blacklist) ranked by how often they appeared in passing subsets.
    from collections import Counter
    pass_counts = Counter()
    for r in state["rounds"]:
        for c in r["configs"]:
            if c.get("passed"):
                pass_counts.update(c["demos"])
    fallback_pool = sorted(
        [d for d in view_demos
         if d in tested and d not in blacklist and d not in anchor_set],
        key=lambda d: (-pass_counts.get(d, 0), int(d.split("_")[1])),
    )

    print(f"[plan] round {next_round} anchor strategy:  anchors={anchors}  "
          f"n_var={n_var}  |novel_pool|={len(novel_pool)}  |fallback|={len(fallback_pool)}")

    new_subsets = []
    seen = set()
    for seed_idx in range(beam_width):
        # Each beam member gets a contiguous, non-overlapping slice of the
        # novel pool starting at offset (seed_idx * n_var) — so members claim
        # different demos. Wraps around if the pool is short.
        if novel_pool:
            offset = (seed_idx * n_var) % len(novel_pool)
            rotated = novel_pool[offset:] + novel_pool[:offset]
        else:
            rotated = []
        chosen = rotated[:n_var]
        # Top up from fallback if we ran out of novel demos.
        if len(chosen) < n_var:
            existing_set = set(chosen) | anchor_set
            chosen += [d for d in fallback_pool if d not in existing_set][: n_var - len(chosen)]

        # Slide-replace if duplicate of an earlier seed's subset.
        cand_extra = [d for d in (rotated[n_var:] + fallback_pool)
                      if d not in set(chosen) and d not in anchor_set]
        i = 0
        while frozenset(list(anchor_set) + chosen) in seen and i < len(cand_extra):
            chosen = chosen[:-1] + [cand_extra[i]]
            i += 1

        new_demos = sorted(list(anchor_set) + chosen, key=lambda d: int(d.split("_")[1]))
        if frozenset(new_demos) in seen:
            print(f"[plan] WARN: seed {seed_idx} couldn't produce a novel subset; skipping.")
            continue
        seen.add(frozenset(new_demos))
        ids = [int(d.split("_")[1]) for d in new_demos]
        head = "_".join(str(i) for i in ids[:2])
        tail = ids[-1]
        tag = f"r{next_round}_n{target_size}_d{head}_to_{tail}_s{seed_idx}"
        tag = re.sub(r"[^a-zA-Z0-9_]", "_", tag)[:60]
        new_subsets.append({
            "demos": new_demos,
            "tag": tag,
            "parent_name": f"anchors={','.join(anchors)}",
        })
    return new_subsets


def derive_anchors(state, blacklist):
    """Demos that appear in >= half of the most recent finalized round's
    passing subsets. Round 0's "passing" set is empty (no singletons reach
    reg>=70), so anchors only emerge after round 1. CLI override supported via
    state['anchors_override']."""
    if state.get("anchors_override"):
        return [d for d in state["anchors_override"] if d not in blacklist]
    if not state["rounds"]:
        return []
    # Walk back to the most recent finalized round with passers.
    for r in reversed(state["rounds"]):
        if not r.get("finalized"):
            continue
        passers = [c for c in r["configs"] if c.get("passed")]
        if not passers:
            continue
        from collections import Counter
        counts = Counter()
        for c in passers:
            counts.update(c["demos"])
        thresh = max(1, len(passers) // 2)
        anchors = [d for d, n in counts.items() if n >= thresh and d not in blacklist]
        anchors.sort(key=lambda d: (-counts[d], int(d.split("_")[1])))
        return anchors
    return []


def plan_round(state, view_demos):
    next_round = state["round_idx"]
    sched_idx  = state.get("schedule_idx", state["round_idx"])
    target_size = SCHEDULE[sched_idx]
    beam_widths = state.get("beam_widths") or BEAM_WIDTHS
    beam_width  = beam_widths[sched_idx]
    blacklist   = set(state["blacklist"])

    # Round 0: SCHEDULE no longer includes size 1, so round 0's smallest size
    # is 3. If `--anchors` is set, defer to the anchor+novel path below.
    # Otherwise, sample `target_size` subsets via phase-offset across view_demos
    # for diversity across the beam.
    if next_round == 0 and state.get("anchors_override"):
        # Round 0 with explicit anchors: build subsets = anchors + (size - len(anchors)) novel
        anchors_list = sorted(state["anchors_override"], key=lambda d: int(d.split("_")[1]))
        anchor_set = set(anchors_list)
        pool = [d for d in view_demos if d not in anchor_set and d not in blacklist]
        n_novel = max(0, target_size - len(anchors_list))
        subsets, seen = [], set()
        for i in range(beam_width):
            if n_novel > 0 and n_novel > len(pool):
                break
            if n_novel == 0:
                novel = []
            else:
                offset = (i * max(1, n_novel)) % max(1, len(pool))
                rotated = pool[offset:] + pool[:offset]
                novel = rotated[:n_novel]
            chosen = sorted(anchors_list + novel, key=lambda d: int(d.split("_")[1]))
            if frozenset(chosen) in seen:
                continue
            seen.add(frozenset(chosen))
            ids = [int(d.split("_")[1]) for d in chosen]
            head = "_".join(str(x) for x in ids[:2])
            tail = ids[-1]
            tag = f"r0_n{target_size}_a{anchors_list[0].split('_')[1]}_d{head}_to_{tail}_s{i}"
            tag = re.sub(r"[^a-zA-Z0-9_]", "_", tag)[:60]
            subsets.append({"demos": chosen, "tag": tag, "parent_name": None})
        return subsets

    if next_round == 0 and not state.get("anchors_override"):
        pool = [d for d in view_demos if d not in blacklist]
        if len(pool) < target_size:
            print(f"[plan] WARN: only {len(pool)} demos available for size {target_size}.")
        subsets, seen = [], set()
        for i in range(beam_width):
            if not pool:
                break
            offset = (i * max(1, target_size // 2)) % len(pool)
            rotated = pool[offset:] + pool[:offset]
            chosen = sorted(rotated[:target_size], key=lambda d: int(d.split("_")[1]))
            if frozenset(chosen) in seen:
                continue
            seen.add(frozenset(chosen))
            ids = [int(d.split("_")[1]) for d in chosen]
            head = "_".join(str(x) for x in ids[:2])
            tail = ids[-1]
            tag = f"r0_n{target_size}_d{head}_to_{tail}_s{i}"
            tag = re.sub(r"[^a-zA-Z0-9_]", "_", tag)[:60]
            subsets.append({"demos": chosen, "tag": tag, "parent_name": None})
        return subsets

    # Round 2+ anchor strategy: keep the demos that consistently passed prior
    # round, and fill the remaining slots with *untested* demos for diversity.
    # Round 1 falls back to the greedy seed-expansion path below since round 0
    # has no passers and no anchors emerge.
    anchors = derive_anchors(state, blacklist)
    if sched_idx >= 2 and anchors:
        return _plan_anchor_novel(state, view_demos, blacklist, anchors,
                                  next_round, target_size, beam_width)

    # Build round-0 standalone reg map for ranking demos individually.
    standalone_reg = {}
    if state["rounds"]:
        for c in state["rounds"][0]["configs"]:
            if len(c["demos"]) == 1:
                standalone_reg[c["demos"][0]] = c["metrics"].get("reg") or 0

    prior = state["rounds"][next_round - 1]["configs"]
    completed = [c for c in prior if c.get("status") == "completed"]
    passing = [c for c in completed if c.get("passed")]
    if not passing:
        print(f"[plan] WARN: no configs passed round {next_round - 1}; "
              f"falling back to top {beam_width} by reg.")
        passing = sorted(completed,
                         key=lambda c: -(c["metrics"].get("reg") or 0))
    seeds = rank_passing(passing)[:beam_width]

    # Strip blacklisted demos from every seed before they propagate into new
    # subsets. Demos can land on the blacklist AFTER the round that produced
    # the seed, so prior-round configs may carry blacklisted members; without
    # this, the expansion path would re-test them indefinitely.
    cleaned_seeds = []
    for s in seeds:
        kept = [d for d in s["demos"] if d not in blacklist]
        if kept:
            cleaned_seeds.append({**s, "demos": kept})
    if len(cleaned_seeds) < len(seeds):
        print(f"[plan] blacklist filter: {len(seeds) - len(cleaned_seeds)} seed(s) "
              f"dropped, others stripped of blacklisted demos")
    seeds = cleaned_seeds

    # If prior round had no passers AND seeds are already at target_size, the
    # variant loop below would just regenerate identical subsets. Trim each
    # seed down to its single best-by-standalone-reg demo so n_to_add>=1 and
    # variants can fill the remaining slots from novel/reuse pools differently.
    if passing and not any(c.get("passed") for c in passing) and seeds:
        # Build standalone_reg lookup once.
        _sr = {}
        for c in state["rounds"][0]["configs"]:
            if len(c["demos"]) == 1:
                _sr[c["demos"][0]] = c["metrics"].get("reg") or 0
        trimmed_seeds = []
        seen_anchors = set()
        for s in seeds:
            # Pick this seed's best UNUSED, non-blacklisted demo by
            # standalone_reg, falling back to next-best if the top one is
            # already an anchor for another seed.
            ranked = sorted(
                [d for d in s["demos"] if d not in blacklist],
                key=lambda d: (-_sr.get(d, -1), int(d.split("_")[1])),
            )
            best = next((d for d in ranked if d not in seen_anchors), None)
            if best is None:
                continue
            seen_anchors.add(best)
            trimmed_seeds.append({"demos": [best], "name": s.get("name")})
        if trimmed_seeds and target_size > 1:
            print(f"[plan] zero-passers fallback: trimmed {len(seeds)} seeds to "
                  f"{len(trimmed_seeds)} singleton anchors {[s['demos'][0] for s in trimmed_seeds]}")
            seeds = trimmed_seeds

    # Demos we've already touched in any prior round — used to split pool into
    # "reuse" (proven contributors) and "novel" (unexplored) buckets so each
    # round injects diversity instead of converging on the round-0 winners.
    tested = set()
    for r in state["rounds"]:
        for c in r["configs"]:
            tested.update(c["demos"])

    # Available demo pool minus blacklist; we'll split it below.
    pool_all = [d for d in view_demos if d not in blacklist]
    # Reuse pool: tested demos sorted by standalone reg (best first).
    reuse_pool = sorted(
        [d for d in pool_all if d in tested],
        key=lambda d: (-standalone_reg.get(d, -1), int(d.split("_")[1])),
    )
    # Novel pool: untested demos in numeric order (we phase-offset per seed).
    novel_pool = sorted(
        [d for d in pool_all if d not in tested],
        key=lambda d: int(d.split("_")[1]),
    )

    new_subsets = []
    seen = set()  # frozensets of subset demos to dedupe across seeds
    n_seeds_total = max(1, len(seeds))
    # When seeds < beam_width, generate multiple fill variants per seed so we
    # use the full beam budget instead of leaving slots empty.
    variants_per_seed = max(1, -(-beam_width // n_seeds_total))  # ceil div
    n_slots = max(1, variants_per_seed * n_seeds_total)
    for variant in range(variants_per_seed):
        if len(new_subsets) >= beam_width:
            break
        for seed_idx, seed in enumerate(seeds):
            if len(new_subsets) >= beam_width:
                break
            slot_idx = variant * n_seeds_total + seed_idx
            existing = list(seed["demos"])
            existing_set = set(existing)
            n_to_add = target_size - len(existing)
            if n_to_add <= 0:
                new_demos = sorted(existing[:target_size], key=lambda d: int(d.split("_")[1]))
            else:
                # Diversity-aware fill: reserve ~half the new slots for *novel*
                # (untested) demos so every round injects unexplored material.
                # Each (seed, variant) gets a different phase offset into the
                # novel pool, so the K*V combinations collectively probe
                # different regions of demo-space.
                n_novel_target = max(1, n_to_add // 2) if novel_pool else 0
                n_novel = min(n_novel_target,
                              len([d for d in novel_pool if d not in existing_set]))
                n_reuse = n_to_add - n_novel

                reuse_cand = [d for d in reuse_pool if d not in existing_set]
                novel_cand_all = [d for d in novel_pool if d not in existing_set]
                if novel_cand_all:
                    offset = (slot_idx * max(1, len(novel_cand_all) // n_slots)) % len(novel_cand_all)
                    novel_cand = novel_cand_all[offset:] + novel_cand_all[:offset]
                else:
                    novel_cand = []
                # Rotate reuse_cand by slot_idx so every (seed, variant) pair
                # picks a different reuse demo — without this, reuse_cand[0]
                # (the highest-standalone-reg demo) ends up in nearly every
                # subset, which collapses diversity.
                if reuse_cand:
                    r_off = slot_idx % len(reuse_cand)
                    reuse_cand = reuse_cand[r_off:] + reuse_cand[:r_off]

                chosen = reuse_cand[:n_reuse] + novel_cand[:n_novel]

                # Slide-replace if the resulting set duplicates an earlier
                # subset. Try novel slots first (more diverse), then reuse.
                extra_n_idx = n_novel
                extra_r_idx = n_reuse
                while frozenset(existing + chosen) in seen:
                    progressed = False
                    if extra_n_idx < len(novel_cand):
                        novel_part = chosen[-n_novel:] if n_novel > 0 else []
                        if novel_part:
                            novel_part = novel_part[:-1] + [novel_cand[extra_n_idx]]
                            chosen = chosen[:-n_novel] + novel_part
                            extra_n_idx += 1
                            progressed = True
                    if not progressed and extra_r_idx < len(reuse_cand):
                        if n_reuse > 0:
                            reuse_part = chosen[:n_reuse]
                            reuse_part = reuse_part[:-1] + [reuse_cand[extra_r_idx]]
                            chosen = reuse_part + chosen[n_reuse:]
                            extra_r_idx += 1
                            progressed = True
                    if not progressed:
                        break
                new_demos = sorted(existing + chosen, key=lambda d: int(d.split("_")[1]))
            key = frozenset(new_demos)
            if key in seen:
                print(f"[plan] WARN: seed {seed.get('name')!r} variant {variant} produces a duplicate subset; skipping.")
                continue
            seen.add(key)
            ids = [int(d.split("_")[1]) for d in new_demos]
            head = "_".join(str(i) for i in ids[:2])
            tail = ids[-1]
            tag = f"r{next_round}_n{target_size}_d{head}_to_{tail}_s{slot_idx}"
            tag = re.sub(r"[^a-zA-Z0-9_]", "_", tag)[:60]
            new_subsets.append({
                "demos": new_demos,
                "tag": tag,
                "parent_name": seed.get("name"),
            })
    return new_subsets


# ---------------- config emission -------------------------------------------

def emit_config(root: Path, object_index: int, view: str, unified_config: Path,
                run_suffix: str, name: str, demos: list, gpu: str,
                wandb_project: str = None, skip: str = "gsplat"):
    """Invoke generate_obj_configs.py in --explicit-demos mode.

    `skip` controls the params.skip token written into the config:
      "gsplat"            — local mode: filter+VGGT+Sim3 (default)
      "vggt sim3 gsplat"  — phase 1 of remote mode: filter only
      "filter gsplat"     — phase 2 of remote mode: VGGT+Sim3 (filter pre-staged)
    """
    explicit_name = f"{view}_{name}"
    cmd = [
        sys.executable, str(GENERATOR),
        "--root-dir", str(root),
        "--object-index", str(object_index),
        "--config", str(unified_config),
        "--explicit-demos", ",".join(demos),
        "--explicit-name", explicit_name,
        "--explicit-base-view", view,
        "--run-suffix", run_suffix,
        "--cuda-devices", gpu,
        "--skip", skip,
        "--force",
    ]
    if wandb_project:
        cmd += ["--wandb-project", wandb_project]
    print(f"[gen] {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    iou_tag = "092"  # we always run a single IoU (from unified_config); read first
    cfg_data = yaml.safe_load(open(unified_config))
    iou_list = cfg_data.get("params", {}).get("iou_thresholds") or [0.92]
    iou = iou_list[0]
    iou_tag = f"{int(round(iou * 100)):03d}"
    cfg_path = (root / "configs" /
                f"obj_config_obj{object_index}_{explicit_name}_{run_suffix}_iou{iou_tag}.yaml")
    if not cfg_path.exists():
        sys.exit(f"[grid] expected config not found after generation: {cfg_path}")
    return cfg_path, iou


def expected_output_root(root: Path, object_index: int, view: str, name: str,
                         run_suffix: str, iou: float) -> Path:
    explicit_name = f"{view}_{name}"
    return root / f"filtered_obj_{object_index}_{explicit_name}_{run_suffix}_all_{iou}"


# ---------------- launching --------------------------------------------------

def launch_parallel(specs, stagger_sec: int = 5):
    """specs: list of (session, gpu, config_path)."""
    args = [str(LAUNCHER)]
    args += [f"{sess}={gpu}={cfg}" for sess, gpu, cfg in specs]
    env = os.environ.copy()
    env["STAGGER_SEC"] = str(stagger_sec)
    print(f"[launch] {len(specs)} session(s)")
    for sess, gpu, cfg in specs:
        print(f"[launch]   {sess}  GPU={gpu}  cfg={Path(cfg).name}")
    subprocess.run(args, check=True, env=env)


def gpu_packing(round_idx: int, n_configs: int, gpus: list):
    """Return list of GPUs (length n_configs) for parallel pinning."""
    # rounds 0,1: stack 2/GPU; rounds 2+: 1/GPU.
    if round_idx <= 1:
        # Cycle through gpus *2 — first n_configs entries assign 2 per GPU.
        out = []
        i = 0
        while len(out) < n_configs:
            out.append(str(gpus[i % len(gpus)]))
            i += 1
        return out
    if n_configs > len(gpus):
        sys.exit(f"[grid] round {round_idx} needs {n_configs} GPUs but only {len(gpus)} provided "
                 f"(and 1/GPU is required when subset_size >= 6).")
    return [str(gpus[i]) for i in range(n_configs)]


def gpu_packing_remote(n_configs: int, gpus: list):
    """Pack n filter-only jobs across local GPUs for the --remote phase 1.

    Filter is CPU-bound — GPUs are only nominally pinned. Distribute
    round-robin so we get even-ish CPU load per GPU's tmux session.
    """
    out = []
    i = 0
    while len(out) < n_configs:
        out.append(str(gpus[i % len(gpus)]))
        i += 1
    return out


# ---------------- remote-mode helpers ---------------------------------------

def _wait_for_local_filters(cfg_entries, root: Path, timeout_sec: int = 1800,
                            poll_sec: int = 15):
    """Block until each entry's `<output_root>/images/` exists and the local
    filter tmux session has exited. Returns True iff all completed."""
    pending = list(cfg_entries)
    deadline = time.time() + timeout_sec
    while pending and time.time() < deadline:
        still = []
        for c in pending:
            out = Path(c["output_root"])
            images = out / "images"
            session_alive = subprocess.run(
                ["tmux", "has-session", "-t", c["session"]],
                capture_output=True).returncode == 0
            # Filter output is "done" when images/ exists AND has files AND
            # the session has finished (or we see "pipeline finished" in pane).
            if images.exists() and any(images.iterdir()):
                # Tail the pane to confirm "pipeline finished" — sometimes
                # images/ appears briefly before filter completes the copy.
                pane = subprocess.run(
                    ["tmux", "capture-pane", "-t", c["session"], "-p", "-S", "-3"],
                    capture_output=True, text=True)
                done = "pipeline finished" in pane.stdout
                if done or not session_alive:
                    print(f"[grid][remote] filter complete: {c['name']}")
                    continue
            still.append(c)
        pending = still
        if pending:
            time.sleep(poll_sec)
    if pending:
        names = [c['name'] for c in pending]
        print(f"[grid][remote] WARN: filter timeout after {timeout_sec}s, pending: {names}")
        return False
    return True


def _dispatch_remote(cfg_entries, root: Path, run_suffix: str, max_concurrent: int):
    """Build pairs.json and shell out to remote_dispatch_filtered.py.
    Blocks until the dispatcher finishes (which happens after all instances
    self-terminate)."""
    state_dir = state_dir_for(root, run_suffix)
    pairs_path = state_dir / f"pairs_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json"
    pairs = [
        {"config_path": c["config_path"],
         "filtered_dir": c["output_root"],
         "output_root":  c["output_root"]}
        for c in cfg_entries
    ]
    pairs_path.write_text(json.dumps(pairs, indent=2))
    print(f"[grid][remote] pairs.json -> {pairs_path}")
    # Allow env-var override to throttle EC2 dispatch concurrency below the
    # planning beam width — useful when AWS capacity is intermittent for the
    # instance type and we want to serialize launches.
    dispatch_concurrent = int(os.environ.get("GRID_DISPATCH_CONCURRENT", max_concurrent))
    print(f"[grid][remote] dispatching {len(pairs)} configs to EC2 "
          f"(beam={max_concurrent}, dispatch_concurrent={dispatch_concurrent})...")
    cmd = [
        sys.executable, str(REMOTE_DISPATCHER),
        "--root-dir", str(root),
        "--filtered-pairs", str(pairs_path),
        "--max-concurrent", str(dispatch_concurrent),
    ]
    res = subprocess.run(cmd)
    print(f"[grid][remote] dispatcher exit code: {res.returncode}")


def _run_remote_round(state, state_dir, root, args, view_demos):
    """Execute one round in --remote mode end-to-end (blocking).

    Phase 1: emit configs with skip='vggt sim3 gsplat' and run filter locally.
    Phase 2: shell out to remote_dispatch_filtered.py to run VGGT+Sim3 on
             a fresh EC2 instance per config (max_concurrent in parallel).

    On return, the state has the new round appended + finalized.
    """
    next_round = state["round_idx"]
    sched_idx  = state["schedule_idx"]
    subsets = plan_round(state, view_demos)
    print(f"[grid][remote] Planning round {next_round} (schedule_idx={sched_idx}, "
          f"size={SCHEDULE[sched_idx]}): {len(subsets)} configs (max-concurrent={args.max_concurrent})")
    for s in subsets:
        print(f"[grid]   {s['tag']}: {s['demos']}")

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    pack = gpu_packing_remote(len(subsets), gpus)
    unified_config = Path(args.config).resolve()

    cfg_entries = []
    specs = []
    for s, gpu in zip(subsets, pack):
        cfg_path, iou = emit_config(
            root, args.object_index, state["view"], unified_config,
            args.run_suffix, s["tag"], s["demos"], gpu,
            wandb_project=args.wandb_project,
            skip="vggt sim3 gsplat",   # filter only — VGGT+Sim3 will run remotely
        )
        explicit_name = f"{state['view']}_{s['tag']}"
        out_root = expected_output_root(root, args.object_index, state["view"],
                                        s["tag"], args.run_suffix, iou)
        session = f"grid_{args.run_suffix}_{s['tag']}_filter"
        if len(session) > 60:
            session = session[:60]
        specs.append((session, gpu, str(cfg_path)))
        cfg_entries.append({
            "name": explicit_name,
            "tag": s["tag"],
            "demos": s["demos"],
            "config_path": str(cfg_path),
            "output_root": str(out_root),
            "session": session,
            "gpu": gpu,
            "parent_name": s.get("parent_name"),
            "status": "running",
            "passed": False,
            "metrics": {},
        })

    # Persist round entry before launch so a crash leaves a record
    state["rounds"].append({
        "round_idx": next_round,
        "schedule_idx": sched_idx,
        "subset_size": SCHEDULE[sched_idx],
        "beam_width": len(cfg_entries),
        "remote": True,
        "configs": cfg_entries,
        "launched_at": datetime.utcnow().isoformat(),
    })
    save_state(state_dir, state)

    # ----- Phase 1: launch filter-only locally (per-config) -----
    # NOTE: do NOT share filter output across configs in a grid round. Filter
    # IS demo-aware (--man_demos restricts to subset); sharing one config's
    # filter output to others gives them wrong frames and VGGT silently exits.
    print(f"[grid][remote] === phase 1: local filter ({len(specs)} sessions) ===")
    launch_parallel(specs, stagger_sec=args.stagger_sec)
    print(f"[grid][remote] waiting for {len(cfg_entries)} filter run(s)...")
    if not _wait_for_local_filters(cfg_entries, root):
        print(f"[grid][remote] ABORT: filter phase incomplete; not dispatching remote.")
        return False
    for c in cfg_entries:
        subprocess.run(["tmux", "kill-session", "-t", c["session"]],
                       capture_output=True)

    # ----- Phase 2: remote VGGT+Sim3 dispatch -----
    print(f"[grid][remote] === phase 2: remote VGGT+Sim3 ===")
    _dispatch_remote(cfg_entries, root, args.run_suffix, args.max_concurrent)

    # ----- Harvest -----
    cur = state["rounds"][-1]
    round_complete(cur, root)   # updates statuses + passed flag in place
    # Remote-mode follow-up: any config with no sparse_aligned/ must be a
    # dispatcher-side failure (instance terminated without ever rsyncing
    # results back). harvest_metrics doesn't see local sim3/vggt logs for
    # these so it leaves them as "running" forever, starving the seed pool
    # for the next round. Mark them "failed" explicitly.
    for c in cur["configs"]:
        if c.get("status") == "running":
            sa = Path(c["output_root"]) / "sparse_aligned"
            if not sa.exists():
                c["status"] = "failed"
                c["passed"] = False
    update_blacklist(state)
    cur["finalized"] = datetime.utcnow().isoformat()
    n_pass = sum(1 for c in cur["configs"] if c.get("passed"))
    cur_size = SCHEDULE[sched_idx]
    print(f"[grid][remote] round {next_round} complete (size={cur_size}): "
          f"{n_pass}/{len(cur['configs'])} passed; blacklist size={len(state['blacklist'])}.")
    _print_round_status(cur)

    state["round_idx"] += 1
    if n_pass >= 1:
        if state["schedule_idx"] + 1 < len(SCHEDULE):
            state["schedule_idx"] += 1
            print(f"[grid] advancing schedule_idx -> {state['schedule_idx']} "
                  f"(size {SCHEDULE[state['schedule_idx']]})")
        else:
            state["schedule_idx"] = len(SCHEDULE)
            print(f"[grid] passed at largest size ({cur_size}) — marking COMPLETE.")
    elif cur_size < 6 and state["schedule_idx"] + 1 < len(SCHEDULE):
        # Size 3 is inherently noisy (PASS_REG=70 often unreachable unless
        # cam_err is also good). Auto-advance past it even with 0 passers —
        # round still gives per-demo reg signal that the next round's seed
        # expansion uses. Retry-on-failure semantics ONLY apply at size 6+.
        state["schedule_idx"] += 1
        print(f"[grid] auto-advance schedule_idx -> {state['schedule_idx']} "
              f"(size {cur_size} -> {SCHEDULE[state['schedule_idx']]}); "
              f"sizes <6 auto-advance regardless of passers.")
    else:
        print(f"[grid] 0 passers at size {cur_size}; STAYING at schedule_idx="
              f"{state['schedule_idx']} (will replan with fresh demos). "
              f"Retry-on-failure semantics for size 6+.")
    save_state(state_dir, state)
    return True


# ---------------- polling / metric harvest ----------------------------------

def harvest_metrics(config_entry, root: Path):
    """Update config_entry in-place with current metrics + status."""
    out_root = Path(config_entry["output_root"])
    sim3_log = out_root / "pipeline_logs" / "05_estimate_sim3.log"
    vggt_log = out_root / "pipeline_logs" / "02_vggt_colmap.log"
    sparse_aligned = out_root / "sparse_aligned"
    sparse_ba      = out_root / "sparse_ba"

    # Registered count: prefer sparse_ba colmap stats; fall back to log scrape.
    reg = count_registered_cameras(sparse_ba) or parse_vggt_log_registered(vggt_log)

    sim3 = parse_sim3_log(sim3_log)

    # Frames-fed count: number of images written to images/ by the filter step.
    images_dir = out_root / "images"
    fed = len(list(images_dir.glob("*.png"))) if images_dir.is_dir() else 0
    reg_pct = (reg / fed) if (reg is not None and fed > 0) else None

    metrics = {
        "reg":             reg,
        "fed":             fed,
        "reg_pct":         reg_pct,
        "scale":           sim3.get("scale"),
        "cam_err_mean":    sim3.get("cam_err_mean"),
        "cam_err_median":  sim3.get("cam_err_median"),
        "pt_err_mean":     sim3.get("pt_err_mean"),
        "pt_err_median":   sim3.get("pt_err_median"),
    }
    config_entry["metrics"] = metrics

    # Status decision:
    # - completed: sparse_aligned exists AND sim3 metrics parsed
    # - failed: sim3 log exists but no sparse_aligned (sim3 errored or VGGT under-registered)
    # - running: neither end state
    if sparse_aligned.exists() and metrics["cam_err_mean"] is not None:
        config_entry["status"] = "completed"
    elif sim3_log.exists() and not sparse_aligned.exists():
        # If log hasn't been touched in 30 min, declare failed.
        if time.time() - sim3_log.stat().st_mtime > 1800:
            config_entry["status"] = "failed"
        else:
            config_entry["status"] = "running"
    elif vggt_log.exists() and not sim3_log.exists():
        # VGGT may have silently exit-0'd; if vggt log hasn't been written to
        # in 30 min and sparse_ba still missing, declare failed.
        if not sparse_ba.exists() and time.time() - vggt_log.stat().st_mtime > 1800:
            config_entry["status"] = "failed"
        else:
            config_entry["status"] = "running"
    else:
        # Nothing yet — still in filter or just launched
        config_entry["status"] = "running"

    # Pass / fail: registered-frame inlier ratio > PASS_REG_PCT AND pt_err < PASS_PT_ERR
    # AND cam_err_mean < PASS_CAM_ERR. (cam_err gating restored 2026-05-15.)
    if config_entry["status"] == "completed":
        m = metrics
        # Read goodness.json if present (pct_above_1_1 is the user's stop signal).
        goodness = None
        gpath = Path(config_entry["output_root"]) / "goodness.json"
        if gpath.exists():
            try:
                goodness = float(json.loads(gpath.read_text()).get("pct_above_1_1", 0.0))
                m["goodness"] = goodness
            except Exception:
                pass
        config_entry["metrics"] = m
        config_entry["passed"] = bool(
            (m["reg_pct"] or 0) > PASS_REG_PCT
            and (m["pt_err_mean"] or 1e9) < PASS_PT_ERR
            and (m["cam_err_mean"] or 1e9) < PASS_CAM_ERR
            and (goodness if goodness is not None else 0.0) >= PASS_GOODNESS
        )
    else:
        config_entry["passed"] = False


def round_complete(round_state, root: Path):
    for cfg in round_state["configs"]:
        harvest_metrics(cfg, root)
    return all(c["status"] in ("completed", "failed") for c in round_state["configs"])


# ---------------- blacklist update ------------------------------------------

def update_blacklist(state):
    blacklist = set(state["blacklist"])

    # Round 0 rule: standalone reg < BAD_REG_ROUND0
    if state["rounds"]:
        for c in state["rounds"][0]["configs"]:
            if c.get("status") != "completed":
                continue
            if len(c["demos"]) != 1:
                continue
            reg = c["metrics"].get("reg") or 0
            if reg < BAD_REG_ROUND0:
                d = c["demos"][0]
                if d not in blacklist:
                    print(f"[blacklist] {d}: round-0 reg={reg} < {BAD_REG_ROUND0}")
                    blacklist.add(d)

    # Rule for rounds >= 1: per-demo with/without comparison across all completed configs.
    # IMPORTANT: a demo that has appeared in any PASSING subset is exempt — the goal of
    # the sweep is finding low-pt_err subsets, and a demo that contributed to a passer
    # is by definition useful regardless of its raw reg count compared to other configs.
    all_configs = []
    for r in state["rounds"]:
        for c in r["configs"]:
            if c.get("status") == "completed" and c["metrics"].get("reg") is not None:
                all_configs.append(c)
    if len(all_configs) >= 4:
        # Set of demos that have appeared in at least one passing subset — never blacklist these.
        demos_in_passers = set()
        for c in all_configs:
            if c.get("passed"):
                demos_in_passers.update(c["demos"])

        all_demos = set()
        for c in all_configs:
            all_demos.update(c["demos"])
        for d in sorted(all_demos):
            if d in blacklist:
                continue
            if d in demos_in_passers:
                continue  # exempt: demo contributed to at least one passing subset
            with_d    = [c["metrics"]["reg"] for c in all_configs if d in c["demos"]]
            without_d = [c["metrics"]["reg"] for c in all_configs if d not in c["demos"]]
            if len(with_d) >= 2 and len(without_d) >= 2:
                m_with = sum(with_d) / len(with_d)
                m_wo   = sum(without_d) / len(without_d)
                if m_wo > 0 and m_with < BAD_RATIO_LATER * m_wo:
                    print(f"[blacklist] {d}: mean reg with={m_with:.1f} (n={len(with_d)})  "
                          f"vs without={m_wo:.1f} (n={len(without_d)})  "
                          f"ratio={m_with/m_wo:.2f} < {BAD_RATIO_LATER}")
                    blacklist.add(d)

    state["blacklist"] = sorted(blacklist)


# ---------------- commands ---------------------------------------------------

def cmd_advance(args):
    root = Path(args.root_dir).resolve()
    state_dir = state_dir_for(root, args.run_suffix)
    state = load_state(state_dir)
    if state is None:
        if not args.config:
            sys.exit("[grid] --config required for first invocation (passes through to generator)")
        if not args.gpus:
            sys.exit("[grid] --gpus required for first invocation (sets beam widths)")
        n_gpus = len([g for g in args.gpus.split(",") if g.strip()])
        if args.remote:
            # Remote mode: beam width = max-concurrent (EC2 budget), not local GPU count.
            bw = [args.max_concurrent] * len(SCHEDULE)
        else:
            bw = beam_widths_for(n_gpus)
        state = init_state(args.view, args.run_suffix, beam_widths=bw)
        if args.remote:
            state["mode"] = "remote"
        if args.start_schedule_idx is not None:
            if 0 <= args.start_schedule_idx < len(SCHEDULE):
                state["schedule_idx"] = args.start_schedule_idx
                print(f"[grid] start_schedule_idx -> {args.start_schedule_idx} "
                      f"(size {SCHEDULE[args.start_schedule_idx]}); skipping smaller-size rounds.")
            else:
                sys.exit(f"[grid] --start-schedule-idx={args.start_schedule_idx} out of "
                         f"range [0, {len(SCHEDULE)})")
        print(f"[grid] Initialized state at {state_dir}  schedule={SCHEDULE}  beam_widths={bw} "
              f"(n_gpus={n_gpus}, mode={'remote' if args.remote else 'local'})")
    else:
        _ensure_v2_state(state)
        print(f"[grid] Loaded state at {state_dir} (round_idx={state['round_idx']}, "
              f"schedule_idx={state['schedule_idx']}, size={SCHEDULE[state['schedule_idx']]})")

    if args.anchors is not None:
        new_anchors = [d.strip() for d in args.anchors.split(",") if d.strip()]
        if state.get("anchors_override") != new_anchors:
            print(f"[grid] anchors_override updated: {new_anchors}")
        state["anchors_override"] = new_anchors

    if args.exclude_demos is not None:
        new_excl = sorted([d.strip() for d in args.exclude_demos.split(",") if d.strip()])
        if state.get("exclude_demos") != new_excl:
            print(f"[grid] exclude_demos set: {new_excl} ({len(new_excl)} demos)")
        state["exclude_demos"] = new_excl

    view_demos = load_view_demos(root, state["view"],
                                 exclude=set(state.get("exclude_demos", [])))
    print(f"[grid] {state['view']} has {len(view_demos)} man demos: {view_demos}")

    # If a current round is already launched but not finalized, check completion.
    if len(state["rounds"]) > state["round_idx"]:
        cur = state["rounds"][state["round_idx"]]
        if cur.get("launched_at") and not cur.get("finalized"):
            done = round_complete(cur, root)
            save_state(state_dir, state)
            if not done:
                running = sum(1 for c in cur["configs"] if c["status"] == "running")
                print(f"[grid] round {state['round_idx']} still in progress ({running} running). "
                      f"Re-invoke advance later.")
                _print_round_status(cur)
                return
            # Finalize
            update_blacklist(state)
            cur["finalized"] = datetime.utcnow().isoformat()
            n_pass = sum(1 for c in cur["configs"] if c.get("passed"))
            cur_size = SCHEDULE[state["schedule_idx"]]
            print(f"[grid] round {state['round_idx']} complete (size={cur_size}): "
                  f"{n_pass}/{len(cur['configs'])} passed; blacklist size={len(state['blacklist'])}.")
            _print_round_status(cur)
            # Reap lingering tmux sessions (the launcher leaves them open via
            # `exec bash` so the user can inspect; once finalized they're dead weight).
            for c in cur["configs"]:
                sess = c.get("session")
                if sess:
                    subprocess.run(["tmux", "kill-session", "-t", sess],
                                   capture_output=True)
            # Adaptive scheduling: only advance to the next size in SCHEDULE
            # when this round produced ≥1 passer. Otherwise stay at the same
            # schedule_idx and replan with different demos (the anchor+novel
            # planner dedupes against ALL prior rounds, so retries naturally
            # explore unseen demos).
            state["round_idx"] += 1
            if n_pass >= 1:
                if state["schedule_idx"] + 1 < len(SCHEDULE):
                    state["schedule_idx"] += 1
                    print(f"[grid] advancing schedule_idx -> {state['schedule_idx']} "
                          f"(size {SCHEDULE[state['schedule_idx']]})")
                else:
                    # Already at the largest size AND passed — sweep is genuinely
                    # complete. Advance past the end so the COMPLETE check fires.
                    state["schedule_idx"] = len(SCHEDULE)
                    print(f"[grid] passed at largest size ({cur_size}) — marking COMPLETE.")
            elif cur_size < 6 and state["schedule_idx"] + 1 < len(SCHEDULE):
                # Size 3 is inherently noisy. Auto-advance past it even with
                # 0 passers — round still gives per-demo signal that the next
                # round uses. Retry-on-failure ONLY at size 6+.
                state["schedule_idx"] += 1
                print(f"[grid] auto-advance schedule_idx -> {state['schedule_idx']} "
                      f"(size {cur_size} -> {SCHEDULE[state['schedule_idx']]}); "
                      f"sizes <6 auto-advance regardless of passers.")
            else:
                print(f"[grid] 0 passers at size {cur_size}; STAYING at schedule_idx="
                      f"{state['schedule_idx']} (will replan with fresh demos). "
                      f"Retry-on-failure semantics for size 6+.")
            save_state(state_dir, state)

    if state["schedule_idx"] >= len(SCHEDULE):
        print("[grid] GRID SEARCH COMPLETE.")
        _print_final_summary(state)
        return

    # Plan and launch next round.
    if not args.config:
        sys.exit("[grid] --config required to launch (passes to generator)")
    if not args.gpus:
        sys.exit("[grid] --gpus required to launch (e.g. --gpus 0,1,2,3)")

    # --remote: run a full round end-to-end (filter local + VGGT/Sim3 remote).
    # Blocks ~20-30 min while EC2 instances run.
    if args.remote:
        _run_remote_round(state, state_dir, root, args, view_demos)
        return

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    unified_config = Path(args.config).resolve()

    next_round = state["round_idx"]
    sched_idx  = state["schedule_idx"]
    subsets = plan_round(state, view_demos)
    print(f"[grid] Planning round {next_round} (schedule_idx={sched_idx}, "
          f"size={SCHEDULE[sched_idx]}): {len(subsets)} configs")
    for s in subsets:
        print(f"[grid]   {s['tag']}: {s['demos']}")

    pack = gpu_packing(sched_idx, len(subsets), gpus)

    # Generate configs and stage launch specs.
    specs = []
    cfg_entries = []
    for s, gpu in zip(subsets, pack):
        cfg_path, iou = emit_config(root, args.object_index, state["view"], unified_config,
                                    args.run_suffix, s["tag"], s["demos"], gpu,
                                    wandb_project=args.wandb_project)
        explicit_name = f"{state['view']}_{s['tag']}"
        out_root = expected_output_root(root, args.object_index, state["view"],
                                        s["tag"], args.run_suffix, iou)
        # s['tag'] already starts with "r{next_round}_", so don't double-prefix.
        session = f"grid_{args.run_suffix}_{s['tag']}"
        if len(session) > 60:
            session = session[:60]
        specs.append((session, gpu, str(cfg_path)))
        cfg_entries.append({
            "name": explicit_name,
            "tag": s["tag"],
            "demos": s["demos"],
            "config_path": str(cfg_path),
            "output_root": str(out_root),
            "session": session,
            "gpu": gpu,
            "parent_name": s.get("parent_name"),
            "status": "running",
            "passed": False,
            "metrics": {},
        })

    # Persist before launching so a launch crash leaves a record.
    state["rounds"].append({
        "round_idx": next_round,
        "schedule_idx": sched_idx,
        "subset_size": SCHEDULE[sched_idx],
        "beam_width": (state.get("beam_widths") or BEAM_WIDTHS)[sched_idx],
        "configs": cfg_entries,
        "launched_at": datetime.utcnow().isoformat(),
    })
    save_state(state_dir, state)

    launch_parallel(specs, stagger_sec=args.stagger_sec)
    print(f"[grid] round {next_round} launched. Re-run `advance` to harvest "
          f"metrics + plan next round once it finishes.")


def _print_round_status(round_state):
    print(f"[grid] --- round {round_state['round_idx']} (size {round_state['subset_size']}) ---")
    for c in round_state["configs"]:
        m = c.get("metrics", {})
        flag = "PASS" if c.get("passed") else ("FAIL" if c.get("status") == "completed" else c.get("status", "?"))
        print(f"[grid]   {c['name']:<55} reg={m.get('reg')!s:>6}  "
              f"cam={m.get('cam_err_mean')!s:>10}  pt={m.get('pt_err_mean')!s:>10}  [{flag}]")


def _print_final_summary(state):
    print(f"[grid] view={state['view']} run_suffix={state['run_suffix']}")
    print(f"[grid] blacklist ({len(state['blacklist'])}): {state['blacklist']}")
    all_configs = []
    for r in state["rounds"]:
        for c in r["configs"]:
            if c.get("status") == "completed":
                all_configs.append((r["round_idx"], c))
    all_configs.sort(key=lambda rc: (-(rc[1]["metrics"].get("reg") or 0),
                                     rc[1]["metrics"].get("cam_err_mean") or 1e9))
    print("[grid] top configs:")
    for round_idx, c in all_configs[:10]:
        m = c["metrics"]
        print(f"[grid]   r{round_idx} {c['name']:<55} reg={m.get('reg')}  "
              f"cam={m.get('cam_err_mean')}  pt={m.get('pt_err_mean')}  "
              f"PASS={c.get('passed')}")


def cmd_status(args):
    root = Path(args.root_dir).resolve()
    state_dir = state_dir_for(root, args.run_suffix)
    state = load_state(state_dir)
    if state is None:
        sys.exit(f"[grid] no state at {state_dir}")
    # Refresh metrics for current round (read-only)
    if state["rounds"]:
        cur = state["rounds"][-1]
        round_complete(cur, root)
    print(f"[grid] view={state['view']} run_suffix={state['run_suffix']}")
    print(f"[grid] round_idx={state['round_idx']} schedule={state['schedule']}")
    print(f"[grid] blacklist ({len(state['blacklist'])}): {state['blacklist']}")
    for r in state["rounds"]:
        _print_round_status(r)


def cmd_summary(args):
    root = Path(args.root_dir).resolve()
    state_dir = state_dir_for(root, args.run_suffix)
    state = load_state(state_dir)
    if state is None:
        sys.exit(f"[grid] no state at {state_dir}")
    if state["rounds"]:
        for r in state["rounds"]:
            round_complete(r, root)
    save_state(state_dir, state)
    _print_final_summary(state)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    ap = sub.add_parser("advance", help="Plan + launch next round, or finalize current round")
    ap.add_argument("--root-dir", required=True)
    ap.add_argument("--object-index", type=int, default=0)
    ap.add_argument("--view", default="view1")
    ap.add_argument("--config", default=None,
                    help="Path to unified_config.yaml (passed through to generate_obj_configs.py)")
    ap.add_argument("--run-suffix", required=True,
                    help="Namespace for this grid search; isolates state and output dirs.")
    ap.add_argument("--gpus", default=None, help="Comma-separated GPU IDs, e.g. 0,1,2,3")
    ap.add_argument("--stagger-sec", type=int, default=5,
                    help="Seconds between tmux session launches (parallel.sh STAGGER_SEC).")
    ap.add_argument("--wandb-project", default=None,
                    help="Wandb project for grid-search runs. If omitted, the generator "
                         "derives one from unified_config (params.wandb_project_name + '_obj_gsplat'). "
                         "Pass an explicit name to keep grid runs out of the existing sweep's project.")
    ap.add_argument("--anchors", default=None,
                    help="Comma-separated demos to keep in every round 2+ subset (e.g. 'demo_0,demo_6'). "
                         "Overrides auto-derivation from prior round's passers. Stored in state on first "
                         "use; pass on later invocations to update.")
    ap.add_argument("--exclude-demos", default=None,
                    help="Comma-separated demos to exclude from the available pool entirely. "
                         "Used for disjoint parallel sweeps after a previous sweep saturates the "
                         "VGGT 400-frame cap. Stored in state. Example: pass another sweep's winner "
                         "demos so this sweep explores a complementary subset.")
    ap.add_argument("--start-schedule-idx", type=int, default=None,
                    help="Start the sweep at this schedule index instead of 0. Use for "
                         "'extend an existing solid model by N demos' sweeps: pair with "
                         "--anchors that pins the existing model's demos, and pick the "
                         "schedule_idx whose SCHEDULE[idx] = anchors_count + extras. Only "
                         "honored on first invocation (state init).")
    ap.add_argument("--remote", action="store_true",
                    help="Run VGGT+Sim3 on EC2 instances (one per config) via "
                         "remote_dispatch_filtered.py. Filter still runs locally on this host. "
                         "Each `advance --remote` blocks ~20-30 min for one round.")
    ap.add_argument("--max-concurrent", type=int, default=16,
                    help="With --remote: max EC2 instances launched in parallel per round.")
    ap.set_defaults(func=cmd_advance)

    sp = sub.add_parser("status", help="Print state without launching")
    sp.add_argument("--root-dir", required=True)
    sp.add_argument("--run-suffix", required=True)
    sp.set_defaults(func=cmd_status)

    sm = sub.add_parser("summary", help="Print final ranking across all rounds")
    sm.add_argument("--root-dir", required=True)
    sm.add_argument("--run-suffix", required=True)
    sm.set_defaults(func=cmd_summary)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
