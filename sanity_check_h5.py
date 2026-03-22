"""
Sanity check script for generated h5 demo files.

For each generated demo:
  1. Saves 10 random frame pairs (original vs generated) side by side.
  2. Plots transformed EE pose (obs/left) vs original (obs/left_original) and
     verifies left_original matches the corresponding original demo.
  3. Does the same for actions.

Usage:
    python sanity_check_h5.py \
        --gen_h5_dir /mnt/efs/27th_feb_exp3_processed/data_generation_run_0_mar_20/h5_saved \
        --orig_h5_dir /mnt/efs/27th_feb_exp3 \
        --start_end_json /mnt/efs/27th_feb_exp3_processed/start_end_frames.json \
        --output_dir ./sanity_check_output
"""

import argparse
import json
import os
import random
import re
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def parse_demo_name(filename: str):
    """Extract base demo name from generated h5 filename.

    e.g. 'demo_demo_11_pose_0.005_0.005_0_0.h5' -> 'demo_11'
    """
    m = re.match(r"demo_(demo_\d+)_pose_", filename)
    return m.group(1) if m else None


def downsample(img: np.ndarray, factor: int = 4, bgr2rgb: bool = False) -> np.ndarray:
    """Downsample HxWxC image by integer factor for display."""
    out = img[::factor, ::factor]
    return out[..., ::-1] if bgr2rgb else out


def check_close(a: np.ndarray, b: np.ndarray, label: str, tol: float = 1e-5) -> bool:
    max_diff = float(np.max(np.abs(a - b)))
    ok = max_diff <= tol
    symbol = "✓" if ok else "✗"
    print(f"  {symbol} {label}: max_abs_diff={max_diff:.2e}")
    return ok


# ──────────────────────────────────────────────────────────────────────────────
# Per-demo checks
# ──────────────────────────────────────────────────────────────────────────────

def check_images(gen_h5, orig_h5, offset, frame_indices, out_dir):
    n = len(frame_indices)
    fig, axes = plt.subplots(n, 2, figsize=(16, 4 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    for row, fi in enumerate(frame_indices):
        orig_fi = fi + offset
        gen_img  = downsample(gen_h5["obs/tiago_head_image"][fi])             # already RGB
        orig_img = downsample(orig_h5["obs/tiago_head_image"][orig_fi], bgr2rgb=True)  # BGR -> RGB

        axes[row, 0].imshow(orig_img)
        axes[row, 0].set_title(f"Original  frame {orig_fi}")
        axes[row, 0].axis("off")

        axes[row, 1].imshow(gen_img)
        axes[row, 1].set_title(f"Generated frame {fi}")
        axes[row, 1].axis("off")

    fig.tight_layout()
    fig.savefig(out_dir / "images.png", dpi=80)
    plt.close(fig)


def check_ee_poses(gen_h5, orig_h5, offset, n_frames, out_dir) -> bool:
    gen_left = gen_h5["obs/left"][:]          # (M, 8) transformed
    gen_left_orig = gen_h5["obs/left_original"][:]  # (M, 8) original
    orig_left = orig_h5["obs/left"][offset: offset + n_frames]

    ok = check_close(gen_left_orig, orig_left, "left_original vs orig/left")

    # 3D XYZ trajectory comparison
    fig = plt.figure(figsize=(12, 5))

    ax3d_orig = fig.add_subplot(121, projection="3d")
    t = np.linspace(0, 1, n_frames)
    ax3d_orig.scatter(gen_left_orig[:, 0], gen_left_orig[:, 1], gen_left_orig[:, 2],
                      c=t, cmap="Blues", s=8, label="left_original")
    ax3d_orig.scatter(gen_left[:, 0], gen_left[:, 1], gen_left[:, 2],
                      c=t, cmap="Oranges", s=8, label="left (transformed)")
    ax3d_orig.set_xlabel("X"); ax3d_orig.set_ylabel("Y"); ax3d_orig.set_zlabel("Z")
    ax3d_orig.set_title("EE XYZ trajectory (3D)")
    ax3d_orig.legend(fontsize=7)

    # XY and XZ projections side by side
    ax2 = fig.add_subplot(122)
    ax2.plot(gen_left_orig[:, 0], gen_left_orig[:, 1], color="tab:blue",   label="original (XY)", alpha=0.8)
    ax2.plot(gen_left[:, 0],      gen_left[:, 1],      color="tab:orange", label="transformed (XY)", alpha=0.8, linestyle="--")
    ax2.set_xlabel("X"); ax2.set_ylabel("Y")
    ax2.set_title("EE XY projection")
    ax2.legend(fontsize=7)
    ax2.set_aspect("equal", adjustable="datalim")

    fig.tight_layout()
    fig.savefig(out_dir / "ee_poses.png", dpi=100)
    plt.close(fig)

    return ok


def check_actions(gen_h5, orig_h5, offset, n_frames, out_dir) -> bool:
    gen_actions = gen_h5["actions"][:]
    orig_actions = orig_h5["actions"][offset: offset + n_frames]

    has_actions_orig = "actions_original" in gen_h5

    if has_actions_orig:
        gen_actions_orig = gen_h5["actions_original"][:]
        ok = check_close(gen_actions_orig, orig_actions, "actions_original vs orig/actions")
        compare_label = "actions_original (orig)"
        compare_data = gen_actions_orig
    else:
        # yaw == 0: generated actions should equal original
        ok = check_close(gen_actions, orig_actions, "actions vs orig/actions (no yaw)")
        compare_label = "orig actions"
        compare_data = orig_actions

    n_dims = gen_actions.shape[1]
    fig, axes = plt.subplots(n_dims, 1, figsize=(14, 2.5 * n_dims), sharex=True)
    if n_dims == 1:
        axes = [axes]

    for d, ax in enumerate(axes):
        ax.plot(compare_data[:, d],  label=compare_label,         color="tab:blue",   alpha=0.8)
        ax.plot(gen_actions[:, d],   label="actions (transformed)", color="tab:orange", alpha=0.8)
        ax.set_ylabel(f"dim {d}")
        ax.legend(fontsize=7, loc="upper right")

    axes[0].set_title("Actions: original vs transformed")
    axes[-1].set_xlabel("frame")
    fig.tight_layout()
    fig.savefig(out_dir / "actions.png", dpi=80)
    plt.close(fig)

    return ok


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Sanity check generated h5 demos.")
    parser.add_argument("--gen_h5_dir",    required=True, help="Directory of generated h5 files")
    parser.add_argument("--orig_h5_dir",   required=True, help="Directory of original h5 files")
    parser.add_argument("--start_end_json", required=True, help="Path to start_end_frames.json")
    parser.add_argument("--output_dir",    default="./sanity_check_output")
    parser.add_argument("--demo_filter",   default=None, help="Only process files whose name contains this string (e.g. 'demo_21')")
    parser.add_argument("--n_frames",      type=int, default=10, help="Random frames to sample per demo")
    parser.add_argument("--seed",          type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    with open(args.start_end_json) as f:
        start_end = json.load(f)

    gen_files = sorted(Path(args.gen_h5_dir).glob("*.h5"))
    if args.demo_filter:
        gen_files = [f for f in gen_files if args.demo_filter in f.name]
    if not gen_files:
        print(f"No h5 files found in {args.gen_h5_dir}")
        return

    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    summary = []

    for gen_path in gen_files:
        demo_name = parse_demo_name(gen_path.name)
        if demo_name is None:
            print(f"[SKIP] Cannot parse demo name from {gen_path.name}")
            continue

        orig_path = Path(args.orig_h5_dir) / f"{demo_name}.h5"
        if not orig_path.exists():
            print(f"[SKIP] Original not found: {orig_path}")
            continue

        if demo_name not in start_end:
            print(f"[SKIP] {demo_name} not in start_end_json")
            continue

        print(f"\n{'='*60}")
        print(f"Demo: {gen_path.name}")

        out_dir = output_root / gen_path.stem
        out_dir.mkdir(parents=True, exist_ok=True)

        with h5py.File(gen_path, "r") as gen_h5, h5py.File(orig_path, "r") as orig_h5:
            offset = int(gen_h5.attrs.get("offset", start_end[demo_name][0]))
            pose   = list(gen_h5.attrs.get("pose", [0, 0, 0, 0]))
            n_gen  = gen_h5["obs/tiago_head_image"].shape[0]

            print(f"  offset={offset}, pose={pose}, gen_frames={n_gen}")

            # Random frame indices
            k = min(args.n_frames, n_gen)
            frame_indices = sorted(random.sample(range(n_gen), k))

            # 1. Images
            print("  [1/3] Saving image comparison...")
            check_images(gen_h5, orig_h5, offset, frame_indices, out_dir)

            # 2. EE poses
            print("  [2/3] Checking EE poses...")
            ee_ok = check_ee_poses(gen_h5, orig_h5, offset, n_gen, out_dir)

            # 3. Actions
            print("  [3/3] Checking actions...")
            act_ok = check_actions(gen_h5, orig_h5, offset, n_gen, out_dir)

        summary.append({
            "demo": demo_name,
            "gen_file": gen_path.name,
            "offset": offset,
            "pose": pose,
            "n_frames": n_gen,
            "ee_ok": ee_ok,
            "act_ok": act_ok,
        })

    # ── Summary table ──────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    header = f"{'Demo':<12} {'EE_ok':<7} {'Act_ok':<8} {'frames':<8} {'offset':<8} {'pose'}"
    print(header)
    print("-" * len(header))
    for r in summary:
        ee  = "✓" if r["ee_ok"]  else "✗"
        act = "✓" if r["act_ok"] else "✗"
        pose_str = "[" + ", ".join(f"{v:.4f}" for v in r["pose"]) + "]"
        print(f"{r['demo']:<12} {ee:<7} {act:<8} {r['n_frames']:<8} {r['offset']:<8} {pose_str}")

    n_pass = sum(r["ee_ok"] and r["act_ok"] for r in summary)
    print(f"\n{n_pass}/{len(summary)} demos passed all checks.")
    print(f"Output saved to: {output_root.resolve()}")


if __name__ == "__main__":
    main()
