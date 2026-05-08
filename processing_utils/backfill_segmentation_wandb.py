"""
Backfill wandb logs for a segmentation run that ran with wandb disabled.

Reads the on-disk artefacts under <input_dir> (start_clicks.json, masks_*,
masked_rgb_*, sam2_sanity_check/) and replays the same `_wandb_log_*`
helpers the segmentation pipeline would have called during a normal run.
Writes <input_dir>/.wandb_env on success so subsequent re-runs resume this
backfilled run.

Usage:
    python -m processing_utils.backfill_segmentation_wandb \
        --input_dir /home/ec2-user/may_2_merged_processed_reseg \
        --project   may_2_merged_reseg \
        --num_labels 2 \
        --class_name drawer
"""

import argparse
import json
import os
from pathlib import Path

from processing_utils import wandb_logging


def _log_clicks_table(clicks_path):
    if not os.path.exists(clicks_path):
        return
    with open(clicks_path) as f:
        clicks = json.load(f)
    rows = []
    for demo in sorted(clicks.keys()):
        entry = clicks[demo]
        if not isinstance(entry, dict):
            continue
        sf = entry.get("start_frame")
        for obj_id in sorted(k for k in entry if k != "start_frame"):
            rows.append([demo, obj_id, sf, str(entry[obj_id])])
    if rows:
        wandb_logging.log_table(
            "step_gsam_clicks_table", rows,
            columns=["demo", "obj_id", "start_frame", "points_or_bbox"],
        )


def _log_demo_videos(gsam_data_dir, prefix, mask_subdir, max_frames=12, fps=4):
    if not os.path.isdir(gsam_data_dir):
        return
    for d in sorted(os.listdir(gsam_data_dir)):
        demo_dir = os.path.join(gsam_data_dir, d)
        if not (d.startswith("demo_") and os.path.isdir(demo_dir)):
            continue
        sub = os.path.join(demo_dir, mask_subdir)
        if not os.path.isdir(sub):
            continue
        frames = sorted(
            os.path.join(sub, f) for f in os.listdir(sub) if f.endswith(".png")
        )
        if frames:
            wandb_logging.log_video_preview(
                f"{prefix}/{d}", frames, fps=fps, max_frames=max_frames
            )


def _log_sanity_gifs(sanity_root):
    if not os.path.isdir(sanity_root):
        return
    wandb = wandb_logging._try_import_wandb()
    if wandb is None:
        return
    for d in sorted(os.listdir(sanity_root)):
        gif = os.path.join(sanity_root, d, "demo.gif")
        if os.path.exists(gif):
            wandb_logging.get_run().log({f"step_sanity/{d}": wandb.Video(gif, format="gif")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True,
                    help="Processed dataset dir (parent of il_frames_padded/)")
    ap.add_argument("--project", default=None,
                    help="Wandb project name (default: basename of input_dir)")
    ap.add_argument("--num_labels", type=int, default=1,
                    help="Number of final labels (= num_objects post-collapse)")
    ap.add_argument("--class_name", default="object")
    ap.add_argument("--click_source", default="manual")
    args = ap.parse_args()

    input_dir = os.path.abspath(args.input_dir)
    gsam_data_dir = os.path.join(input_dir, "il_frames_padded")
    project = args.project or Path(input_dir).name

    # Stash env vars init_run() reads to derive project / record paths.
    os.environ["ORIG_INPUT_DIR"] = input_dir
    os.environ["ORIG_OUTPUT_ROOT"] = input_dir
    if args.project:
        # init_run derives project from ORIG_INPUT_DIR basename; override by
        # pointing at a placeholder dir whose basename is the desired project.
        # Simpler: just rename the input_dir env to match.
        os.environ["ORIG_INPUT_DIR"] = str(Path(input_dir).parent / args.project)

    run = wandb_logging.init_run(input_dir, input_dir, stage="segmentation_backfill")
    if run is None:
        print("Wandb init failed (no API key / module missing). Aborting.")
        return 1
    run.config.update({
        "segmentation_click_source": args.click_source,
        "segmentation_num_objects": args.num_labels,
        "segmentation_class_name": args.class_name,
        "backfilled": True,
    }, allow_val_change=True)

    print(f"[backfill] logging clicks table …")
    _log_clicks_table(os.path.join(gsam_data_dir, "start_clicks.json"))

    print(f"[backfill] logging step_sam2_masks_combined …")
    _log_demo_videos(gsam_data_dir, "step_sam2_masks_combined", "masks_combined")

    for i in range(args.num_labels):
        print(f"[backfill] logging step_masked_rgb_{i} …")
        _log_demo_videos(gsam_data_dir, f"step_masked_rgb_{i}", f"masked_rgb_{i}")

    print(f"[backfill] logging step_masked_rgb_combined …")
    _log_demo_videos(gsam_data_dir, "step_masked_rgb_combined", "masked_rgb_combined")

    print(f"[backfill] logging step_sanity GIFs …")
    _log_sanity_gifs(os.path.join(input_dir, "sam2_sanity_check"))

    wandb_logging.finish()
    print(f"[backfill] done. .wandb_env written at {input_dir}/.wandb_env")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
