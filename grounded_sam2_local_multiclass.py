"""Local-model Grounded-SAM-2 driver compatible with run_segmentation_parallel.py.

Reads demo frames from <data_dir>/demo_*/rgb/*.png, runs GroundingDINO + SAM2 on
the first frame of each demo, and writes <output_dir>/start_clicks.json plus
per-demo annotated previews. Supports single-class via --class_name or
multi-class via --class_names_json (a JSON list of class strings).

CLI matches what run_segmentation_parallel.py invokes:
  --data_dir <il_frames_padded dir>
  --class_name "X"         (single-class)
    OR
  --class_names_json <path to ["faucet","cup"]>
  --mapping_json <path>    (optional; ignored for now, accepted for compatibility)
  --output_dir <gsam_outputs dir>
"""

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import supervision as sv
from torchvision.ops import box_convert

# ---------------------------------------------------------------------------
# Grounded-SAM-2 repo location (for the sam2 + grounding_dino packages and the
# model checkpoints). Resolved automatically — no need to hand-edit a path here.
# Order: --gsam_repo > $GSAM_REPO > current dir > the known locations below.
# (run_segmentation_parallel.py invokes this with cwd = the gsam repo, so the
# cwd check covers the pipeline case with zero config.)
# ---------------------------------------------------------------------------
GSAM_REPO_CANDIDATES = [
    os.environ.get("GSAM_REPO"),
    os.path.expanduser("~/Grounded-SAM-2"),
    "/home/ec2-user/Grounded-SAM-2",
    "/data/sateesh/gsam2/Grounded-SAM-2",
]

SAM2_CFG  = "configs/sam2.1/sam2.1_hiera_l.yaml"
SAM2_CKPT = "checkpoints/sam2.1_hiera_large.pt"
GD_CFG    = "grounding_dino/groundingdino/config/GroundingDINO_SwinT_OGC.py"
GD_CKPT   = "gdino_checkpoints/groundingdino_swint_ogc.pth"
BOX_THR, TEXT_THR = 0.30, 0.25


def _looks_like_gsam_repo(path):
    return bool(path) and os.path.isdir(os.path.join(path, "grounding_dino", "groundingdino")) \
        and os.path.isdir(os.path.join(path, "sam2"))


def resolve_gsam_repo(cli_path=None):
    """Locate the Grounded-SAM-2 checkout without hand-editing this file."""
    for c in [cli_path, os.getcwd(), *GSAM_REPO_CANDIDATES]:
        if _looks_like_gsam_repo(c):
            return os.path.abspath(c)
    checked = ", ".join(str(c) for c in [cli_path, os.getcwd(), *GSAM_REPO_CANDIDATES] if c)
    raise SystemExit(
        "Could not locate the Grounded-SAM-2 repo. Pass --gsam_repo, set $GSAM_REPO, "
        f"or run from the repo dir. Checked: {checked}"
    )


def best_box_per_class(labels, confidences, boxes_xyxy, class_names):
    """Pick the highest-confidence box matching each class name (substring match)."""
    out = {}
    for ci, cname in enumerate(class_names):
        best = (-1.0, None)
        cl = cname.lower().strip()
        for lbl, c, b in zip(labels, confidences, boxes_xyxy):
            if cl in lbl.lower() and c > best[0]:
                best = (float(c), [float(x) for x in b])
        if best[1] is not None:
            out[str(ci)] = best[1]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="il_frames_padded dir")
    ap.add_argument("--class_name", help="single class")
    ap.add_argument("--class_names_json", help="path to JSON list of class names")
    ap.add_argument("--mapping_json", help="ignored, accepted for compat")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--start_frame", type=int, default=0)
    ap.add_argument("--gsam_repo", help="Grounded-SAM-2 repo dir (else $GSAM_REPO / cwd / known paths)")
    args = ap.parse_args()

    if args.class_names_json:
        class_names = json.load(open(args.class_names_json))
        assert isinstance(class_names, list) and class_names, "class_names_json must be a non-empty list"
    elif args.class_name:
        class_names = [args.class_name]
    else:
        sys.exit("Provide --class_name or --class_names_json")

    text_prompt = " ".join(c.strip().lower().rstrip(".") + "." for c in class_names)
    print(f"[gsam2-multi] classes={class_names!r} prompt={text_prompt!r}")

    # Resolve absolute IO paths BEFORE chdir-ing into the gsam repo.
    data_dir = os.path.abspath(args.data_dir)
    out_dir = Path(os.path.abspath(args.output_dir))
    # start_clicks.json must land in data_dir — that's where
    # run_segmentation_parallel.py reads it from (gsam_data_dir/start_clicks.json),
    # while --output_dir holds the annotated previews.
    clicks_dir = Path(data_dir)
    print(f"[gsam2-multi] data_dir={data_dir} output_dir={out_dir} (clicks -> {clicks_dir}/start_clicks.json)")

    out_dir.mkdir(parents=True, exist_ok=True)
    viz_dir = out_dir / "viz"
    viz_dir.mkdir(parents=True, exist_ok=True)

    # Locate the gsam repo, then import its packages (relative cfg/ckpt paths
    # below resolve against it once we chdir).
    gsam_repo = resolve_gsam_repo(args.gsam_repo)
    print(f"[gsam2-multi] gsam_repo={gsam_repo}")
    sys.path.insert(0, gsam_repo)
    os.chdir(gsam_repo)
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from grounding_dino.groundingdino.util.inference import load_model, load_image, predict

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[gsam2-multi] loading SAM2 + GroundingDINO on {device}")
    sam2_model = build_sam2(SAM2_CFG, SAM2_CKPT, device=device)
    sam2_pred = SAM2ImagePredictor(sam2_model)
    gd = load_model(model_config_path=GD_CFG, model_checkpoint_path=GD_CKPT, device=device)

    demo_dirs = sorted(d for d in glob.glob(os.path.join(data_dir, "demo_*")) if os.path.isdir(d))
    start_clicks = {}
    skipped = []
    for ddir in demo_dirs:
        demo = os.path.basename(ddir)
        frames = sorted(glob.glob(os.path.join(ddir, "rgb", "*.png")) +
                        glob.glob(os.path.join(ddir, "rgb", "*.jpg")))
        if not frames:
            skipped.append((demo, "no rgb frames"))
            continue
        idx = min(args.start_frame, len(frames) - 1)
        img_path = frames[idx]
        image_source, image = load_image(img_path)
        H, W = image_source.shape[:2]
        boxes, confidences, labels = predict(
            model=gd, image=image, caption=text_prompt,
            box_threshold=BOX_THR, text_threshold=TEXT_THR,
        )
        if len(boxes) == 0:
            skipped.append((demo, "no detections"))
            print(f"  {demo}: NO DETECTIONS")
            continue
        boxes_xyxy = box_convert(boxes * torch.tensor([W, H, W, H]),
                                 in_fmt="cxcywh", out_fmt="xyxy").numpy()
        confs = confidences.numpy()

        per_class = best_box_per_class(labels, confs, boxes_xyxy, class_names)
        if not per_class:
            skipped.append((demo, "no class match"))
            print(f"  {demo}: no class match (got {labels!r})")
            continue
        missing = [c for ci, c in enumerate(class_names) if str(ci) not in per_class]
        if missing:
            print(f"  {demo}: missing classes {missing}")
            skipped.append((demo, f"missing {missing}"))

        entry = {"start_frame": idx}
        entry.update(per_class)
        start_clicks[demo] = entry

        # SAM2 mask + viz for selected boxes
        try:
            sel_boxes = np.array([per_class[k] for k in sorted(per_class.keys(), key=int)], dtype=np.float32)
            sam2_pred.set_image(image_source)
            masks, scores, _ = sam2_pred.predict(
                point_coords=None, point_labels=None,
                box=sel_boxes, multimask_output=False,
            )
            if masks.ndim == 4:
                masks = masks.squeeze(1)
            masks = masks.astype(bool)
            det = sv.Detections(
                xyxy=sel_boxes,
                mask=masks,
                class_id=np.arange(len(sel_boxes)),
            )
            label_strs = [f"{class_names[int(k)]}" for k in sorted(per_class.keys(), key=int)]
            ann = image_source.copy()
            ann = sv.BoxAnnotator().annotate(ann, det)
            ann = sv.LabelAnnotator().annotate(ann, det, labels=label_strs)
            ann = sv.MaskAnnotator().annotate(ann, det)
            cv2.imwrite(str(viz_dir / f"{demo}.jpg"), ann[..., ::-1])
        except Exception as e:
            print(f"  {demo}: viz/SAM2 failed: {e}")

        print(f"  {demo}: {sorted(per_class.keys())} found")

    out_json = clicks_dir / "start_clicks.json"
    with open(out_json, "w") as f:
        json.dump(start_clicks, f, indent=2)
    print(f"[gsam2-multi] wrote {out_json} ({len(start_clicks)} demos, {len(skipped)} skipped)")
    if skipped:
        print("[gsam2-multi] skipped:")
        for d, why in skipped:
            print(f"  {d}: {why}")


if __name__ == "__main__":
    main()
