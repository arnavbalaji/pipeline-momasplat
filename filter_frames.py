
import argparse
import json
import random 
random.seed(42)
import os
import shutil
from natsort import natsorted
import numpy as np
import cv2

def apply_center_crop(img):
    """Center-crop image to square (min(H,W) x min(H,W))."""
    h, w = img.shape[:2]
    crop_size = min(h, w)
    x_offset = (w - crop_size) // 2
    y_offset = (h - crop_size) // 2
    return img[y_offset:y_offset+crop_size, x_offset:x_offset+crop_size]

def pixelwise_rgb_error(img_a, img_b, roi_bbox=None):
    if roi_bbox is not None:
        x, y, w, h = roi_bbox
        img_a, img_b = img_a[y:y+h, x:x+w], img_b[y:y+h, x:x+w]

    A = img_a.astype(np.float32)
    B = img_b.astype(np.float32)

    # valid pixels = not pure white
    valid = ~np.all(A == 255, axis=2)
    #import pdb; pdb.set_trace()
    if not np.any(valid):
        return 0.0  # or np.nan

    # L2 RGB distance, normalized to [0,1]
    diff = np.linalg.norm(A[valid] - B[valid], axis=1)
    return float(np.mean(diff) / (255.0 * np.sqrt(3)))

def get_mask_size(mask):
    """Return the normalized foreground area (0-1) for a binary mask."""
    if mask is None:
        raise ValueError("Mask is None; expected a valid numpy array.")

    total_pixels = mask.size
    if total_pixels == 0:
        raise ValueError("Mask contains no pixels; cannot normalize size.")

    foreground_pixels = int((mask != 0).sum())
    return foreground_pixels / total_pixels

def calculate_iou(bbox1, bbox2):
    """Calculate Intersection over Union (IoU) of two bounding boxes."""
    x1, y1, w1, h1 = bbox1
    x2, y2, w2, h2 = bbox2

    xi1 = max(x1, x2)
    yi1 = max(y1, y2)
    xi2 = min(x1 + w1, x2 + w2)
    yi2 = min(y1 + h1, y2 + h2)

    inter_width = max(0, xi2 - xi1)
    inter_height = max(0, yi2 - yi1)
    inter_area = inter_width * inter_height

    box1_area = w1 * h1
    box2_area = w2 * h2

    iou = inter_area / float(box1_area + box2_area - inter_area) if (box1_area + box2_area - inter_area) > 0 else 0.0
    return iou
def remove_stationary_frames_contours(mask_dir, size_threshold=0.95, return_bboxes=False):
    """Filter masks which did not change from previous frame based on bbox IoU.
       Uses cv2.findContours to get the bbox of the largest connected component.
    """
    candidates = [f for f in natsorted(os.listdir(mask_dir))
                  if f.lower().endswith((".png", ".jpg", ".jpeg"))]

    valid_names = []
    valid_bboxes = []
    prev_bbox = None

    for name in candidates:
        mask_path = os.path.join(mask_dir, name)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue

        # --- NEW: contour-based bounding box ---
        thresh = (mask > 0).astype(np.uint8)
        cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if len(cnts) == 0:
            continue  # no foreground

        # pick the largest contour by area
        c = max(cnts, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        curr_bbox = (x, y, w, h)
        # --------------------------------------

        if prev_bbox is not None:
            iou = calculate_iou(prev_bbox, curr_bbox)
            if iou < size_threshold:
                valid_names.append(name)
                valid_bboxes.append(curr_bbox)
        else:
            valid_names.append(name)
            valid_bboxes.append(curr_bbox)

        prev_bbox = curr_bbox

    return (valid_names, valid_bboxes) if return_bboxes else valid_names


def remove_stationary_frames(mask_dir, masks_rgb_dir, size_threshold=0.95, maximum_gap=60, return_bboxes=False, center_crop=False):
    """Filter masks which did not change from previous frame based on bbox IoU.
       If return_bboxes=True → also return bbox per valid frame.
    """
    candidates = [f for f in natsorted(os.listdir(mask_dir)) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    #import pdb; pdb.set_trace()
    valid_names = []
    valid_bboxes = []
    #import pdb; pdb.set_trace()

    prev_bbox = None
    prev_rgb = None
    prev_index = -1
    for i, name in enumerate(candidates):

     
        mask_path = os.path.join(mask_dir, name)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        rgb_path = os.path.join(masks_rgb_dir, name)
        if not os.path.exists(rgb_path):
            rgb_path = rgb_path.replace(".png", ".jpg")
            if not os.path.exists(rgb_path):
                index = name.split(".")[0]
                index = str(int(index)).zfill(4) + ".png"
                rgb_path = os.path.join(masks_rgb_dir, index)
        rgb = cv2.imread(rgb_path)
        if mask is None or rgb is None:
            continue

        if center_crop:
            mask = apply_center_crop(mask)
            rgb = apply_center_crop(rgb)

        # --- NEW: get bounding box over *all* foreground pixels ---
        ys, xs = np.where(mask != 0)
        if xs.size == 0 or ys.size == 0:
            # no foreground at all
            continue

        x_min, x_max = int(xs.min()), int(xs.max())
        y_min, y_max = int(ys.min()), int(ys.max())
        w = x_max - x_min + 1
        h = y_max - y_min + 1
        curr_bbox = (x_min, y_min, w, h)
        #print("frame:", name)
        #print("bbox width, height:", w, h)
       # import pdb; pdb.set_trace()
        # if w < 50 or h < 30: # w< 50 or h < 90
        #     continue
        if w < 50 and h < 40: #w < 70 and h < 90
            continue
        #count pixels in mask
        foreground_pixels = int((mask != 0).sum())
        #print("foreground pixels:", foreground_pixels)
        if foreground_pixels < 500: #revisit for smaller objects
            continue
        # ---------------------------------------------------------
        

        if prev_bbox is not None:
            iou = calculate_iou(prev_bbox, curr_bbox)
            if iou < size_threshold or i - prev_index >= maximum_gap:
                valid_names.append(name)
                valid_bboxes.append(curr_bbox)
                prev_index = i
                prev_bbox = curr_bbox
                prev_rgb = rgb

            if iou >= 0.9 and prev_rgb is not None:
                # check pixel-wise RGB difference as well
                rgb_error = pixelwise_rgb_error(prev_rgb, rgb, roi_bbox=curr_bbox)
                #print("rgb error:", rgb_error)
                if rgb_error > 0.12:
                    print("Keeping due to RGB change:", name)
                    valid_names.append(name)
                    valid_bboxes.append(curr_bbox)
                    prev_index = i
                    prev_bbox = curr_bbox
                    prev_rgb = rgb

        else:
            valid_names.append(name)
            valid_bboxes.append(curr_bbox)
            prev_index = i
            prev_bbox = curr_bbox

        
    if return_bboxes:
        return valid_names, valid_bboxes
    return valid_names


def filter_masks_by_size(mask_dir, top_percent=10.0):
    """Return mask filenames whose normalized size exceeds the top percentile."""
    if not 0 < top_percent < 100:
        raise ValueError("top_percent must be between 0 and 100.")

    candidates = [f for f in natsorted(os.listdir(mask_dir)) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    if not candidates:
        raise RuntimeError(f"No mask images found in {mask_dir}.")

    mask_sizes = []
    valid_names = []
    for name in candidates:
        mask_path = os.path.join(mask_dir, name)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        mask_sizes.append(get_mask_size(mask))
        valid_names.append(name)

    if not mask_sizes:
        raise RuntimeError("No valid masks to process; all reads failed.")

    mask_sizes = np.array(mask_sizes, dtype=np.float32)
    threshold = float(np.percentile(mask_sizes, 100 - top_percent))

    return [name for name, size in zip(valid_names, mask_sizes) if size > threshold]


def parse_args():
    parser = argparse.ArgumentParser(description="Filter masks based on movement or size.")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--start_stop_json", required=False, default=None,
                        help="Optional JSON file with start/stop frame indices for filtering.")
    parser.add_argument("--save-bboxes", action="store_true",
                        help="If set, save images with bounding boxes drawn.")
    parser.add_argument("--iou-threshold", type=float, default=0.8,
                        help="IoU threshold for filtering stationary frames.")
    parser.add_argument("--drop_last_k", type=int, default=0,
                        help="Optionally drop the last k frames after filtering.")
    parser.add_argument("--object-index", type=int, default=None,
                        help="Index of the object to filter.")
    parser.add_argument("--maximum-gap", type=int, default=20,
                        help="Maximum gap between frames to consider for filtering.")
    parser.add_argument("--center-crop", action="store_true", default=False,
                        help="Center-crop images to square before computing IoU/bbox thresholds.")
    return parser.parse_args()

def is_in_last_k(frame_name, start_stop, k):

    frame_indx = int(frame_name.split(".")[0])
    for demo_name, (start, stop, _, _) in start_stop.items():
        if start <= frame_indx <= stop:
            if frame_indx >= stop - k + 1:
                return True
    return False

def main():
    args = parse_args()

    root_dir = args.input_dir
    out_dir = args.output_dir 
    if args.object_index is not None:
        mask_dir = os.path.join(root_dir, "masks_{}".format(args.object_index))
        masks_rgb_dir = os.path.join(root_dir, "masked_rgb_{}".format(args.object_index))
    else:
        mask_dir = os.path.join(root_dir, "masks")
        masks_rgb_dir = os.path.join(root_dir, "masked_rgb")

    # Get filtered masks + bboxes
   # import pdb; pdb.set_trace()
    filtered_masks, filtered_bboxes = remove_stationary_frames(
        mask_dir, masks_rgb_dir, size_threshold=args.iou_threshold, return_bboxes=True, maximum_gap=args.maximum_gap,
        center_crop=args.center_crop,
    )
    dropped_frames = []
    filtered_masks_new = []
    if args.start_stop_json is not None and args.drop_last_k > 0:
        start_stop = json.load(open(args.start_stop_json, "r"))
        for i, filtered_mask in enumerate(filtered_masks):
                #import pdb; pdb.set_trace()
            if is_in_last_k(filtered_mask, start_stop, args.drop_last_k):
                dropped_frames.append(filtered_mask)
            else:
                filtered_masks_new.append(filtered_mask)
        filtered_masks = filtered_masks_new
    #import pdb; pdb.set_trace()
    images_per_batch = [-1]
    print("Total filtered frames:", len(filtered_masks))

    for images_in_batch in images_per_batch:

        images = filtered_masks
        bboxes = filtered_bboxes
        if images_in_batch > 0:
            images = images[:images_in_batch]
            bboxes = bboxes[:images_in_batch]

            batch_out = f"{out_dir}_{images_in_batch}"
        else:
            if args.drop_last_k > 0:
                batch_out = f"{out_dir}_no_last_{args.drop_last_k}"
            else:
                batch_out = f"{out_dir}"
        os.makedirs(f"{batch_out}/images", exist_ok=True)

        if args.save_bboxes:
            os.makedirs(f"{batch_out}/bboxes", exist_ok=True)

        for i, img_name in enumerate(images):
            index = img_name.split(".")[0]
            index = str(int(index)).zfill(6) + ".png"
            if os.path.exists(os.path.join(masks_rgb_dir, index)) is False:
                index = str(int(index[:-4])).zfill(4) + ".png"
            shutil.copy(
                os.path.join(masks_rgb_dir, index),
                os.path.join(f"{batch_out}/images", img_name)
            )

            if args.save_bboxes:
                # Draw rectangle on mask image
                mask_path = os.path.join(mask_dir, img_name)
                mask_img = cv2.imread(mask_path)
                x, y, w, h = bboxes[i]

                boxed = mask_img.copy()
                cv2.rectangle(boxed, (x, y), (x + w, y + h), (0, 255, 0), 2)

                cv2.imwrite(os.path.join(f"{batch_out}/bboxes", img_name), boxed)


if __name__ == "__main__":
    main()
